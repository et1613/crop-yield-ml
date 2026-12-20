"""Model tanımları, hiperparametre arama ve eğitim komutu.

Kullanım:  python -m src.train          (tam arama)
           python -m src.train --quick  (küçük ızgaralarla hızlı deneme)
"""
import argparse
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, TimeSeriesSplit, cross_val_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from src.config import CAT_COLS, MODELS_DIR, N_CLUSTERS, NUM_COLS, RANDOM_STATE, TARGET
from src.features import build_preprocessor

FEATURES = CAT_COLS + NUM_COLS
MODEL_NAMES = ["linear", "poly_ridge", "knn", "tree", "random_forest"]

M = "regressor__model__"  # TransformedTargetRegressor → Pipeline → model
POLY = "regressor__prep__columns__num__poly__degree"

# Tasarım dokümanı 6.3'teki ızgaralar
PARAM_GRIDS = {
    "linear": {M + "fit_intercept": [True]},
    "poly_ridge": {POLY: [1, 2, 3], M + "alpha": [0.01, 0.1, 1, 10, 100]},
    "knn": {M + "n_neighbors": list(range(1, 31)), M + "weights": ["uniform", "distance"], M + "p": [1, 2]},
    "tree": {
        M + "max_depth": [3, 5, 8, 12, 16, 20, None],
        M + "min_samples_split": [2, 5, 10, 20],
        M + "min_samples_leaf": [1, 2, 5, 10],
    },
    "random_forest": {
        # Ağaç sayısı kapasite değil varyans/süre ayarı: 350 ağaç CV RMSE'yi 100 ağaca göre yalnızca %0,4
        # iyileştirdi (1,931 → 1,924) ama model dosyasını 27 MB'tan 96 MB'a çıkardı (GitHub 50 MB'ta uyarır).
        # Dağıtım bütçesi: en fazla 100 ağaç; böylece Random Forest da repoda ve bulutta bulunur.
        M + "n_estimators": [50, 100],
        M + "max_depth": [10, 20, 30, None],
        M + "max_features": ["sqrt", 0.5, 1.0],
        M + "min_samples_leaf": [1, 2, 4],
    },
}

# Test ve deneme için küçük ızgaralar
QUICK_GRIDS = {
    "linear": PARAM_GRIDS["linear"],
    "poly_ridge": {POLY: [1, 2], M + "alpha": [0.1, 1]},
    "knn": {M + "n_neighbors": [3, 5], M + "weights": ["uniform", "distance"]},
    "tree": {M + "max_depth": [3, None], M + "min_samples_leaf": [1, 5]},
    "random_forest": {M + "n_estimators": [50], M + "max_depth": [None, 10]},
}


class YearTimeSeriesSplit(TimeSeriesSplit):
    """Yıl sınırına uyan zaman serisi çapraz doğrulaması (TimeSeriesSplit'in yıl bazlı hâli).

    sklearn'ün TimeSeriesSplit'i satır sayısına göre böler; yıla göre sıralı veride kat sınırı bir yılın
    ortasına denk gelir ve o yılın bir kısmı eğitimde, kalanı doğrulamada kalır. Bu sınıf aynı bölmeyi
    benzersiz yıllar üzerinde yapar: her katta doğrulama yılları, eğitim yıllarının hepsinden sonradır.
    Satırların sırası önemli değildir, çünkü bölme Year kolonuna göre yapılır.
    """

    def split(self, X, y=None, groups=None):
        years = np.asarray(X["Year"])
        unique_years = np.unique(years)
        for train_idx, val_idx in TimeSeriesSplit(n_splits=self.n_splits).split(unique_years):
            yield (np.flatnonzero(np.isin(years, unique_years[train_idx])),
                   np.flatnonzero(np.isin(years, unique_years[val_idx])))


def cv_splitter(n_splits: int = 5) -> YearTimeSeriesSplit:
    """Hiperparametre araması ve doğrulama eğrilerinde kullanılan çapraz doğrulama."""
    return YearTimeSeriesSplit(n_splits=n_splits)


SCORING = "neg_root_mean_squared_error"  # sklearn skoru maksimize eder; RMSE'nin negatifi


def _estimator(name: str):
    """Modelin kendisi (ön işleme hariç). Rolleri:

    - linear: Lineer Regresyon, temel model (W5)
    - poly_ridge: Polinom + Ridge; bias-variance ve düzenlileştirme (W5). Polinom terimleri
      ön işlemede sadece 4 sayısal kolona eklenir, one-hot kolonlara eklenmez.
    - knn: KNN Regresyon; mesafe tabanlı, ölçeklemenin etkisi scale=False ile gösterilir (W7)
    - tree: Karar Ağacı; yorumlanabilir kurallar, derinlik 3'lük görselleştirme (W6)
    - random_forest: Random Forest; ağaç topluluğu (bagging) (W6 uzantısı)

    Rastgelelik içeren modeller (ağaç, orman) RANDOM_STATE ile sabitlenir. Ridge'in varsayılan
    çözücüsü rastgelelik kullanmaz, bu yüzden tohum gerekmez.
    """
    return {
        "linear": LinearRegression(),
        "poly_ridge": Ridge(alpha=1.0),
        "knn": KNeighborsRegressor(),
        "tree": DecisionTreeRegressor(random_state=RANDOM_STATE),
        "random_forest": RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
    }[name]


def make_pipeline(
    name: str, use_cluster: bool = True, scale: bool = True, n_clusters: int = N_CLUSTERS
) -> TransformedTargetRegressor:
    """Ön işleme + model. Hedef log1p ile eğitilir, tahmin expm1 ile t/ha'ya geri çevrilir.

    Not: sklearn.pipeline.make_pipeline ile karıştırılmasın; bu, projenin kendi fonksiyonudur.
    Yapı: TransformedTargetRegressor(Pipeline[prep → model]). prep, iklim kümesi + ColumnTransformer'dır
    ve her fit'te sadece kendisine verilen (eğitim) veriyle öğrenir. check_inverse=False: log1p ve
    expm1 birbirinin tam tersi olduğu için sklearn'ün örnekleme kontrolüne gerek yok.
    Uygulama tahmini ayrıca 0'da kırpar (expm1 teorik olarak -1 ile 0 arası verebilir).
    """
    prep = build_preprocessor(
        use_cluster=use_cluster,
        poly_degree=2 if name == "poly_ridge" else None,
        scale=scale,
        n_clusters=n_clusters,
    )
    pipe = Pipeline([("prep", prep), ("model", _estimator(name))])
    return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1, check_inverse=False)


def tune(
    name: str,
    X: pd.DataFrame,
    y: pd.Series,
    n_iter: int = 30,
    quick: bool = False,
    n_clusters: int = N_CLUSTERS,
) -> GridSearchCV | RandomizedSearchCV:
    """Yıl sınırına uyan 5 katlı zaman serisi CV'siyle hiperparametre araması (sadece eğitim verisi)."""
    return build_search(name, n_iter=n_iter, quick=quick, n_clusters=n_clusters).fit(X, y)


def build_search(name: str, n_iter: int = 30, quick: bool = False,
                 n_clusters: int = N_CLUSTERS) -> GridSearchCV | RandomizedSearchCV:
    """Arama nesnesini kurar (henüz fit etmez).

    Küçük ızgaralar GridSearchCV ile tamamen taranır. Random Forest ızgarası 72 kombinasyon olduğu ve her
    deneme 5 katta yüzlerce ağaç eğitmek demek olduğu için RandomizedSearchCV ile 30 rastgele kombinasyon
    denenir (ızgaranın ≈ %42'si).
    --quick modda tüm modeller küçük ızgaralarla GridSearchCV kullanır (testler ve hızlı deneme).
    """
    grid = (QUICK_GRIDS if quick else PARAM_GRIDS)[name]
    common = dict(cv=cv_splitter(), scoring=SCORING, n_jobs=-1)
    estimator = make_pipeline(name, n_clusters=n_clusters)
    if name == "random_forest" and not quick:
        return RandomizedSearchCV(estimator, grid, n_iter=n_iter, random_state=RANDOM_STATE, **common)
    return GridSearchCV(estimator, grid, **common)


def train_all(df: pd.DataFrame, quick: bool = False, n_clusters: int = N_CLUSTERS, n_iter: int = 30) -> dict:
    """Her model için varsayılan ve optimize edilmiş sürümü eğitir."""
    df = df.sort_values("Year", kind="stable")
    X, y = df[FEATURES], df[TARGET]
    results = {}
    for name in MODEL_NAMES:
        start = time.perf_counter()
        default = make_pipeline(name, n_clusters=n_clusters).fit(X, y)
        default_seconds = time.perf_counter() - start
        # Varsayılan ayarların CV skoru: optimize sürümle aynı katlarda, adil karşılaştırma için
        default_folds = -cross_val_score(make_pipeline(name, n_clusters=n_clusters), X, y,
                                         cv=cv_splitter(), scoring=SCORING, n_jobs=-1)
        search = tune(name, X, y, n_iter=n_iter, quick=quick, n_clusters=n_clusters)
        # Seçilen ayarın her kattaki RMSE'si: ortalama farkların katlar arası oynamadan büyük olup olmadığı için
        cv = search.cv_results_
        best_folds = -np.array([cv[f"split{i}_test_score"][search.best_index_] for i in range(search.n_splits_)])
        default_all = default.get_params()
        results[name] = {
            "default": default,
            "tuned": search.best_estimator_,
            "best_params": {k.split("__")[-1]: v for k, v in search.best_params_.items()},
            "default_params": {k.split("__")[-1]: default_all[k] for k in search.best_params_},
            "cv_rmse": float(-search.best_score_),
            "cv_rmse_std": float(np.std(best_folds)),
            "cv_fold_rmse": [float(v) for v in best_folds],
            "default_cv_rmse": float(default_folds.mean()),
            "default_cv_rmse_std": float(np.std(default_folds)),
            "default_cv_fold_rmse": [float(v) for v in default_folds],
            "fit_seconds": float(search.refit_time_),
            "default_fit_seconds": float(default_seconds),
        }
        print(f"{name:14s} CV RMSE={results[name]['cv_rmse']:.3f} t/ha  {results[name]['best_params']}")
    return results


def main(argv: list[str] | None = None) -> dict:
    from src.data import clean, export_clean, load_raw, temporal_split

    parser = argparse.ArgumentParser(description="Modelleri eğitir ve models/ klasörüne kaydeder.")
    parser.add_argument("--quick", action="store_true", help="küçük ızgaralarla hızlı deneme")
    parser.add_argument("--n-iter", type=int, default=30, help="Random Forest için deneme sayısı")
    args = parser.parse_args(argv)

    from src.config import REPORTS_DIR
    from src.evaluate import write_report

    df = clean(load_raw())
    export_clean(df)  # uygulamanın ham veri olmadan da çalışması için temiz veriyi kaydeder
    train, test = temporal_split(df)
    start = time.perf_counter()
    results = train_all(train, quick=args.quick, n_iter=args.n_iter)
    print(f"Toplam süre: {time.perf_counter() - start:.0f} sn")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for name, res in results.items():
        joblib.dump(res["tuned"], MODELS_DIR / f"{name}.joblib", compress=3)

    # En iyi model: optimize modeller arasında en düşük CV RMSE (test seti seçimde kullanılmaz)
    report = write_report(results, train, test, df=df, path=REPORTS_DIR / "metrics.json")
    best = report["best_model"]
    joblib.dump(results[best]["tuned"], MODELS_DIR / "best_model.joblib", compress=3)
    print(f"En iyi model: {best}  → models/best_model.joblib, reports/metrics.json")
    return results


if __name__ == "__main__":
    main()
