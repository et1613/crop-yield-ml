"""Model değerlendirme: metrikler, karşılaştırma tabloları, grafikler ve metrics.json."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # ekran olmadan PNG üretmek için
import matplotlib.pyplot as plt
from cycler import cycler

# Grafiklerin web arayüzüyle aynı sade görünümü: doğal renkler, ince ızgara, üst/sağ çerçeve yok
plt.rcParams.update({
    "axes.prop_cycle": cycler(color=["#2F5D46", "#3E5C76", "#8AA68F", "#9C6B4E", "#5B605C", "#7C8A3A"]),
    "axes.edgecolor": "#C9C6BC", "axes.labelcolor": "#1F2421", "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#ECEAE3", "grid.linewidth": 0.8, "xtick.color": "#5E655F", "ytick.color": "#5E655F",
    "figure.facecolor": "white", "savefig.facecolor": "white", "font.size": 10,
})
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, validation_curve
from sklearn.tree import plot_tree

from src.config import COLUMN_LABELS, MODEL_LABELS, N_CLUSTERS, NAIVE_LABELS, NUM_COLS, RANDOM_STATE, REPORTS_DIR, TARGET  # noqa: F401
from src.data import random_split, temporal_split
from src.train import FEATURES, MODEL_NAMES, POLY, SCORING, M, cv_splitter, make_pipeline

SERIES_KEYS = ["Area", "Item"]  # bir "seri": aynı ülke-ürünün yıllar boyunca verimi


def regression_metrics(y_true, y_pred) -> dict:
    """R², MAE ve RMSE (t/ha cinsinden)."""
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
    }


def compare_models(results: dict, X_test, y_test) -> pd.DataFrame:
    """Her modelin varsayılan ve optimize sürümünü test setinde karşılaştırır (RMSE'ye göre sıralı)."""
    rows = []
    for name, res in results.items():
        for variant, seconds_key in [("default", "default_fit_seconds"), ("tuned", "fit_seconds")]:
            metrics = regression_metrics(y_test, res[variant].predict(X_test))
            rows.append({"model": name, "variant": variant, **metrics, "fit_seconds": res.get(seconds_key, np.nan)})
    table = pd.DataFrame(rows, columns=["model", "variant", "r2", "mae", "rmse", "fit_seconds"])
    return table.sort_values("rmse").reset_index(drop=True)


def select_best_model(table: pd.DataFrame) -> str:
    """Optimize modeller arasında doğrulama (CV) RMSE'si en düşük olan.

    Test seti seçimde kullanılmaz: seçim yalnızca 1990–2009 içindeki yıl bazlı CV skoruna bakar, test
    (2010–2013) sadece seçimden sonra, bütün modellerin tarafsız son ölçümü için kullanılır. Seçim optimize
    satırlar arasında yapılır, çünkü models/<ad>.joblib dosyaları optimize sürümlerdir.
    """
    tuned = table[table["variant"] == "tuned"]
    return str(tuned.loc[pd.to_numeric(tuned["cv_rmse"]).idxmin(), "model"])


# ---------------------------------------------------------------- dürüst karşılaştırma ve belirsizlik
def naive_predictions(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Makine öğrenmesi kullanmayan üç basit tahmin; yalnızca eğitim yıllarının hedefleri kullanılır.

    - persistence: aynı ülke-ürünün eğitimdeki son yılının verimi ("geçen yılki gibi olur").
    - series_mean: aynı ülke-ürünün eğitim ortalaması.
    - item_mean: ürünün bütün ülkelerdeki eğitim ortalaması.
    Geçmişi olmayan ülke-ürün için ürün ortalaması, eğitimde hiç görülmemiş ürün için genel ortalama kullanılır.
    Satırlar test tablosuyla konumsal olarak eşleşir.
    """
    by_series = train.sort_values("Year", kind="stable").groupby(SERIES_KEYS)[TARGET]
    keys = pd.MultiIndex.from_frame(test[SERIES_KEYS])
    item_mean = test["Item"].map(train.groupby("Item")[TARGET].mean()).fillna(float(train[TARGET].mean()))
    fallback = item_mean.to_numpy(dtype=float)

    def lookup(values: pd.Series) -> np.ndarray:
        found = values.reindex(keys).to_numpy(dtype=float)
        return np.where(np.isnan(found), fallback, found)

    return pd.DataFrame({"persistence": lookup(by_series.last()), "series_mean": lookup(by_series.mean()),
                         "item_mean": fallback})


def naive_baselines(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Naif tahminlerin test metrikleri: ML modellerinin geçmesi gereken çıta."""
    preds = naive_predictions(train, test)
    return pd.DataFrame([{"baseline": c, **regression_metrics(test[TARGET], preds[c])} for c in preds])


def per_year_error(preds: dict, test: pd.DataFrame) -> pd.DataFrame:
    """Her model için test yıllarına göre MAE ve RMSE: eğitimden uzaklaştıkça hata nasıl büyüyor?"""
    years, y = test["Year"].to_numpy(), test[TARGET].to_numpy()
    rows = []
    for name, pred in preds.items():
        pred = np.asarray(pred, dtype=float)
        for year in np.unique(years):
            mask = years == year
            rows.append({"model": name, "year": int(year), "mae": float(mean_absolute_error(y[mask], pred[mask])),
                         "rmse": float(np.sqrt(mean_squared_error(y[mask], pred[mask]))), "n": int(mask.sum())})
    return pd.DataFrame(rows, columns=["model", "year", "mae", "rmse", "n"])


def bootstrap_rmse_diff(y, pred, ref, groups, n_boot: int = 2000, seed: int = RANDOM_STATE) -> dict:
    """RMSE(pred) − RMSE(ref) farkı ve %95 güven aralığı (eşleştirilmiş blok bootstrap).

    Aynı ülke-ürünün yılları birbirine bağımlı olduğu için satırlar değil, ülke-ürün serileri (groups) yerine
    koyarak örneklenir; iki model her örnekte aynı satırlarla ölçülür. Pozitif fark: pred daha kötü.
    Aralık 0'ı içeriyorsa iki model arasındaki fark istatistiksel olarak ayırt edilemez.
    """
    y, pred, ref = (np.asarray(a, dtype=float) for a in (y, pred, ref))
    _, inverse = np.unique(np.asarray(groups), return_inverse=True)
    n_groups = int(inverse.max()) + 1
    sq_pred = np.bincount(inverse, weights=(y - pred) ** 2, minlength=n_groups)
    sq_ref = np.bincount(inverse, weights=(y - ref) ** 2, minlength=n_groups)
    counts = np.bincount(inverse, minlength=n_groups).astype(float)
    draws = np.random.default_rng(seed).integers(0, n_groups, size=(n_boot, n_groups))
    weights = np.zeros((n_boot, n_groups))
    np.add.at(weights, (np.repeat(np.arange(n_boot), n_groups), draws.ravel()), 1)
    n = weights @ counts
    diffs = np.sqrt(weights @ sq_pred / n) - np.sqrt(weights @ sq_ref / n)
    full = np.sqrt(sq_pred.sum() / counts.sum()) - np.sqrt(sq_ref.sum() / counts.sum())
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"rmse_diff": float(full), "ci_low": float(lo), "ci_high": float(hi)}


def country_folds(df: pd.DataFrame, n_splits: int = 5):
    """Ülkeye göre gruplanmış katlar (GroupKFold): her katta bir grup ülke eğitimde hiç görülmez."""
    n = min(n_splits, df["Area"].nunique())
    yield from GroupKFold(n_splits=n).split(df, groups=df["Area"])


def unseen_country_error(df: pd.DataFrame, results: dict, n_splits: int = 5,
                         n_clusters: int = N_CLUSTERS) -> pd.DataFrame:
    """Hiç görülmemiş ülkelerde başarı: optimize ayarlarla, ülkeye göre gruplanmış çapraz doğrulama.

    Zamansal testten farklı bir soruyu cevaplar: model bir ülke-ürünün geçmişini bilmeden, ürün, iklim ve
    pestisit bilgisinden genelleyebiliyor mu? Çıta olarak ürün ortalaması (naif) eklenir; geçmiş olmadığı
    için "son yılın verimi" burada tanımsızdır.
    """
    data = df.reset_index(drop=True)
    y = data[TARGET].to_numpy()
    oof = {name: np.zeros(len(data)) for name in results} | {"item_mean": np.zeros(len(data))}
    for tr, te in country_folds(data, n_splits):
        train, test = data.iloc[tr], data.iloc[te]
        for name in results:
            model = make_pipeline(name, n_clusters=n_clusters).set_params(**_tuned_params(results[name]["tuned"]))
            model.fit(train[FEATURES], train[TARGET])
            oof[name][te] = np.clip(model.predict(test[FEATURES]), 0, None)
        oof["item_mean"][te] = naive_predictions(train, test)["item_mean"].to_numpy()
    return pd.DataFrame([{"model": name, **regression_metrics(y, pred)} for name, pred in oof.items()])


def permutation_table(models: dict, test: pd.DataFrame, n_repeats: int = 10, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Permütasyon önemi (test seti): bir ham kolon karıştırılınca RMSE ne kadar artıyor?

    Modelden bağımsızdır (KNN'e de uygulanır) ve ham kolonlarla çalışır: ülke, 100 one-hot kolon yerine tek
    kolondur. ≈ 0 değer, modelin o girdiye test döneminde tepki vermediğini gösterir. Not: yağış ülke başına
    sabit olduğu için yağışın önemi kısmen "hangi ülke" bilgisidir.
    """
    rows = []
    for name, model in models.items():
        result = permutation_importance(model, test[FEATURES], test[TARGET], scoring=SCORING,
                                        n_repeats=n_repeats, random_state=seed)
        for feature, mean, std in zip(FEATURES, result.importances_mean, result.importances_std):
            rows.append({"model": name, "feature": feature, "mean": float(mean), "std": float(std)})
    return pd.DataFrame(rows, columns=["model", "feature", "mean", "std"])


def _tuned_params(estimator) -> dict:
    """Optimize edilmiş modelin ayarlanabilir parametreleri (model + polinom derecesi)."""
    return {k: v for k, v in estimator.get_params().items() if k.startswith(M) or k == POLY}


def split_comparison(df: pd.DataFrame, results: dict, n_clusters: int = N_CLUSTERS) -> pd.DataFrame:
    """Optimize parametrelerle her model hem rastgele hem zamansal ayrımda değerlendirilir.

    Rastgele ayrımda aynı ülke-ürünün komşu yılları iki tarafta da olduğu için skorlar şişer (ezber).
    """
    rows = []
    for split_name, (train, test) in {"random": random_split(df), "temporal": temporal_split(df)}.items():
        for name in MODEL_NAMES:
            model = make_pipeline(name, n_clusters=n_clusters).set_params(**_tuned_params(results[name]["tuned"]))
            model.fit(train[FEATURES], train[TARGET])
            m = regression_metrics(test[TARGET], model.predict(test[FEATURES]))
            rows.append({"model": name, "split": split_name, **m})
    return pd.DataFrame(rows)


def per_item_error(model, test_df: pd.DataFrame) -> pd.DataFrame:
    """Ürün bazında MAE ve RMSE: model hangi üründe zorlanıyor?

    Tahminler satır sırasına göre (konumsal) eşleştirilir; index tekrar etse de doğru çalışır.
    Boş tabloda boş sonuç döner (sıfıra bölme yok).
    """
    columns = ["Item", "mae", "rmse", "n"]
    if test_df.empty:
        return pd.DataFrame(columns=columns)
    frame = pd.DataFrame({"Item": test_df["Item"].to_numpy(), "y": test_df[TARGET].to_numpy(),
                          "pred": model.predict(test_df[FEATURES])})
    rows = []
    for item, part in frame.groupby("Item"):
        m = regression_metrics(part["y"], part["pred"])
        rows.append({"Item": item, "mae": m["mae"], "rmse": m["rmse"], "n": len(part)})
    return pd.DataFrame(rows, columns=columns).sort_values("rmse", ascending=False).reset_index(drop=True)


def cluster_ablation(name: str, results: dict, train: pd.DataFrame, test: pd.DataFrame,
                     n_clusters: int = N_CLUSTERS) -> pd.DataFrame:
    """İklim kümesi özniteliğinin katkısı: aynı model, kümeli ve kümesiz."""
    rows = []
    for use_cluster in [True, False]:
        model = make_pipeline(name, use_cluster=use_cluster, n_clusters=n_clusters)
        model.set_params(**_tuned_params(results[name]["tuned"]))
        model.fit(train[FEATURES], train[TARGET])
        rows.append({"use_cluster": use_cluster, **regression_metrics(test[TARGET], model.predict(test[FEATURES]))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- grafikler
def _save(fig, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


PREFIX_LABELS = {"Item": "Ürün", "Area": "Ülke", "iklim_kumesi": "İklim kümesi"}
RAW_LABELS = {"Area": "Ülke", "Item": "Ürün", **COLUMN_LABELS}  # ham kolonların Türkçe adları
PARAM_LABELS = {"n_neighbors": "Komşu sayısı (k)", "max_depth": "Maksimum derinlik"}


def feature_display_name(name: str) -> str:
    """ColumnTransformer kolon adını okunur Türkçe ada çevirir (ör. cat__Item_Potatoes → Ürün: Potatoes)."""
    block, _, rest = name.partition("__")
    if block == "num":
        return COLUMN_LABELS.get(rest, rest)
    for prefix, label in PREFIX_LABELS.items():
        if rest.startswith(prefix + "_"):
            return f"{label}: {rest[len(prefix) + 1:]}"
    return rest


def _feature_group(name: str) -> str:
    """Bir one-hot kolonun ait olduğu ham öznitelik (önemleri gruplamak için)."""
    rest = name.partition("__")[2]
    if name.startswith("num__"):
        return COLUMN_LABELS.get(rest, rest)
    return next((label for p, label in PREFIX_LABELS.items() if rest.startswith(p + "_")), rest)


def plot_model_comparison(table: pd.DataFrame, path: Path) -> Path:
    pivot = table.pivot(index="model", columns="variant", values="rmse").sort_values("tuned", ascending=False)
    pivot = pivot.rename(index=MODEL_LABELS, columns={"default": "Varsayılan", "tuned": "Optimize"})
    fig, ax = plt.subplots(figsize=(7.5, 4))
    pivot[["Varsayılan", "Optimize"]].plot.barh(ax=ax, width=0.75)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", padding=3, fontsize=8)
    ax.set_xlim(0, pivot.to_numpy().max() * 1.15)
    ax.set_xlabel("Test RMSE (t/ha), 2010–2013 — düşük daha iyi")
    ax.set_ylabel("")
    ax.set_title("Model karşılaştırması: varsayılan ve optimize")
    ax.legend(title=None, loc="upper right")  # sağ üst boş: en iyi modelin çubukları en kısa
    return _save(fig, path)


def plot_permutation_importance(table: pd.DataFrame, path: Path, models=("knn", "random_forest")) -> Path:
    """Seçilen modellerin permütasyon önemleri yan yana (hata çubukları: tekrarlar arası standart sapma)."""
    data = table[table["model"].isin(models)]
    mean = data.pivot(index="feature", columns="model", values="mean")
    std = data.pivot(index="feature", columns="model", values="std")
    order = mean.max(axis=1).sort_values().index
    labels = {m: MODEL_LABELS.get(m, m) for m in mean.columns}
    mean = mean.loc[order].rename(index=RAW_LABELS, columns=labels)
    std = std.loc[order].rename(index=RAW_LABELS, columns=labels)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    mean.plot.barh(ax=ax, xerr=std, width=0.75, capsize=2)
    ax.axvline(0, color="#1F2421", lw=0.8)
    ax.set_xlabel("Kolon karıştırılınca test RMSE artışı (t/ha)")
    ax.set_ylabel("")
    ax.set_title("Permütasyon önemi (test 2010–2013)")
    ax.legend(title=None, loc="lower right")
    return _save(fig, path)


def plot_pred_vs_actual(y_true, y_pred, path: Path, title: str = "Tahmin vs. gerçek") -> Path:
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(y_true, y_pred, s=6, alpha=0.4)
    lim = [0, max(np.max(y_true), np.max(y_pred))]
    ax.plot(lim, lim, ls="--", color="#1F2421", lw=1, label="mükemmel tahmin")
    ax.set_xlabel("Gerçek verim (t/ha)")
    ax.set_ylabel("Tahmin (t/ha)")
    ax.set_title(title)
    ax.legend()
    return _save(fig, path)


def plot_residuals(y_true, y_pred, path: Path) -> Path:
    residuals = np.asarray(y_true) - np.asarray(y_pred)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(y_pred, residuals, s=6, alpha=0.4)
    ax.axhline(0, color="#1F2421", lw=1, ls="--")
    ax.set_xlabel("Tahmin (t/ha)")
    ax.set_ylabel("Hata = gerçek − tahmin")
    ax.set_title("Hata (residual) grafiği")
    return _save(fig, path)


def plot_feature_importance(model, path: Path, top: int = 15) -> Path:
    """Ağaç tabanlı modeller için öznitelik önemleri (impurity tabanlı, eğitim verisinden).

    Sol: one-hot kolonlar ham özniteliğe göre toplanmış (Ürün, Ülke, ...). Sağ: tek tek en önemli kolonlar.
    """
    pipe = model.regressor_
    names = pipe.named_steps["prep"].named_steps["columns"].get_feature_names_out()
    imp = pd.Series(pipe.named_steps["model"].feature_importances_, index=names)
    grouped = imp.groupby([_feature_group(n) for n in names]).sum().sort_values()
    single = imp.nlargest(top)[::-1].rename(index=feature_display_name)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [1, 1.3]})
    grouped.plot.barh(ax=ax1)
    ax1.set_title("Ham özniteliğe göre toplam önem")
    single.plot.barh(ax=ax2)
    ax2.set_title(f"En önemli {top} kolon")
    for ax in (ax1, ax2):
        ax.set_xlabel("Önem (toplam 1)")
    return _save(fig, path)


def plot_validation_curve(name: str, param: str, values, X, y, path: Path, n_clusters: int = N_CLUSTERS) -> Path:
    """Bir hiperparametreye göre eğitim ve doğrulama hatası: overfitting/underfitting görselleştirmesi."""
    train_scores, val_scores = validation_curve(
        make_pipeline(name, n_clusters=n_clusters), X, y, param_name=M + param, param_range=values,
        cv=cv_splitter(), scoring="neg_root_mean_squared_error", n_jobs=-1,
    )
    labels = [str(v) for v in values]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(labels, -train_scores.mean(axis=1), "o-", label="eğitim")
    ax.plot(labels, -val_scores.mean(axis=1), "o-", label="doğrulama (zaman serisi CV)")
    ax.set_xlabel(PARAM_LABELS.get(param, param))
    ax.set_ylabel("RMSE (t/ha)")
    ax.set_title(f"Doğrulama eğrisi: {MODEL_LABELS.get(name, name)}")
    ax.legend()
    return _save(fig, path)


def plot_shallow_tree(train: pd.DataFrame, path: Path, n_clusters: int = N_CLUSTERS) -> Path:
    """Yorumlanabilirlik için max_depth=3 karar ağacı görselleştirmesi."""
    model = make_pipeline("tree", n_clusters=n_clusters).set_params(**{M + "max_depth": 3})
    model.fit(train[FEATURES], train[TARGET])
    pipe = model.regressor_
    names = pipe.named_steps["prep"].named_steps["columns"].get_feature_names_out()
    fig, ax = plt.subplots(figsize=(18, 8))
    plot_tree(pipe.named_steps["model"], feature_names=list(names), filled=True, rounded=True, ax=ax, fontsize=8)
    ax.set_title("Karar ağacı (derinlik 3) — değerler log(1+verim) cinsinden")
    return _save(fig, path)


EXTRAPOLATION_GRID = {  # her öznitelik için eğitim aralığının iki yanına taşan değerler
    "avg_temp": np.linspace(-5, 45, 101),
    "Year": np.arange(1985, 2031),
    "pesticides_tonnes": np.geomspace(0.01, 1e6, 81),
}


def extrapolation_curves(models: dict, base: pd.Series, train_ranges: dict, grid: dict | None = None) -> dict:
    """Bir öznitelik değişirken (diğerleri base satırında sabit) her modelin tahmini.

    Ağaç ve ormanlar eğitim aralığı dışında son yapraktaki değeri tekrarlar (düz çizgi); lineer modeller
    ise çizgiyi sınırsız uzatır. Bu, modellerin dışa değerleme (extrapolation) sınırını gösterir.
    """
    curves = {}
    for col, values in (grid or EXTRAPOLATION_GRID).items():
        rows = pd.DataFrame([base[FEATURES]] * len(values)).reset_index(drop=True)
        rows[col] = values
        out = pd.DataFrame({"value": values})
        for name, model in models.items():
            out[name] = np.clip(model.predict(rows[FEATURES]), 0, None)
        curves[col] = out
    return curves


def plot_extrapolation(curves: dict, train_ranges: dict, path: Path, title: str | None = None,
                       base: pd.Series | None = None) -> Path:
    fig, axes = plt.subplots(1, len(curves), figsize=(5 * len(curves), 4.2), sharey=True)
    for ax, (col, out) in zip(np.atleast_1d(axes), curves.items()):
        for name in out.columns.drop("value"):
            ax.plot(out["value"], out[name], label=MODEL_LABELS.get(name, name), lw=1.6)
        lo, hi = train_ranges[col]
        ax.axvspan(lo, hi, color="#8AA68F", alpha=0.15, label="eğitim aralığı")
        if base is not None:
            ax.axvline(float(base[col]), ls="--", color="#1F2421", lw=1, label="gerçek değer")
        if col == "pesticides_tonnes":
            ax.set_xscale("log")
        ax.set_xlabel(COLUMN_LABELS.get(col, col))
    np.atleast_1d(axes)[0].set_ylabel("Tahmini verim (t/ha)")
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=8, frameon=False)
    fig.suptitle(title or "Eğitim aralığı dışında model davranışı", fontweight="bold")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return Path(path)


# ---------------------------------------------------------------- rapor
def write_report(results: dict, train: pd.DataFrame, test: pd.DataFrame, df: pd.DataFrame | None = None,
                 path: Path = REPORTS_DIR / "metrics.json", n_clusters: int = N_CLUSTERS) -> dict:
    """Uygulamanın ve raporun okuyacağı özet metrikleri JSON olarak yazar."""
    table = compare_models(results, test[FEATURES], test[TARGET])
    models = []
    for row in table.to_dict("records"):
        res, tuned_row = results[row["model"]], row["variant"] == "tuned"
        # Varsayılan satırda "best_params" aranan parametrelerin varsayılan değerleridir (yan yana karşılaştırma)
        params = res["best_params"] if tuned_row else res.get("default_params", {})
        cv = res["cv_rmse"] if tuned_row else res.get("default_cv_rmse")
        models.append({**row, "best_params": params, "cv_rmse": cv})
    best = select_best_model(pd.DataFrame(models))  # doğrulama skoruna göre; test seçimde kullanılmaz

    y = test[TARGET].to_numpy()
    preds = {name: results[name]["tuned"].predict(test[FEATURES]) for name in results}
    persistence = naive_predictions(train, test)["persistence"].to_numpy()
    groups = (test["Area"] + "|" + test["Item"]).to_numpy()
    others = {name: pred for name, pred in preds.items() if name != best} | {"persistence": persistence}
    report = {
        "best_model": best,
        "selection_metric": "cv_rmse",
        "test_years": [int(test["Year"].min()), int(test["Year"].max())],
        "models": models,
        "baselines": naive_baselines(train, test).to_dict("records"),
        # rmse_diff > 0: model en iyi modelden kötü; güven aralığı 0'ı içeriyorsa fark ayırt edilemez
        "bootstrap": [{"model": name, "reference": best, **bootstrap_rmse_diff(y, pred, preds[best], groups)}
                      for name, pred in others.items()],
        "per_year": per_year_error(preds | {"persistence": persistence}, test).to_dict("records"),
        "split_comparison": split_comparison(df, results, n_clusters).to_dict("records") if df is not None else [],
        "unseen_country": (unseen_country_error(df, results, n_clusters=n_clusters).to_dict("records")
                           if df is not None else []),
        "per_item": per_item_error(results[best]["tuned"], test).to_dict("records"),
        "permutation_importance": permutation_table({n: r["tuned"] for n, r in results.items()}, test).to_dict("records"),
        "train_ranges": {c: [float(train[c].min()), float(train[c].max())] for c in NUM_COLS},
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return report
