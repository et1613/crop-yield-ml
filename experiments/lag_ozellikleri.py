"""DENEY (ana hatta bağlı değil): gecikmeli verim öznitelikleri ve artık (residual) melez model.

Soru: Ülke-ürünün geçmiş verimini (gecikme, "lag") açıkça öznitelik yapmak, naif "son yılın verimi" tahminini geçer mi?
İki ayrı, dürüst kurulum; her biri kendi naif karşılığıyla AYNI satırlarda ve eşleştirilmiş blok bootstrap ile:

1. Bir adım ileri: t yılı, t − 1 yılının GERÇEK verimi bilinerek tahmin edilir (her yılın başında yapılan tahmin).
   Naif karşılık: t − 1 verimi. Test yıllarının gerçek verimleri yalnızca bir sonraki yılın girdisi olur; hedef sızmaz.
2. Sabit başlangıç (2009): 2010–2013'ün hepsi 2009 sonunda tahmin edilir (projenin ana kurulumu). Gecikme son eğitim
   gözleminde donar, ufuk (t − başlangıç yılı) öznitelik olur; eğitim çiftleri yalnızca ≤ 2009 içinden kurulur.
   Naif karşılık: projedeki "son yılın verimi" (eğitimdeki son verim).

Model: Random Forest (ders kapsamı), iki biçimde:
- gecikme: hedef log(1 + verim); öznitelikler = ülke, ürün, yıl, yağış, pestisit, sıcaklık, gecikmeler, aradaki yıl.
- melez: hedef log(1 + y_t) − log(1 + gecikme); model yalnızca "son verime göre değişimi" öğrenir.

Çalıştırma (proje kökünden):  python experiments/lag_ozellikleri.py            (≈ 2–3 dk)
                               python experiments/lag_ozellikleri.py --quick    (hızlı kontrol)
Uygulama ve src/ bu dosyayı içe aktarmaz; pytest de toplamaz (pytest.ini: testpaths = tests).
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.ensemble import RandomForestRegressor  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder  # noqa: E402

from src.config import MODELS_DIR, RANDOM_STATE, TARGET, TEST_START_YEAR  # noqa: E402
from src.data import load_clean, temporal_split  # noqa: E402
from src.evaluate import bootstrap_rmse_diff, regression_metrics  # noqa: E402
from src.train import FEATURES  # noqa: E402

KEYS = ["Area", "Item"]
NUMERIC = ["Year", "average_rain_fall_mm_per_year", "pesticides_tonnes", "avg_temp", "log_lag1", "log_lag2", "gap"]
HORIZONS = range(1, 5)  # sabit başlangıç kurulumunda eğitim çiftlerinin ufku (test: 2010–2013 = 1…4 yıl)


def forest(trees: int) -> Pipeline:
    columns = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), KEYS), ("num", "passthrough", NUMERIC)])
    model = RandomForestRegressor(n_estimators=trees, max_features=0.5, random_state=RANDOM_STATE, n_jobs=-1)
    return Pipeline([("columns", columns), ("model", model)])


def one_step_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Her satıra aynı serinin bir önceki gözlemi (lag1), ondan öncekini (lag2) ve aradaki yıl farkını ekler."""
    df = df.sort_values(KEYS + ["Year"]).copy()
    groups = df.groupby(KEYS)
    df["lag1"] = groups[TARGET].shift(1)
    df["lag2"] = groups[TARGET].shift(2).fillna(df["lag1"])  # ikinci gecikme yoksa birinciyle doldur
    df["gap"] = df["Year"] - groups["Year"].shift(1)  # 2003 bütün veride eksik: 2004'te gap = 2
    return df.dropna(subset=["lag1"])


def fixed_origin_pairs(history: pd.DataFrame, targets: pd.DataFrame, horizons=None) -> pd.DataFrame:
    """(başlangıç, hedef) çiftleri: gecikmeler başlangıç yılında, iklim ve yıl hedef yılında.

    horizons verilirse yalnızca o ufuklar (eğitim çiftleri); verilmezse her hedef, serinin history içindeki son
    gözlemine bağlanır (test: 2009 sonunda yapılan tahmin).
    """
    hist = history.sort_values(KEYS + ["Year"])[KEYS + ["Year", TARGET]].copy()
    hist["prev"] = hist.groupby(KEYS)[TARGET].shift(1).fillna(hist[TARGET])
    hist = hist.rename(columns={"Year": "origin", TARGET: "lag1", "prev": "lag2"})
    if horizons is None:
        hist = hist.groupby(KEYS).tail(1)
    pairs = targets.merge(hist, on=KEYS)
    pairs["gap"] = pairs["Year"] - pairs["origin"]
    pairs = pairs[pairs["gap"] > 0]
    if horizons is not None:
        pairs = pairs[pairs["gap"].isin(list(horizons))]
    return pairs.reset_index(drop=True)


def with_logs(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.assign(log_lag1=np.log1p(frame["lag1"]), log_lag2=np.log1p(frame["lag2"]))


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, trees: int) -> dict:
    """İki biçim: seviye (log verim) ve melez (son verime göre log değişim)."""
    train, test = with_logs(train), with_logs(test)
    level = forest(trees).fit(train[KEYS + NUMERIC], np.log1p(train[TARGET]))
    change = forest(trees).fit(train[KEYS + NUMERIC], np.log1p(train[TARGET]) - train["log_lag1"])
    return {"RF + gecikme": np.expm1(level.predict(test[KEYS + NUMERIC])),
            "RF melez (değişim)": np.expm1(test["log_lag1"] + change.predict(test[KEYS + NUMERIC])).to_numpy()}


def summarize(setting: str, test: pd.DataFrame, naive_name: str, predictions: dict, n_boot: int) -> list[dict]:
    y, groups = test[TARGET].to_numpy(), (test["Area"] + " | " + test["Item"]).to_numpy()
    naive = test["lag1"].to_numpy()
    rows = []
    for name, pred in {naive_name: naive, **predictions}.items():
        row = {"kurulum": setting, "yöntem": name, "satır": len(test), **regression_metrics(y, pred)}
        if name != naive_name:
            row.update(bootstrap_rmse_diff(y, pred, naive, groups, n_boot=n_boot))
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trees", type=int, default=100)
    parser.add_argument("--boot", type=int, default=2000)
    parser.add_argument("--quick", action="store_true", help="30 ağaç, 200 bootstrap örneği")
    args = parser.parse_args()
    trees, n_boot = (30, 200) if args.quick else (args.trees, args.boot)

    df = load_clean()
    train, test = temporal_split(df)
    rows = []

    # 1) Bir adım ileri: gecikmeler bütün veriden (test yılının hedefi hiçbir girdide yok)
    lagged = one_step_rows(df)
    os_train, os_test = lagged[lagged["Year"] < TEST_START_YEAR], lagged[lagged["Year"] >= TEST_START_YEAR]
    rows += summarize("bir adım ileri", os_test, "Naif: önceki yılın verimi", fit_predict(os_train, os_test, trees),
                      n_boot)

    # 2) Sabit başlangıç: eğitim çiftleri ≤ 2009 içinden, test gecikmesi serinin son eğitim gözleminde donuk
    fo_train = fixed_origin_pairs(train, train, HORIZONS)
    fo_test = fixed_origin_pairs(train, test)
    predictions = fit_predict(fo_train, fo_test, trees)
    knn_path = MODELS_DIR / "knn.joblib"
    if knn_path.exists():  # projenin CV ile seçtiği model, aynı satırlarda (karşılaştırma için)
        predictions["KNN (projenin modeli)"] = joblib.load(knn_path).predict(fo_test[FEATURES])
    rows += summarize("sabit başlangıç (2009)", fo_test, "Naif: son eğitim verimi", predictions, n_boot)

    table = pd.DataFrame(rows)
    pd.set_option("display.width", 160)
    print(f"Random Forest: {trees} ağaç · bootstrap: {n_boot} örnek, seriler yerine konarak (fark = yöntem − naif)")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}".replace(".", ","), na_rep="—"))


if __name__ == "__main__":
    main()
