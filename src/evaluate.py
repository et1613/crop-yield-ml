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
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import validation_curve
from sklearn.tree import plot_tree

from src.config import COLUMN_LABELS, MODEL_LABELS, N_CLUSTERS, NUM_COLS, REPORTS_DIR, TARGET
from src.data import random_split, temporal_split
from src.train import FEATURES, MODEL_NAMES, POLY, M, cv_splitter, make_pipeline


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
    """Zamansal testte en düşük RMSE'li optimize model.

    Seçim optimize satırlar arasında yapılır, çünkü models/<ad>.joblib dosyaları optimize sürümlerdir.
    (Şu anki sonuçlarda en düşük RMSE'li satır zaten optimize KNN; varsayılan sürümlerin hepsi daha kötü.)
    """
    tuned = table[table["variant"] == "tuned"]
    return str(tuned.loc[tuned["rmse"].idxmin(), "model"])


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
    best = select_best_model(table)
    models = []
    for row in table.to_dict("records"):
        res, tuned_row = results[row["model"]], row["variant"] == "tuned"
        # Varsayılan satırda "best_params" aranan parametrelerin varsayılan değerleridir (yan yana karşılaştırma)
        params = res["best_params"] if tuned_row else res.get("default_params", {})
        cv = res["cv_rmse"] if tuned_row else res.get("default_cv_rmse")
        models.append({**row, "best_params": params, "cv_rmse": cv})
    report = {
        "best_model": best,
        "test_years": [int(test["Year"].min()), int(test["Year"].max())],
        "models": models,
        "split_comparison": split_comparison(df, results, n_clusters).to_dict("records") if df is not None else [],
        "per_item": per_item_error(results[best]["tuned"], test).to_dict("records"),
        "train_ranges": {c: [float(train[c].min()), float(train[c].max())] for c in NUM_COLS},
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return report
