"""Model karşılaştırma: test metrikleri, ayrım karşılaştırması, ürün bazında hata."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from app.common import require_artifacts
from app.utils import MODEL_LABELS
from src.config import FIGURES_DIR

st.set_page_config(page_title="Model Karşılaştırma", page_icon="📊", layout="wide")
st.title("📊 Model Karşılaştırma")

models, report = require_artifacts()
y0, y1 = report["test_years"]
st.caption(f"Modeller 1990–{y0 - 1} verisiyle eğitildi, {y0}–{y1} yıllarında test edildi (zamansal ayrım). "
           "Hiperparametreler TimeSeriesSplit(5) çapraz doğrulamasıyla seçildi.")
st.success(f"En iyi model: **{MODEL_LABELS[report['best_model']]}**")

table = pd.DataFrame(report["models"])
table["Model"] = table["model"].map(MODEL_LABELS)
table["Sürüm"] = table["variant"].map({"default": "Varsayılan", "tuned": "Optimize"})
show = table[["Model", "Sürüm", "r2", "mae", "rmse", "fit_seconds"]].rename(
    columns={"r2": "R²", "mae": "MAE (t/ha)", "rmse": "RMSE (t/ha)", "fit_seconds": "Eğitim (sn)"})
st.subheader("Test seti metrikleri")
st.dataframe(show.style.format({"R²": "{:.3f}", "MAE (t/ha)": "{:.3f}", "RMSE (t/ha)": "{:.3f}",
                                "Eğitim (sn)": "{:.1f}"}), hide_index=True, use_container_width=True)
st.bar_chart(table.pivot(index="Model", columns="Sürüm", values="rmse"), horizontal=True,
             y_label="RMSE (t/ha)", height=300)

st.subheader("En iyi hiperparametreler")
for row in table[table["variant"] == "tuned"].itertuples():
    st.markdown(f"- **{row.Model}**: `{row.best_params}`")

if report["split_comparison"]:
    st.subheader("Rastgele vs. zamansal ayrım")
    split = pd.DataFrame(report["split_comparison"])
    split["Model"] = split["model"].map(MODEL_LABELS)
    st.dataframe(split.pivot(index="Model", columns="split", values=["r2", "rmse"]).round(3),
                 use_container_width=True)
    st.caption("Rastgele ayrımda aynı ülke-ürünün komşu yılları hem eğitimde hem testte olduğu için skorlar "
               "olduğundan iyi görünür (ezber). Zamansal ayrım 'geleceği tahmin' senaryosunu dürüstçe ölçer.")

st.subheader(f"Ürün bazında hata ({MODEL_LABELS[report['best_model']]})")
st.dataframe(pd.DataFrame(report["per_item"]).round(3), hide_index=True, use_container_width=True)

figures = sorted(FIGURES_DIR.glob("*.png")) if FIGURES_DIR.exists() else []
wanted = ["model_comparison", "pred_vs_actual", "residuals", "feature_importance", "val_knn_k", "val_tree_depth"]
shown = [f for f in figures if f.stem in wanted]
if shown:
    st.subheader("Grafikler")
    cols = st.columns(2)
    for i, fig in enumerate(shown):
        cols[i % 2].image(str(fig), caption=fig.stem)
