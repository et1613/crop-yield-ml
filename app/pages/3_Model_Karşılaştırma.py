"""Model karşılaştırma: test metrikleri, ayrım karşılaştırması, ürün bazında hata."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import altair as alt
import pandas as pd
import streamlit as st

from app.common import require_artifacts
from app.style import ACCENT, SERIES, section, setup_page, sidebar_scope, tr_axis
from app.utils import MODEL_LABELS, format_tr
from src.config import FIGURES_DIR

setup_page("Model Karşılaştırma", "Model karşılaştırma",
           "Beş modelin test dönemindeki hatalarını ve neden farklı davrandıklarını özetler.")

models, report = require_artifacts()
y0, y1 = report["test_years"]
best = report["best_model"]
sidebar_scope(None, report, f"{MODEL_LABELS[best]} (en iyi)")

table = pd.DataFrame(report["models"])
table["Model"] = table["model"].map(MODEL_LABELS)
table["Varyant"] = table["variant"].map({"default": "Varsayılan", "tuned": "Optimize"})
best_row = table[(table["model"] == best) & (table["variant"] == "tuned")].iloc[0]
st.markdown(
    f'<p class="result-note">En iyi model <b>{MODEL_LABELS[best]}</b>: test RMSE '
    f'<b>{format_tr(best_row["rmse"], 2)} t/ha</b>, R² <b>{format_tr(best_row["r2"], 3)}</b>. Modeller '
    f"1990–{y0 - 1} verisiyle eğitildi, {y0}–{y1} yıllarında test edildi; hiperparametreler "
    "yıl sınırına uyan 5 katlı zaman serisi çapraz doğrulamasıyla seçildi.</p>", unsafe_allow_html=True)

section("Test seti metrikleri")
only_tuned = st.toggle("Sadece optimize modeller", value=False)
show = (table[table["variant"] == "tuned"] if only_tuned else table).copy()
# Varsayılan modellerin CV skoru yok: boş hücrede "None" yerine tire görünsün
show["cv_rmse"] = [f"{v:.3f}" if pd.notna(v) else "—" for v in pd.to_numeric(show["cv_rmse"], errors="coerce")]
st.dataframe(
    show[["Model", "Varyant", "r2", "mae", "rmse", "cv_rmse", "fit_seconds"]],
    hide_index=True, width="stretch",
    column_config={
        "r2": st.column_config.NumberColumn("R²", format="%.3f", help="1'e yakın = daha iyi"),
        "mae": st.column_config.NumberColumn("MAE (t/ha)", format="%.3f", help="Ortalama mutlak hata"),
        "rmse": st.column_config.NumberColumn("RMSE (t/ha)", format="%.3f", help="Büyük hataları daha çok cezalandırır"),
        "cv_rmse": st.column_config.TextColumn("CV RMSE", alignment="right", help="Eğitim yılları içindeki yıl bazlı çapraz doğrulama (5 kat)"),
        "fit_seconds": st.column_config.NumberColumn("Süre (sn)", format="%.1f"),
    },
)
st.caption("Sütun başlığına tıklayarak sıralayabilirsiniz. Değerler test dönemine aittir; düşük MAE/RMSE ve yüksek R² daha iyidir.")

pivot = table.pivot(index="model", columns="variant", values="rmse")
gain = ((pivot["default"] - pivot["tuned"]) / pivot["default"] * 100)
top_gain = gain.idxmax()
bars = alt.Chart(table).mark_bar(height=11).encode(
    y=alt.Y("Model:N", title=None, sort=alt.EncodingSortField("rmse", op="min")),
    yOffset=alt.YOffset("Varyant:N", sort=["Varsayılan", "Optimize"]),
    x=alt.X("rmse:Q", title="RMSE (t/ha)", axis=tr_axis()),
    color=alt.Color("Varyant:N", title=None, scale=alt.Scale(domain=["Varsayılan", "Optimize"], range=[SERIES[2], ACCENT])),
    tooltip=["Model", "Varyant", alt.Tooltip("rmse:Q", format=".3f", title="RMSE")],
).properties(height=260)
st.altair_chart(bars, width="stretch")
st.caption(f"KNN ve ağaç tabanlı modeller doğrusal modellerin yaklaşık yarısı kadar hata yapıyor. Optimizasyon en çok "
           f"{MODEL_LABELS[top_gain]} modelini iyileştirdi (%{format_tr(gain[top_gain], 1)}); karar ağacında optimize "
           "model testte biraz daha kötü, çünkü arama eğitim yıllarındaki hatayı küçültür, test dönemini garanti etmez.")

with st.expander("En iyi hiperparametreler"):
    params = table[table["variant"] == "tuned"][["Model", "best_params", "cv_rmse"]].copy()
    params["best_params"] = params["best_params"].astype(str)
    st.dataframe(params, hide_index=True, width="stretch", column_config={
        "best_params": "Seçilen parametreler",
        "cv_rmse": st.column_config.NumberColumn("CV RMSE", format="%.3f")})

if report["split_comparison"]:
    section("Rastgele ve zamansal ayrım")
    split = pd.DataFrame(report["split_comparison"])
    wide = split.pivot(index="model", columns="split", values=["r2", "rmse"])
    wide.columns = [f"{m}_{s}" for m, s in wide.columns]
    wide = wide.reset_index()
    wide["Model"] = wide["model"].map(MODEL_LABELS)
    st.dataframe(wide[["Model", "r2_random", "r2_temporal", "rmse_random", "rmse_temporal"]], hide_index=True,
                 width="stretch", column_config={
                     "r2_random": st.column_config.NumberColumn("R² rastgele", format="%.3f"),
                     "r2_temporal": st.column_config.NumberColumn("R² zamansal", format="%.3f"),
                     "rmse_random": st.column_config.NumberColumn("RMSE rastgele", format="%.3f"),
                     "rmse_temporal": st.column_config.NumberColumn("RMSE zamansal", format="%.3f")})
    k = wide.set_index("model").loc[best]
    st.caption(f"Rastgele ayrımda aynı ülke-ürünün komşu yılları hem eğitimde hem testte olduğu için hata olduğundan "
               f"düşük görünür ({MODEL_LABELS[best]}: {format_tr(k['rmse_random'], 2)} yerine "
               f"{format_tr(k['rmse_temporal'], 2)} t/ha). Zamansal ayrım geleceği tahmin etmeyi dürüstçe ölçer.")

section(f"Ürün bazında hata ({MODEL_LABELS[best]})")
per_item = pd.DataFrame(report["per_item"]).sort_values("rmse", ascending=False)
item_chart = alt.Chart(per_item).mark_bar(color=ACCENT, height=14).encode(
    y=alt.Y("Item:N", title=None, sort="-x"), x=alt.X("rmse:Q", title="RMSE (t/ha)", axis=tr_axis()),
    tooltip=["Item", alt.Tooltip("rmse:Q", format=".2f"), alt.Tooltip("mae:Q", format=".2f"), "n"],
).properties(height=280)
st.altair_chart(item_chart, width="stretch")
worst, bestp = per_item.iloc[0], per_item.iloc[-1]
st.caption(f"En büyük hata {worst['Item']} ({format_tr(worst['rmse'], 2)} t/ha), en küçük {bestp['Item']} "
           f"({format_tr(bestp['rmse'], 2)} t/ha). Yüksek verimli yumru ürünlerde mutlak hata doğal olarak büyük.")

FIGURES = {
    "Tahmin ve gerçek": (["pred_vs_actual"], "Noktalar köşegene ne kadar yakınsa tahmin o kadar iyi; yüksek verimlerde dağılma artıyor."),
    "Hatalar": (["residuals"], "Hata, verim büyüdükçe genişliyor (huni şekli). Ortalama hata pozitif: modeller artan trendin gerisinde kalıyor."),
    "Öznitelik önemi": (["feature_importance"], "Random Forest'a göre en belirleyici bilgi ürün tipi; ardından pestisit, sıcaklık ve yağış. Soldaki grafik one-hot kolonları ham özniteliğe göre toplar."),
    "Doğrulama eğrileri": (["val_knn_k", "val_tree_depth"], "KNN'de küçük k ezberler, büyük k aşırı düzleştirir; ağaçta derinlik arttıkça eğitim hatası sıfıra iner ama doğrulama hatası bir noktadan sonra iyileşmez."),
    "Karar ağacı": (["tree_depth3"], "Derinliği 3 ile sınırlı ağaç: ilk bölmeler ürün tipine göre. Yapraklardaki değerler log(1 + verim) cinsinden."),
    "Aralık dışı": (["extrapolation"], "Türkiye / Buğday, diğer girişler 2013 değerinde. Ağaç ve orman eğitim aralığının dışında sabit tahmin verir; lineer ve polinom model çizgiyi sınırsız uzatır. KNN iklim girdisine neredeyse tepki vermez."),
}
WIDE = {"tree_depth3", "extrapolation", "feature_importance"}  # yatay geniş grafikler tam genişlikte
available = {name: spec for name, spec in FIGURES.items()
             if all((FIGURES_DIR / f"{s}.png").exists() for s in spec[0])}
if available:
    section("Analiz grafikleri")
    for tab, (stems, caption) in zip(st.tabs(list(available)), available.values()):
        with tab:
            if stems[0] in WIDE:
                st.image(str(FIGURES_DIR / f"{stems[0]}.png"), width="stretch")
            else:
                cols = st.columns(2)  # tek grafik de yarım genişlikte: oranlar sayfalar arasında tutarlı
                for col, stem in zip(cols, stems):
                    col.image(str(FIGURES_DIR / f"{stem}.png"), width="stretch")
            st.caption(caption)
