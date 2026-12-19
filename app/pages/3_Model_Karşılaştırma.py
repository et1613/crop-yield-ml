"""Model karşılaştırma: hangi model ne kadar isabetli; teknik ayrıntılar en altta."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import altair as alt
import pandas as pd
import streamlit as st

from app.common import require_artifacts
from app.style import ACCENT, SAGE, SERIES, card, footnote, setup_page, sidebar_scope, stat, stats, takeaway, \
    tech_label, tr_axis
from app.utils import MODEL_LABELS, format_params, format_tr, item_label
from src.config import FIGURES_DIR

setup_page("Model Karşılaştırma", "Model karşılaştırma",
           "Beş farklı yöntemi, hiç görmedikleri yıllarda ne kadar isabetli tahmin yaptıklarına göre karşılaştırır.")

models, report = require_artifacts()
y0, y1 = report["test_years"]
best = report["best_model"]
sidebar_scope(None, f"{MODEL_LABELS[best]} (en isabetli)")

table = pd.DataFrame(report["models"])
table["Model"] = table["model"].map(MODEL_LABELS)
tuned = table[table["variant"] == "tuned"].sort_values("mae").reset_index(drop=True)
best_row = tuned[tuned["model"] == best].iloc[0]
others = tuned[tuned["model"] != best]
linear_like = tuned[tuned["model"].isin(["linear", "poly_ridge"])]

# --- Özet ---------------------------------------------------------------------------------------
close = others[others["mae"] <= best_row["mae"] * 1.5]
sentence = (f"<b>{MODEL_LABELS[best]}</b> en isabetli model: {y0}–{y1} yıllarında tahminleri gerçek verimden "
            f"ortalama <b>{format_tr(best_row['mae'], 2)} t/ha</b> saptı.")
if len(close):
    names = " ve ".join(f"{r.Model} ({format_tr(r.mae, 2)})" for r in close.itertuples())
    sentence += f" {names} buna yakın"
    if len(linear_like):
        ratio = linear_like["mae"].min() / best_row["mae"]
        sentence += f"; doğrusal modeller yaklaşık {format_tr(ratio, 1)} kat daha fazla sapıyor."
    else:
        sentence += "."
takeaway(sentence)

stats(
    stat("En isabetli model", MODEL_LABELS[best]),
    stat("Ortalama sapma", format_tr(best_row["mae"], 2), "t/ha"),
    stat("Açıkladığı değişim", f"%{format_tr(best_row['r2'] * 100, 0)}"),
)

left, right = st.columns([1, 1], gap="large")
with left:
    with card("sapma", "Ortalama sapma (t/ha)", "Kısa çubuk daha iyi. Değerler hiç görülmemiş test yıllarına ait."):
        bars = tuned.assign(Durum=lambda d: d["model"].eq(best).map({True: "En isabetli", False: "Diğer"}),
                            Etiket=lambda d: d["mae"].map(lambda v: format_tr(v, 2)))
        base = alt.Chart(bars).encode(
            y=alt.Y("Model:N", title=None, sort=list(bars["Model"]), axis=alt.Axis(labelLimit=220)),
            x=alt.X("mae:Q", title=None, axis=tr_axis(tickCount=5), scale=alt.Scale(domain=[0, bars["mae"].max() * 1.18])))
        chart = base.mark_bar(height=22).encode(
            color=alt.Color("Durum:N", legend=None, scale=alt.Scale(domain=["En isabetli", "Diğer"], range=[ACCENT, SAGE])),
            tooltip=[alt.Tooltip("Model:N"), alt.Tooltip("mae:Q", title="Ortalama sapma (t/ha)", format=".2f")],
        ) + base.mark_text(align="left", dx=6, fontSize=12, color="#1E2420").encode(text="Etiket:N")
        st.altair_chart(chart.properties(height=230), width="stretch")
with right:
    with card("tablo", "Özet tablo"):
        simple = pd.DataFrame({
            "Model": tuned["Model"],
            "Ortalama sapma": tuned["mae"].map(lambda v: f"{format_tr(v, 2)} t/ha"),
            "Açıklanan değişim": tuned["r2"].map(lambda v: f"%{format_tr(v * 100, 0)}"),
        })
        st.dataframe(simple, hide_index=True, width="stretch", column_config={
            "Ortalama sapma": st.column_config.TextColumn(help="Tahminin gerçek verimden ortalama ne kadar saptığı (MAE)."),
            "Açıklanan değişim": st.column_config.TextColumn(
                help="Verimdeki farkların ne kadarını açıklayabildiği (R²); %100 kusursuz demektir."),
        })

with card("urun", f"Hangi üründe ne kadar sapma? ({MODEL_LABELS[best]})",
          "Patates, manyok gibi yüksek verimli yumru ürünlerde sapma doğal olarak daha büyük."):
    per_item = pd.DataFrame(report["per_item"]).assign(Ürün=lambda d: d["Item"].map(item_label),
                                                       Etiket=lambda d: d["mae"].map(lambda v: format_tr(v, 2)))
    per_item = per_item.sort_values("mae", ascending=False)
    item_base = alt.Chart(per_item).encode(
        y=alt.Y("Ürün:N", title=None, sort="-x"),
        x=alt.X("mae:Q", title="Ortalama sapma (t/ha)", axis=tr_axis(tickCount=5),
                scale=alt.Scale(domain=[0, per_item["mae"].max() * 1.15])))
    item_chart = item_base.mark_bar(color=ACCENT, height=16).encode(
        tooltip=[alt.Tooltip("Ürün:N"), alt.Tooltip("mae:Q", title="Ortalama sapma (t/ha)", format=".2f"),
                 alt.Tooltip("n:Q", title="Test kaydı")]
    ) + item_base.mark_text(align="left", dx=5, fontSize=11, color="#5F6861").encode(
        text="Etiket:N")
    st.altair_chart(item_chart.properties(height=300), width="stretch")

footnote(f"Modeller {int(report['train_ranges']['Year'][0])}–{y0 - 1} verisiyle eğitildi ve {y0}–{y1} yıllarında "
         "sınandı; böylece gerçekten bilinmeyen yılları tahmin etme başarısı ölçüldü.")

# --- Teknik detaylar ------------------------------------------------------------------------------
FIGURES = {
    "Tahmin ve gerçek": (["pred_vs_actual"], "Noktalar köşegene ne kadar yakınsa tahmin o kadar iyi; yüksek verimlerde dağılma artıyor."),
    "Hatalar": (["residuals"], "Hata, verim büyüdükçe genişliyor (huni şekli). Ortalama hata pozitif: modeller artan trendin gerisinde kalıyor."),
    "Öznitelik önemi": (["feature_importance"], "Random Forest'a göre en belirleyici bilgi ürün tipi; ardından pestisit, sıcaklık ve yağış. Soldaki grafik one-hot kolonları ham özniteliğe göre toplar."),
    "Doğrulama eğrileri": (["val_knn_k", "val_tree_depth"], "KNN'de küçük k ezberler, büyük k aşırı düzleştirir; ağaçta derinlik arttıkça eğitim hatası sıfıra iner ama doğrulama hatası bir noktadan sonra iyileşmez."),
    "Karar ağacı": (["tree_depth3"], "Derinliği 3 ile sınırlı ağaç: ilk bölmeler ürün tipine göre. Yapraklardaki değerler log(1 + verim) cinsinden."),
    "Aralık dışı": (["extrapolation"], "Türkiye / Buğday, diğer girişler 2013 değerinde. Ağaç ve orman eğitim aralığının dışında sabit tahmin verir; lineer ve polinom model çizgiyi sınırsız uzatır. KNN iklim girdisine neredeyse tepki vermez."),
}
WIDE = {"tree_depth3", "extrapolation", "feature_importance"}  # yatay geniş grafikler tam genişlikte

with st.expander("Teknik detaylar"):
    tech_label("Değerlendirme yöntemi")
    st.markdown(f"Zamansal ayrım: eğitim 1990–{y0 - 1}, test {y0}–{y1}. Hiperparametreler yalnızca eğitim yılları "
                "içinde, yıl sınırına uyan 5 katlı zaman serisi çapraz doğrulamasıyla (CV) seçildi; ölçüt RMSE. "
                "Hedef log ölçekte öğrenilir, tahmin t/ha'ya geri çevrilir.")

    tech_label("Tüm metrikler (varsayılan ve optimize)")
    full = table.assign(Varyant=table["variant"].map({"default": "Varsayılan", "tuned": "Optimize"}))
    full["cv_rmse"] = pd.to_numeric(full["cv_rmse"], errors="coerce")
    st.dataframe(
        full.sort_values(["rmse"])[["Model", "Varyant", "r2", "mae", "rmse", "cv_rmse", "fit_seconds"]],
        hide_index=True, width="stretch",
        column_config={
            "r2": st.column_config.NumberColumn("R²", format="%.3f"),
            "mae": st.column_config.NumberColumn("MAE (t/ha)", format="%.3f"),
            "rmse": st.column_config.NumberColumn("RMSE (t/ha)", format="%.3f"),
            "cv_rmse": st.column_config.NumberColumn("CV RMSE", format="%.3f", help="Eğitim yılları içinde, 5 kat"),
            "fit_seconds": st.column_config.NumberColumn("Eğitim süresi (sn)", format="%.1f"),
        })

    pivot = table.pivot(index="model", columns="variant", values="rmse")
    gain = ((pivot["default"] - pivot["tuned"]) / pivot["default"] * 100)
    top_gain = gain.idxmax()
    variant_chart = alt.Chart(full).mark_bar(height=10).encode(
        y=alt.Y("Model:N", title=None, sort=alt.EncodingSortField("rmse", op="min")),
        yOffset=alt.YOffset("Varyant:N", sort=["Varsayılan", "Optimize"]),
        x=alt.X("rmse:Q", title="Test RMSE (t/ha)", axis=tr_axis(tickCount=5)),
        color=alt.Color("Varyant:N", title=None,
                        scale=alt.Scale(domain=["Varsayılan", "Optimize"], range=[SERIES[2], ACCENT])),
        tooltip=["Model", "Varyant", alt.Tooltip("rmse:Q", format=".3f", title="RMSE")],
    ).properties(height=240)
    st.altair_chart(variant_chart, width="stretch")
    st.caption(f"Optimizasyon en çok {MODEL_LABELS[top_gain]} modelini iyileştirdi (%{format_tr(gain[top_gain], 1)}). "
               "Karar ağacında optimize model testte biraz daha kötü: arama eğitim yıllarındaki hatayı küçültür, "
               "test dönemini garanti etmez.")

    tech_label("Seçilen hiperparametreler")
    params = tuned[["Model"]].assign(
        Seçilen=tuned["best_params"].map(format_params),
        Varsayılan=[format_params(table[(table["model"] == m) & (table["variant"] == "default")]["best_params"].iloc[0])
                    if ((table["model"] == m) & (table["variant"] == "default")).any() else "—" for m in tuned["model"]],
        CV=pd.to_numeric(tuned["cv_rmse"], errors="coerce"))
    st.dataframe(params, hide_index=True, width="stretch", column_config={
        "CV": st.column_config.NumberColumn("CV RMSE", format="%.3f")})

    if report["split_comparison"]:
        tech_label("Rastgele ve zamansal ayrım")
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
        st.caption(f"Rastgele ayrımda aynı ülke-ürünün komşu yılları hem eğitimde hem testte olduğu için hata "
                   f"olduğundan düşük görünür ({MODEL_LABELS[best]}: {format_tr(k['rmse_random'], 2)} yerine "
                   f"{format_tr(k['rmse_temporal'], 2)} t/ha). Zamansal ayrım geleceği tahmin etmeyi dürüstçe ölçer.")

    available = {name: spec for name, spec in FIGURES.items()
                 if all((FIGURES_DIR / f"{s}.png").exists() for s in spec[0])}
    if available:
        tech_label("Analiz grafikleri")
        choice = st.segmented_control("Grafik", list(available), default=list(available)[0],
                                      key="figure_choice", label_visibility="collapsed")
        stems, caption = available[choice or list(available)[0]]
        if stems[0] in WIDE:
            st.image(str(FIGURES_DIR / f"{stems[0]}.png"), width="stretch")
        else:
            cols = st.columns(2)  # tek grafik de yarım genişlikte: oranlar tutarlı kalsın
            for col, stem in zip(cols, stems):
                col.image(str(FIGURES_DIR / f"{stem}.png"), width="stretch")
        st.caption(caption)
