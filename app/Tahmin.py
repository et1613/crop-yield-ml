"""Streamlit giriş sayfası: ürün verimi tahmini.  Çalıştırma:  streamlit run app/Tahmin.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import altair as alt
import pandas as pd
import streamlit as st

from app.common import country_item_selectors, model_selector, require_artifacts, require_data
from app.utils import COLUMN_LABELS, MODEL_LABELS, default_inputs, extrapolation_flags, predict_yield

st.set_page_config(page_title="Ürün Verimi Tahmini", page_icon="🌾", layout="wide")
st.title("🌾 Ürün Verimi Tahmini")
st.caption("Ülke, ürün, iklim ve pestisit bilgisinden hektar başına verim (t/ha) tahmini. "
           "Veri: FAO & Dünya Bankası (Kaggle), 1990–2013.")

df = require_data()
models, report = require_artifacts()

country, item = country_item_selectors(df, "tahmin")
defaults = default_inputs(df, country, item)
st.info(f"Form, **{country} / {item}** için verideki son yılın ({defaults['Year']}) değerleriyle dolduruldu. "
        "Değerleri değiştirerek farklı senaryoları deneyebilirsiniz.")

k = f"{country}_{item}"  # ülke/ürün değişince form yeni varsayılanlarla yenilensin
c1, c2, c3, c4 = st.columns(4)
inputs = {
    "Area": country,
    "Item": item,
    "Year": c1.number_input(COLUMN_LABELS["Year"], 1990, 2040, int(defaults["Year"]), key=f"y_{k}"),
    "average_rain_fall_mm_per_year": c2.number_input(
        COLUMN_LABELS["average_rain_fall_mm_per_year"], 0.0, 5000.0,
        float(defaults["average_rain_fall_mm_per_year"]), step=10.0, key=f"r_{k}"),
    "pesticides_tonnes": c3.number_input(
        COLUMN_LABELS["pesticides_tonnes"], 0.0, 1_000_000.0, float(defaults["pesticides_tonnes"]),
        step=100.0, key=f"p_{k}"),
    "avg_temp": c4.number_input(COLUMN_LABELS["avg_temp"], -10.0, 45.0, float(defaults["avg_temp"]),
                                step=0.1, key=f"t_{k}"),
}
model_name, model = model_selector(models, report, "tahmin")
if model_name == "knn":
    st.caption("ℹ️ KNN, seçilen ülke-ürünün en yakın yıllarındaki verime bakar. Sıcaklık, yağış ve pestisit "
               "değişiklikleri tahmini çok az etkiler. İklim etkisini görmek için Random Forest veya "
               "Karar Ağacı seçin.")

pred = predict_yield(model, inputs)
history = df[(df["Area"] == country) & (df["Item"] == item)]
mean_yield = history["yield_t_ha"].mean()

m1, m2, m3 = st.columns(3)
m1.metric("Tahmini verim", f"{pred:.2f} t/ha", f"{pred - mean_yield:+.2f} t/ha (geçmiş ort.'ya göre)")
m2.metric("Geçmiş ortalama", f"{mean_yield:.2f} t/ha")
m3.metric(f"Son gerçek değer ({int(history['Year'].iloc[-1])})", f"{history['yield_t_ha'].iloc[-1]:.2f} t/ha")

flags = extrapolation_flags(inputs, report["train_ranges"])
year_max = int(report["train_ranges"]["Year"][1])
if "Year" in flags and inputs["Year"] > year_max:
    # Eğitim sonrası yılları tahmin etmek projenin amacı (test dönemi 2010–2013); ayrı ve yumuşak not
    flags.remove("Year")
    if model_name in ("knn", "tree", "random_forest"):
        # Ağaçlar ve KNN eğitim aralığı dışına ekstrapolasyon yapamaz: 2009 sonrası tüm yıllar aynı sonucu verir
        st.info(f"ℹ️ Modeller 1990–{year_max} verisiyle eğitildi. **{MODEL_LABELS[model_name]}** {year_max} sonrasına "
                f"ekstrapolasyon yapamaz, bu yüzden {year_max}'dan sonraki bütün yıllar (neredeyse) **aynı tahmini** "
                "verir: ağaçta 2010 ile 2030 aynı yaprağa düşer, KNN'de en yakın komşular değişmez. Yılın etkisini "
                "görmek için Lineer veya Polinom modeli seçin; bu modeller trendi uzatır ama genel isabetleri daha düşüktür.")
    else:
        st.info(f"ℹ️ Modeller 1990–{year_max} verisiyle eğitildi. **{MODEL_LABELS[model_name]}** yıl trendini "
                f"{year_max} sonrasına uzatır; uzak yıllarda bu tahmin belirsizdir.")
if flags:
    st.warning("⚠️ Şu girişler eğitim verisinin aralığı dışında: "
               + ", ".join(COLUMN_LABELS[f] for f in flags)
               + ". Model bu bölgeyi hiç görmedi; tahmin güvenilir olmayabilir "
               "(ağaç tabanlı modeller aralık dışında sabit değer verir).")

st.subheader("Geçmiş verim ve tahmin")
points = pd.concat([
    history[["Year", "yield_t_ha"]].assign(Seri="Gerçek verim"),
    pd.DataFrame({"Year": [inputs["Year"]], "yield_t_ha": [pred], "Seri": ["Tahmin"]}),
])
chart = alt.Chart(points).mark_line(point=alt.OverlayMarkDef(size=90, filled=True)).encode(
    x=alt.X("Year:Q", title="Yıl", scale=alt.Scale(zero=False), axis=alt.Axis(format="d")),
    y=alt.Y("yield_t_ha:Q", title="Verim (t/ha)"),
    color=alt.Color("Seri:N", title=None),
).properties(height=350)
st.altair_chart(chart, width="stretch")
