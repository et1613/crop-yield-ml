"""Streamlit giriş sayfası: ürün verimi tahmini.  Çalıştırma:  streamlit run app/Tahmin.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import altair as alt
import pandas as pd
import streamlit as st

from app.common import country_item_selectors, model_selector, require_artifacts, require_data
from app.style import ACCENT, SERIES, section, setup_page, sidebar_scope, tr_axis
from app.utils import MODEL_LABELS, default_inputs, extrapolation_details, extrapolation_flags, format_tr, predict_yield

setup_page("Ürün Verimi Tahmini", "Ürün verimi tahmini",
           "Bir ülke ve ürün için hektar başına verimi (t/ha) iklim ve girdi koşullarına göre tahmin eder.")

df = require_data()
models, report = require_artifacts()

left, right = st.columns([5, 7], gap="large")

with left:
    section("Konum ve ürün")
    country, item = country_item_selectors(df, "tahmin")
    defaults = default_inputs(df, country, item)

    section("İklim ve girdiler")
    k = f"{country}_{item}"  # ülke/ürün değişince form yeni varsayılanlarla yenilensin
    r1, r2 = st.columns(2), st.columns(2)
    inputs = {
        "Area": country,
        "Item": item,
        "Year": r1[0].number_input("Yıl", 1990, 2040, int(defaults["Year"]), key=f"y_{k}"),
        "avg_temp": r1[1].number_input("Ortalama sıcaklık (°C)", -10.0, 45.0, float(defaults["avg_temp"]),
                                       step=0.1, key=f"t_{k}"),
        "average_rain_fall_mm_per_year": r2[0].number_input(
            "Yağış (mm/yıl)", 0.0, 5000.0, float(defaults["average_rain_fall_mm_per_year"]), step=10.0,
            format="%.0f", key=f"r_{k}", help="Veride her ülke için tüm yıllarda aynıdır (uzun dönem ortalaması)."),
        "pesticides_tonnes": r2[1].number_input(
            "Pestisit (ton)", 0.0, 1_000_000.0, float(defaults["pesticides_tonnes"]),
            step=100.0, format="%.0f", key=f"p_{k}", help="Ülkenin toplam kullanımı; ürüne özel değildir."),
    }
    st.caption(f"Değerler {country} / {item} için verideki son yılla ({defaults['Year']}) dolduruldu.")

    current = st.session_state.get("tahmin_model", report["best_model"])
    with st.expander(f"Model: {MODEL_LABELS.get(current, current)}"):
        model_name, model = model_selector(models, report, "tahmin")
        st.caption("Varsayılan, test döneminde (2010–2013) en düşük hatayı veren modeldir.")
        if model_name == "knn":
            st.caption("KNN, aynı ülke-ürünün en yakın yıllarına bakar; sıcaklık, yağış ve pestisit "
                       "değişiklikleri tahmini çok az etkiler. İklim etkisi için Random Forest veya Karar Ağacı seçin.")

sidebar_scope(df, report, MODEL_LABELS[model_name])

pred = predict_yield(model, inputs)
history = df[(df["Area"] == country) & (df["Item"] == item)]
mean_yield = history["yield_t_ha"].mean()
last_year, last_value = int(history["Year"].iloc[-1]), history["yield_t_ha"].iloc[-1]
diff = pred - mean_yield

with right:
    section("Sonuç")
    st.metric("Tahmini verim", f"{format_tr(pred, 2)} t/ha",
              f"{'-' if diff < 0 else '+'}{format_tr(abs(diff), 2)} t/ha geçmiş ortalamaya göre")
    pct = f"%{format_tr(abs(diff) / mean_yield * 100, 0)}" if mean_yield > 0 else ""
    direction = "üstünde" if diff >= 0 else "altında"
    st.markdown(
        f'<p class="result-note">{country} / {item} için {history["Year"].min()}–{last_year} ortalaması '
        f"<b>{format_tr(mean_yield, 2)} t/ha</b>, son gerçek değer <b>{format_tr(last_value, 2)} t/ha</b> "
        f"({last_year}). Tahmin, geçmiş ortalamanın {pct} {direction}.</p>",
        unsafe_allow_html=True)

    flags = extrapolation_flags(inputs, report["train_ranges"])
    year_max = int(report["train_ranges"]["Year"][1])
    if "Year" in flags and inputs["Year"] > year_max:
        # Eğitim sonrası yılları tahmin etmek projenin amacı (test dönemi 2010–2013); ayrı ve yumuşak not
        flags.remove("Year")
        # Gerçek verinin olduğu test yıllarında kısa not; verinin bittiği yıldan sonra belirgin kutu
        note = st.info if inputs["Year"] > int(df["Year"].max()) else st.caption
        if model_name in ("knn", "tree", "random_forest"):
            # Ağaçlar ve KNN eğitim aralığı dışına ekstrapolasyon yapamaz: 2009 sonrası tüm yıllar aynı sonucu verir
            note(f"Modeller 1990–{year_max} verisiyle eğitildi. {MODEL_LABELS[model_name]} {year_max} sonrasına "
                    f"ekstrapolasyon yapamaz; {year_max}'dan sonraki bütün yıllar (neredeyse) **aynı tahmini** verir. "
                    "Yılın etkisini görmek için Lineer veya Polinom modeli seçin (trendi uzatırlar, ama genel "
                    "isabetleri daha düşüktür).")
        else:
            note(f"Modeller 1990–{year_max} verisiyle eğitildi. {MODEL_LABELS[model_name]} yıl trendini "
                    f"{year_max} sonrasına uzatır; uzak yıllarda bu tahmin belirsizdir.")
    if flags:
        details = "\n".join(f"- {line}" for line in extrapolation_details(inputs, report["train_ranges"], flags))
        st.warning("**Eğitim aralığı dışındaki girişler**\n\n" + details +
                   "\n\nModel bu değerleri hiç görmedi; tahmin güvenilir olmayabilir. "
                   "Ağaç tabanlı modeller aralık dışında sabit değer verir.")

    section("Geçmiş verim ve tahmin")
    points = pd.concat([
        history[["Year", "yield_t_ha"]].assign(Seri="Gerçek verim"),
        pd.DataFrame({"Year": [inputs["Year"]], "yield_t_ha": [pred], "Seri": ["Tahmin"]}),
    ])
    color = alt.Color("Seri:N", title=None, scale=alt.Scale(domain=["Gerçek verim", "Tahmin"], range=[ACCENT, SERIES[1]]))
    x = alt.X("Year:Q", title="Yıl", scale=alt.Scale(zero=False), axis=alt.Axis(format="d"))
    y = alt.Y("yield_t_ha:Q", title="Verim (t/ha)", axis=tr_axis())
    tip = [alt.Tooltip("Year:Q", title="Yıl"), alt.Tooltip("yield_t_ha:Q", title="t/ha", format=".2f")]
    line = alt.Chart(points[points["Seri"] == "Gerçek verim"]).mark_line(point=True).encode(x, y, color, tooltip=tip)
    dot = alt.Chart(points[points["Seri"] == "Tahmin"]).mark_point(size=140, filled=True, shape="diamond").encode(
        x, y, color, tooltip=tip)
    st.altair_chart((line + dot).properties(height=300), width="stretch")
