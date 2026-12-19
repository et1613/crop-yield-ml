"""İklim senaryosu: sıcaklık değişiminin tahmini verime etkisi."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from app.common import country_item_selectors, model_selector, require_artifacts, require_data
from app.style import ACCENT, AMBER, INK, section, setup_page, sidebar_scope, tr_axis
from app.utils import MODEL_LABELS, default_inputs, format_tr, scenario_curve, scenario_model_name, scenario_summary

setup_page("İklim Senaryosu", "İklim senaryosu",
           "Diğer koşullar sabitken ortalama sıcaklık değişirse tahmini verimin nasıl değişeceğini gösterir.")

df = require_data()
models, report = require_artifacts()


def signed(x: float, decimals: int = 2) -> str:
    """İşaretli Türkçe sayı: +1,25 / -0,50."""
    return f"{'-' if x < 0 else '+'}{format_tr(abs(x), decimals)}"


def signed_pct(x: float, decimals: int = 1) -> str:
    """İşaretli Türkçe yüzde: +%3,2 / -%1,0 (yüzde işareti sayıdan önce)."""
    return f"{'-' if x < 0 else '+'}%{format_tr(abs(x), decimals)}"


section("Senaryo ayarları")
c_sel, c_model = st.columns([2, 1], gap="medium")
with c_sel:
    country, item = country_item_selectors(df, "senaryo")
with c_model:
    model_name, model = model_selector(models, report, "senaryo", default=scenario_model_name(models))
lo, hi = st.slider("Sıcaklık değişimi aralığı", -3.0, 5.0, (-1.0, 3.0), step=0.25, format="%+.2f °C")
sidebar_scope(df, report, MODEL_LABELS[model_name])

if model_name == "knn":
    st.warning("KNN bu senaryoda düz bir çizgi verir: en yakın komşuları her zaman aynı ülke-ürünün geçmiş "
               "yıllarıdır ve sıcaklık değişince değişmez. İklim etkisi için ağaç tabanlı bir model seçin.")

base = default_inputs(df, country, item)
deltas = np.arange(lo, hi + 0.001, 0.25)
curve = scenario_curve(model, base, deltas)
# Yüzde değişim her zaman bugünkü sıcaklığa (değişim = 0) göre hesaplanır; aralık 0'ı içermese de
now = float(scenario_curve(model, base, [0.0])["yield_t_ha"].iloc[0])
end = float(curve["yield_t_ha"].iloc[-1])
summary = scenario_summary(curve, now)
t_min, t_max = report["train_ranges"]["avg_temp"]

section("Sonuç")
m1, m2 = st.columns(2)
m1.metric(f"Bugünkü tahmin ({format_tr(base['avg_temp'], 1)} °C, {base['Year']})", f"{format_tr(now, 2)} t/ha")
change = f"{signed_pct((end - now) / now * 100)} bugüne göre" if now > 0 else None
m2.metric(f"{signed(hi)} °C senaryosu", f"{format_tr(end, 2)} t/ha", change)


def pct_text(p):
    return f" (bugüne göre {signed_pct(p, 0)})" if p is not None else ""


st.markdown(
    f'<p class="result-note">Bu aralıkta en yüksek tahmin <b>{signed(summary["best_delta"])} °C</b>\'de '
    f'{format_tr(summary["best_yield"], 2)} t/ha{pct_text(summary["best_pct"])}, en düşük tahmin '
    f'<b>{signed(summary["worst_delta"])} °C</b>\'de {format_tr(summary["worst_yield"], 2)} t/ha'
    f'{pct_text(summary["worst_pct"])}.</p>', unsafe_allow_html=True)

# Grafik: eğri + bugünkü değer işareti + eğitim aralığı dışındaki bölgeler (soluk kehribar)
x = alt.X("delta_temp:Q", title="Sıcaklık değişimi (°C)", scale=alt.Scale(domain=[lo, hi], nice=False), axis=tr_axis())
y = alt.Y("yield_t_ha:Q", title="Tahmini verim (t/ha)", axis=tr_axis())
layers = []
zones = []
if base["avg_temp"] + hi > t_max:
    zones.append({"start": max(lo, t_max - base["avg_temp"]), "end": hi})
if base["avg_temp"] + lo < t_min:
    zones.append({"start": lo, "end": min(hi, t_min - base["avg_temp"])})
if zones:
    layers.append(alt.Chart(pd.DataFrame(zones)).mark_rect(color=AMBER, opacity=0.12).encode(
        x="start:Q", x2="end:Q"))
layers.append(alt.Chart(curve).mark_line(color=ACCENT).encode(
    x, y, tooltip=[alt.Tooltip("delta_temp:Q", title="Değişim (°C)"),
                   alt.Tooltip("yield_t_ha:Q", title="t/ha", format=".2f")]))
if lo <= 0 <= hi:
    marker = pd.DataFrame({"delta_temp": [0.0], "yield_t_ha": [now],
                           "label": [f"Bugün: {format_tr(base['avg_temp'], 1)} °C"]})
    layers.append(alt.Chart(marker).mark_rule(color=INK, strokeDash=[4, 4], opacity=0.6).encode(x="delta_temp:Q"))
    layers.append(alt.Chart(marker).mark_point(color=INK, size=70, filled=True).encode(x, y))
    layers.append(alt.Chart(marker).mark_text(align="left", dx=6, dy=-10, color=INK, fontSize=11).encode(
        x, y, text="label:N"))
st.altair_chart(alt.layer(*layers).properties(height=340), width="stretch")

if zones:
    st.warning(f"Soluk kehribar bölge, eğitim verisindeki sıcaklık aralığının ({format_tr(t_min, 1)}–"
               f"{format_tr(t_max, 1)} °C) dışında kalıyor. Bu bölgedeki tahminler ekstrapolasyondur.")
st.caption("Model, sıcaklıkla verim arasındaki korelasyonu öğrenir; nedensel bir iklim modeli değildir. "
           "Ağaç tabanlı modellerde eğri basamaklı görünür, çünkü bu modeller tahmini bölgelere ayırarak yapar.")
