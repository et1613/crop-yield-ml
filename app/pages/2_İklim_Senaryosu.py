"""İklim senaryosu: sıcaklık değişiminin tahmini verime etkisi."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from app.common import country_item_selectors, model_selector, require_artifacts, require_data
from app.style import ACCENT, AMBER, INK, MUTED, card, footnote, pill, setup_page, sidebar_scope, stat, stats, \
    takeaway, tech_label, tr_axis
from app.utils import (MODEL_LABELS, default_inputs, format_tr, history_note, history_status, item_label,
                       interactive_model_name, scenario_curve, scenario_summary, signed_pct)

setup_page("İklim Senaryosu", "İklim senaryosu",
           "Hava ısınır ya da soğursa verim nasıl değişir? Diğer koşullar aynı kalırken sıcaklığı değiştirip görün.")

df = require_data()
models, report = require_artifacts()


def signed(x: float, decimals: int = 2) -> str:
    """İşaretli Türkçe sayı: +1,25 / -0,50."""
    return f"{'-' if x < 0 else '+'}{format_tr(abs(x), decimals)}"


def deg(x: float) -> str:
    """Sıcaklık değişimi etiketi: +3 °C, -0,5 °C (gereksiz sıfırlar olmadan)."""
    text = signed(x, 2).rstrip("0").rstrip(",")
    return f"{text} °C"


with card("ayarlar", "Senaryo"):
    country, item = country_item_selectors(df, "senaryo")
    # select_slider: etiketler Türkçe ondalıkla (+0,25 °C); st.slider biçimi her zaman nokta kullanır
    steps = [round(float(x), 2) for x in np.arange(-3.0, 5.001, 0.25)]
    lo, hi = st.select_slider("Sıcaklık değişimi", options=steps, value=(-1.0, 3.0), format_func=deg,
                              help="Bugünkü ortalama sıcaklığa eklenecek en düşük ve en yüksek değişim.")
with st.expander("Gelişmiş: Model seçimi"):
    model_name, model = model_selector(models, report, "senaryo", default=interactive_model_name(models))
    st.caption(f"Varsayılan {MODEL_LABELS[interactive_model_name(models)]}: sıcaklık değişimine tepki veren en "
               f"isabetli model. Çapraz doğrulamada genel en iyi model {MODEL_LABELS[report['best_model']]}"
               + (", ama geçmiş yılları tekrarladığı için burada düz bir çizgi verir." if report["best_model"] == "knn"
                  else "."))
sidebar_scope(df, MODEL_LABELS[model_name])

if model_name == "knn":
    st.warning("KNN modeli sıcaklık değişimine tepki vermez; aynı ülke ve ürünün geçmiş yıllarına baktığı için "
               "çizgi düz çıkar. Etkiyi görmek için Random Forest veya Karar Ağacı seçin.")

base = default_inputs(df, country, item)
crop = item_label(item)
deltas = np.arange(lo, hi + 0.001, 0.25)
curve = scenario_curve(model, base, deltas)
# Yüzde değişim her zaman bugünkü sıcaklığa (değişim = 0) göre hesaplanır; aralık 0'ı içermese de
now = float(scenario_curve(model, base, [0.0])["yield_t_ha"].iloc[0])
end = float(curve["yield_t_ha"].iloc[-1])
summary = scenario_summary(curve, now)
end_pct = (end - now) / now * 100 if now > 0 else None
t_min, t_max = report["train_ranges"]["avg_temp"]

# Tek cümlelik özet: aralığın üst ucundaki değişim
if end_pct is None or abs(end_pct) < 0.5:
    message = (f"{country} / {crop} için sıcaklık {deg(hi)} değişse de tahmin edilen verim neredeyse aynı kalıyor "
               f"(yaklaşık {format_tr(now, 2)} t/ha).")
else:
    verb = "artıyor" if end_pct > 0 else "düşüyor"
    message = (f"{country} / {crop} için sıcaklık {deg(hi)} değişirse tahmin edilen verim "
               f"<b>%{format_tr(abs(end_pct), 0)} {verb}</b> ({format_tr(now, 2)} → {format_tr(end, 2)} t/ha).")
takeaway(message)
status = history_status(df, country, item, train_end=int(report["train_ranges"]["Year"][1]))
if note := history_note(status, country, crop, report, model_name):
    (st.info if status["level"] == "short" else st.warning)(note)

best_box = stat(f"En yüksek tahmin ({deg(summary['best_delta'])})", format_tr(summary["best_yield"], 2), "t/ha",
                pill(f"{signed_pct(summary['best_pct'], 0)} bugüne göre", summary["best_pct"])
                if summary["best_pct"] is not None else "")
stats(
    stat(f"Bugün · {format_tr(base['avg_temp'], 1)} °C", format_tr(now, 2), "t/ha"),
    stat(f"{deg(hi)} senaryosu", format_tr(end, 2), "t/ha",
         pill(f"{signed_pct(end_pct, 0)} bugüne göre", end_pct) if end_pct is not None else ""),
    best_box,
)

with card("grafik", "Sıcaklık değişimine göre tahmin edilen verim",
          "Kesikli çizgi bugünkü sıcaklığı, kehribar alan geçmiş veride görülmemiş sıcaklıkları gösterir."):
    x = alt.X("delta_temp:Q", title="Bugüne göre sıcaklık değişimi (°C)",
              scale=alt.Scale(domain=[lo, hi], nice=False), axis=tr_axis(tickCount=8))
    y = alt.Y("yield_t_ha:Q", title="Tahmin edilen verim (t/ha)", axis=tr_axis(tickCount=5))
    layers = []
    zones = []
    if base["avg_temp"] + hi > t_max:
        zones.append({"start": max(lo, t_max - base["avg_temp"]), "end": hi})
    if base["avg_temp"] + lo < t_min:
        zones.append({"start": lo, "end": min(hi, t_min - base["avg_temp"])})
    if zones:
        zdf = pd.DataFrame(zones).assign(label="Geçmiş veri dışı")
        layers.append(alt.Chart(zdf).mark_rect(color=AMBER, opacity=0.10).encode(x="start:Q", x2="end:Q"))
        layers.append(alt.Chart(zdf).mark_text(align="left", baseline="top", dx=6, dy=6, color=AMBER, fontSize=11,
                                               fontWeight=600).encode(x="start:Q", y=alt.value(0), text="label:N"))
    layers.append(alt.Chart(curve).mark_line(color=ACCENT, strokeWidth=2.6, interpolate="step-after"
                                             if model_name in ("tree", "random_forest") else "linear").encode(
        x, y, tooltip=[alt.Tooltip("delta_temp:Q", title="Değişim (°C)", format="+.2f"),
                       alt.Tooltip("yield_t_ha:Q", title="Tahmin (t/ha)", format=".2f")]))
    if lo <= 0 <= hi:
        marker = pd.DataFrame({"delta_temp": [0.0], "yield_t_ha": [now],
                               "label": [f"Bugün · {format_tr(base['avg_temp'], 1)} °C"]})
        layers.append(alt.Chart(marker).mark_rule(color=MUTED, strokeDash=[4, 4]).encode(x="delta_temp:Q"))
        layers.append(alt.Chart(marker).mark_point(color=INK, size=80, filled=True, opacity=1).encode(x, y))
        layers.append(alt.Chart(marker).mark_text(align="left", dx=8, dy=-12, color=INK, fontSize=12,
                                                  fontWeight=600).encode(x, y, text="label:N"))
    st.altair_chart(alt.layer(*layers).properties(height=330), width="stretch")

if zones:
    st.warning(f"Kehribar alandaki sıcaklıklar geçmiş verinin dışında ({format_tr(t_min, 1)}–{format_tr(t_max, 1)} °C). "
               "Buradaki değerler bir uzatmadır (ekstrapolasyon); temkinli okuyun.")

# Senaryo farklarını okumak için eşik: modelin bu durumdaki ortalama sapması (yeni ülkede çok daha büyük)
tuned = {m["model"]: m for m in report["models"] if m["variant"] == "tuned"}
unseen = {u["model"]: u for u in report.get("unseen_country", [])}
if status["level"] == "new_country" and model_name in unseen:
    where, mae = "hiç görülmemiş ülkelerde", unseen[model_name]["mae"]
else:
    where, mae = f"{report['test_years'][0]}–{report['test_years'][1]} testinde", tuned.get(model_name, {}).get("mae")
error_note = (f" Bu modelin tahminleri {where} ortalama {format_tr(mae, 2)} t/ha saptı; senaryolar arasındaki bundan "
              "küçük farkları kesin bir sonuç saymayın." if mae is not None else "")
footnote(f"Yıl ({base['Year']}), yağış ve pestisit son yıl değerlerinde sabit tutuldu. Model geçmişteki sıcaklık–verim "
         "ilişkisini öğrenir; bir iklim modeli değildir, sonuçlar neden-sonuç anlamına gelmez." + error_note)

with st.expander("Teknik detaylar"):
    tech_label("Nasıl hesaplanıyor?")
    st.markdown(f"Seçilen ülke ve ürünün son yıl girdileri alınır; yalnızca sıcaklık {deg(lo)} ile {deg(hi)} arasında "
                f"0,25 °C adımlarla değiştirilir ve her adım için **{MODEL_LABELS[model_name]}** tahmini çizilir.")
    tech_label("Neden basamaklı?")
    st.markdown("Karar ağacı ve Random Forest tahmini, veriyi eşik değerlerle bölgelere ayırarak yapar; sıcaklık bir "
                "eşiği geçene kadar tahmin değişmez. Eğitimde görülen en yüksek sıcaklığın ötesinde eğri düzleşir.")
    tech_label("Neden varsayılan KNN değil?")
    st.markdown("KNN genel isabette en iyisidir, ama en yakın komşuları hep aynı ülke ve ürünün geçmiş yıllarıdır; "
                "sıcaklığı değiştirmek komşuları değiştirmez. Bu yüzden senaryoda iklime duyarlı model kullanılır.")
