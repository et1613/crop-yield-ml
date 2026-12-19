"""İklim senaryosu: sıcaklık değişiminin tahmini verime etkisi."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import streamlit as st

from app.common import country_item_selectors, model_selector, require_artifacts, require_data
from app.utils import default_inputs, scenario_curve, scenario_model_name

st.set_page_config(page_title="İklim Senaryosu", page_icon="🌡️", layout="wide")
st.title("🌡️ İklim Senaryosu")
st.caption("Diğer koşullar sabitken ortalama sıcaklık değişirse tahmini verim nasıl değişir?")

df = require_data()
models, report = require_artifacts()

country, item = country_item_selectors(df, "senaryo")
model_name, model = model_selector(models, report, "senaryo", default=scenario_model_name(models))
if model_name == "knn":
    st.warning("KNN bu senaryoda düz bir çizgi verir: en yakın komşuları her zaman aynı ülke-ürünün geçmiş "
               "yıllarıdır, sıcaklık değişince bu komşular değişmez. İklim etkisini görmek için ağaç tabanlı "
               "bir model seçin.")
base = default_inputs(df, country, item)

lo, hi = st.slider("Sıcaklık değişimi aralığı (°C)", -3.0, 5.0, (-1.0, 3.0), step=0.25)
deltas = np.arange(lo, hi + 0.001, 0.25)
curve = scenario_curve(model, base, deltas)

st.line_chart(curve.set_index("delta_temp")["yield_t_ha"], height=380,
              x_label="Sıcaklık değişimi (°C)", y_label="Tahmini verim (t/ha)")

# Yüzde değişim her zaman bugünkü sıcaklığa (değişim = 0) göre hesaplanır; aralık 0'ı içermese de
now = float(scenario_curve(model, base, [0.0])["yield_t_ha"].iloc[0])
end = float(curve["yield_t_ha"].iloc[-1])
c1, c2 = st.columns(2)
c1.metric("Baz sıcaklık", f"{base['avg_temp']:.1f} °C ({base['Year']})")
change = f"{(end - now) / now * 100:+.1f}% (bugüne göre)" if now > 0 else None
c2.metric(f"{hi:+.2f} °C senaryosu", f"{end:.2f} t/ha", change)

t_min, t_max = report["train_ranges"]["avg_temp"]
if base["avg_temp"] + hi > t_max or base["avg_temp"] + lo < t_min:
    st.warning(f"⚠️ Senaryonun bir kısmı eğitim verisindeki sıcaklık aralığının ({t_min:.1f}–{t_max:.1f} °C) "
               "dışında. Bu bölgedeki tahminler ekstrapolasyondur.")
st.info("Not: Model, sıcaklıkla verim arasındaki **korelasyonu** öğrenir; nedensel bir iklim modeli değildir. "
        "Ağaç tabanlı modellerde (Karar Ağacı, Random Forest) eğri basamaklı görünür, çünkü bu modeller "
        "tahmini bölgelere ayırarak yapar.")
