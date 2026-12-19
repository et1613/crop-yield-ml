"""İklim senaryosu: sıcaklık değişiminin tahmini verime etkisi."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import streamlit as st

from app.common import country_item_selectors, model_selector, require_artifacts, require_data
from app.utils import default_inputs, scenario_curve

st.set_page_config(page_title="İklim Senaryosu", page_icon="🌡️", layout="wide")
st.title("🌡️ İklim Senaryosu")
st.caption("Diğer koşullar sabitken ortalama sıcaklık değişirse tahmini verim nasıl değişir?")

df = require_data()
models, report = require_artifacts()

country, item = country_item_selectors(df, "senaryo")
model_name, model = model_selector(models, report, "senaryo")
base = default_inputs(df, country, item)

lo, hi = st.slider("Sıcaklık değişimi aralığı (°C)", -3.0, 5.0, (-1.0, 3.0), step=0.25)
deltas = np.arange(lo, hi + 0.001, 0.25)
curve = scenario_curve(model, base, deltas)

st.line_chart(curve.rename(columns={"delta_temp": "Sıcaklık değişimi (°C)", "yield_t_ha": "Tahmini verim (t/ha)"})
              .set_index("Sıcaklık değişimi (°C)"), height=380)

now = float(np.interp(0, curve["delta_temp"], curve["yield_t_ha"])) if lo <= 0 <= hi else None
end = float(curve["yield_t_ha"].iloc[-1])
c1, c2 = st.columns(2)
c1.metric("Baz sıcaklık", f"{base['avg_temp']:.1f} °C ({base['Year']})")
if now:
    c2.metric(f"+{hi:.2f} °C senaryosu", f"{end:.2f} t/ha", f"{(end - now) / now * 100:+.1f}%")

t_min, t_max = report["train_ranges"]["avg_temp"]
if base["avg_temp"] + hi > t_max or base["avg_temp"] + lo < t_min:
    st.warning(f"⚠️ Senaryonun bir kısmı eğitim verisindeki sıcaklık aralığının ({t_min:.1f}–{t_max:.1f} °C) "
               "dışında. Bu bölgedeki tahminler ekstrapolasyondur.")
st.info("Not: Model, sıcaklıkla verim arasındaki **korelasyonu** öğrenir; nedensel bir iklim modeli değildir. "
        "Ağaç tabanlı modellerde (Karar Ağacı, Random Forest) eğri basamaklı görünür, çünkü bu modeller "
        "tahmini bölgelere ayırarak yapar.")
