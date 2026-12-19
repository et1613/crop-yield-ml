"""Veri keşfi: ülke bazında verim trendleri ve dünya karşılaştırması."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st

from app.common import require_data, year_line_chart
from app.utils import default_country

st.set_page_config(page_title="Veri Keşfi", page_icon="🔎", layout="wide")
st.title("🔎 Veri Keşfi")

df = require_data()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Satır", f"{len(df):,}")
c2.metric("Ülke", df["Area"].nunique())
c3.metric("Ürün", df["Item"].nunique())
c4.metric("Yıllar", f"{df['Year'].min()}–{df['Year'].max()}")

countries = sorted(df["Area"].unique())
country = st.selectbox("Ülke", countries, index=countries.index(default_country(df)))
sub = df[df["Area"] == country]

st.subheader(f"{country}: ürün bazında verim trendi (t/ha)")
year_line_chart(sub.pivot_table(index="Year", columns="Item", values="yield_t_ha"), "Verim (t/ha)", height=350)

item = st.selectbox("Dünya karşılaştırması için ürün", sorted(sub["Item"].unique()))
world = df[df["Item"] == item].groupby("Year")["yield_t_ha"].mean().rename("Dünya ortalaması")
local = sub[sub["Item"] == item].set_index("Year")["yield_t_ha"].rename(country)
st.subheader(f"{item}: {country} vs. dünya ortalaması")
year_line_chart(world.to_frame().join(local), "Verim (t/ha)")

st.subheader(f"{country}: iklim ve pestisit")
cc1, cc2, cc3 = st.columns(3)
yearly = sub.groupby("Year")[["avg_temp", "pesticides_tonnes", "average_rain_fall_mm_per_year"]].mean()
with cc1:
    year_line_chart(yearly[["avg_temp"]], "Sıcaklık (°C)", height=220)
with cc2:
    year_line_chart(yearly[["pesticides_tonnes"]], "Pestisit (ton)", height=220)
with cc3:
    year_line_chart(yearly[["average_rain_fall_mm_per_year"]], "Yağış (mm)", height=220)

with st.expander("Ham veriyi göster"):
    st.dataframe(sub, width="stretch", hide_index=True)
