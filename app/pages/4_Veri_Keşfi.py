"""Veri keşfi: ülke bazında verim trendleri ve dünya karşılaştırması."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st

from app.common import require_data, year_line_chart
from app.style import section, setup_page, sidebar_scope
from app.utils import COLUMN_LABELS, country_fallback_note, default_country, format_tr, items_for_country

setup_page("Veri Keşfi", "Veri keşfi",
           "Bir ülkenin ürün verimlerini zaman içinde ve dünya ortalamasıyla karşılaştırır.")

df = require_data()
sidebar_scope(df)

missing_years = sorted(set(range(df["Year"].min(), df["Year"].max() + 1)) - set(df["Year"].unique()))
st.markdown(
    f'<p class="result-note">{format_tr(len(df), 0)} satır · {df["Area"].nunique()} ülke · {df["Item"].nunique()} ürün · '
    f'{df["Year"].min()}–{df["Year"].max()}'
    + (f" ({', '.join(map(str, missing_years))} verisi yok)" if missing_years else "") + "</p>",
    unsafe_allow_html=True)

section("Filtre")
countries = sorted(df["Area"].unique())
c1, c2 = st.columns(2)
country = c1.selectbox("Ülke", countries, index=countries.index(default_country(df)))
items = items_for_country(df, country)
item = c2.selectbox("Dünya karşılaştırması için ürün", items)
if note := country_fallback_note(df):
    st.caption(note)
st.caption(f"{country} için veride {len(items)} ürün var; listede sadece bunlar görünür.")

sub = df[df["Area"] == country]

section(f"{country}: ürün bazında verim (t/ha)")
year_line_chart(sub.pivot_table(index="Year", columns="Item", values="yield_t_ha"), "Verim (t/ha)", height=320)

section(f"{item}: {country} ve dünya ortalaması")
world = df[df["Item"] == item].groupby("Year")["yield_t_ha"].mean().rename("Dünya ortalaması")
local = sub[sub["Item"] == item].set_index("Year")["yield_t_ha"].rename(country)
year_line_chart(world.to_frame().join(local), "Verim (t/ha)", height=280)
st.caption("Dünya ortalaması, o ürünü üreten tüm ülkelerin yıllık ortalamasıdır (üretim miktarıyla ağırlıklı değildir).")

section(f"{country}: iklim ve pestisit")
yearly = sub.groupby("Year")[["avg_temp", "pesticides_tonnes", "average_rain_fall_mm_per_year"]].mean()
cc1, cc2, cc3 = st.columns(3)
with cc1:
    year_line_chart(yearly[["avg_temp"]], "Sıcaklık (°C)", height=200)
with cc2:
    year_line_chart(yearly[["pesticides_tonnes"]], "Pestisit (ton)", height=200)
with cc3:
    year_line_chart(yearly[["average_rain_fall_mm_per_year"]], "Yağış (mm/yıl)", height=200)

st.info(
    "**Veri sınırları**\n\n"
    "- **Pestisit** ülkenin o yılki toplam kullanımıdır (ton); ürüne özel değildir ve ülke büyüklüğüyle karışır.\n"
    "- **Yağış** her ülke için tüm yıllarda aynıdır; yıllık ölçüm değil, uzun dönem ortalamasıdır.\n"
    "- **Sıcaklık** büyük ülkelerde birden çok istasyondan geldiği için aynı ülke-ürün-yıl için ortalaması alındı; "
    "ülke ortalaması bölgesel farkları gizler.\n"
    "- **Kapsam:** 1990–2013 (2003 yok). Sudan yalnızca 2012–2013'te var, eğitimde hiç görülmedi.\n"
    "- **Güncellik:** Veri 2013'te biter. Bugünkü verimler, özellikle tarımı hızla gelişen ülkelerde, grafiktekinden "
    "yüksek olabilir; tahminler bu dönemin ilişkilerine dayanır.\n"
    "- **Kaynak:** FAO (verim, pestisit) ve Dünya Bankası (yağış, sıcaklık), Kaggle derlemesi.")

with st.expander("Ham veriyi göster"):
    raw_labels = {"Area": "Ülke", "Item": "Ürün", "yield_t_ha": "Verim (t/ha)", **COLUMN_LABELS}
    st.dataframe(sub.drop(columns=["hg/ha_yield"], errors="ignore").rename(columns=raw_labels),
                 width="stretch", hide_index=True)
