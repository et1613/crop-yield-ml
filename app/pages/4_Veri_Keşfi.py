"""Veri keşfi: ülke bazında verim trendleri ve dünya karşılaştırması."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st

from app.common import country_item_selectors, require_data, year_line_chart
from app.style import ACCENT, NEUTRAL, card, footnote, pill, setup_page, sidebar_scope, stat, stats, tech_label
from app.utils import COLUMN_LABELS, format_tr, history_note, history_status, item_label, items_for_country, tr_suffix

setup_page("Veri Keşfi", "Veri keşfi",
           "Bir ülkenin ürün verimlerinin yıllar içinde nasıl değiştiğini ve dünya ortalamasına göre nerede durduğunu görün.")

df = require_data()
sidebar_scope(df)

with card("filtre", "Ülke ve ürün"):
    country, item = country_item_selectors(df, "kesif", item_label_text="Ürün")
crop = item_label(item)

sub = df[df["Area"] == country]
local = sub[sub["Item"] == item].set_index("Year")["yield_t_ha"].rename(country)
world = df[df["Item"] == item].groupby("Year")["yield_t_ha"].mean().rename("Dünya ortalaması")
last_year = int(local.index.max())
local_last, world_last = float(local.loc[last_year]), float(world.loc[last_year])
gap = (local_last - world_last) / world_last * 100 if world_last > 0 else None
first_year = int(local.index.min())
growth = (local_last - float(local.loc[first_year])) / float(local.loc[first_year]) * 100 \
    if float(local.loc[first_year]) > 0 and last_year > first_year else None

gap_pill = pill(f"%{format_tr(abs(gap), 0)} {'üstünde' if gap >= 0 else 'altında'}", gap) if gap is not None else ""
growth_pill = pill(f"{tr_suffix(first_year, 'ablative')} bu yana %{format_tr(abs(growth), 0)}", growth) \
    if growth is not None else ""
stats(
    stat(f"{crop} verimi · {last_year}", format_tr(local_last, 2), "t/ha", growth_pill),
    stat(f"Dünya ortalaması · {last_year}", format_tr(world_last, 2), "t/ha", gap_pill),
    stat(f"{country} için veride", str(len(items_for_country(df, country))), "ürün"),
)
status = history_status(df, country, item)  # modellerin eğitim yılları: TEST_START_YEAR öncesi
if note := history_note(status, country, crop):
    (st.info if status["level"] == "short" else st.warning)(note)

with card("dunya", f"{crop}: {country} ve dünya ortalaması",
          "Dünya ortalaması, bu ürünü üreten tüm ülkelerin yıllık ortalamasıdır."):
    year_line_chart(world.to_frame().join(local, how="outer")[[country, "Dünya ortalaması"]], "Verim (t/ha)",
                    height=290, colors={country: ACCENT, "Dünya ortalaması": NEUTRAL}, dashed=("Dünya ortalaması",))

with card("urunler", f"{country}: tüm ürünler",
          f"Seçili ürün ({crop}) kalın çizgiyle gösterilir. Verimler çok farklı ölçeklerde; yumru ürünler en üstte."):
    wide = sub.pivot_table(index="Year", columns="Item", values="yield_t_ha")
    wide = wide[wide.iloc[-1].sort_values(ascending=False).index].rename(columns=item_label)
    year_line_chart(wide, "Verim (t/ha)", height=320, highlight=crop)

with card("iklim", f"{country}: iklim ve pestisit"):
    yearly = sub.groupby("Year")[["avg_temp", "pesticides_tonnes", "average_rain_fall_mm_per_year"]].mean()
    cc1, cc2, cc3 = st.columns([5, 5, 3], gap="medium")
    with cc1:
        year_line_chart(yearly[["avg_temp"]], "Sıcaklık (°C)", height=190)
    with cc2:
        year_line_chart(yearly[["pesticides_tonnes"]], "Pestisit (ton)", height=190)
    with cc3:
        rain = yearly["average_rain_fall_mm_per_year"]
        # Yağış her ülkede tüm yıllarda aynı (uzun dönem ortalaması): düz çizgi yerine tek değer
        if rain.nunique() == 1:
            stats(stat("Yıllık yağış", format_tr(float(rain.iloc[0]), 0), "mm",
                       '<div class="note">Uzun dönem ortalaması; veride her yıl aynı.</div>'))
        else:
            year_line_chart(yearly[["average_rain_fall_mm_per_year"]], "Yağış (mm/yıl)", height=190)

missing_years = sorted(set(range(df["Year"].min(), df["Year"].max() + 1)) - set(df["Year"].unique()))
gap_text = f" ({', '.join(map(str, missing_years))} yok)" if missing_years else ""
footnote(f"Veri {df['Year'].min()}–{df['Year'].max()} yıllarını kapsar{gap_text} ve {tr_suffix(df['Year'].max(), 'locative')} biter; "
         "bugünkü verimler daha yüksek olabilir. Pestisit, ülkenin ürüne özel olmayan toplam kullanımıdır; yağış "
         "uzun dönem ortalamasıdır. Kaynak: FAO ve Dünya Bankası.")

with st.expander("Teknik detaylar"):
    tech_label("Veri sınırları")
    st.markdown(
        "- **Pestisit** ülkenin o yılki toplam kullanımıdır (ton); ürüne özel değildir ve ülke büyüklüğüyle karışır.\n"
        "- **Yağış** her ülke için tüm yıllarda aynıdır; yıllık ölçüm değil, uzun dönem ortalamasıdır.\n"
        "- **Sıcaklık** büyük ülkelerde birden çok istasyondan geldiği için aynı ülke-ürün-yıl için ortalaması "
        "alındı; ülke ortalaması bölgesel farkları gizler.\n"
        "- **Kapsam:** Sudan yalnızca 2012–2013'te var, eğitimde hiç görülmedi.\n"
        "- **Dünya ortalaması** üretim miktarıyla ağırlıklı değildir; küçük ve büyük üreticiler aynı ağırlıktadır.\n"
        "- **Kaynak:** FAO (verim, pestisit) ve Dünya Bankası (yağış, sıcaklık), Kaggle derlemesi. Veri seti "
        f"{format_tr(len(df), 0)} satır, {df['Area'].nunique()} ülke ve {df['Item'].nunique()} ürün içerir.")
    tech_label(f"{country} ham verisi")
    raw_labels = {"Area": "Ülke", "Item": "Ürün", "yield_t_ha": "Verim (t/ha)", **COLUMN_LABELS}
    raw = sub.drop(columns=["hg/ha_yield"], errors="ignore").assign(Item=lambda d: d["Item"].map(item_label))
    st.dataframe(raw.rename(columns=raw_labels), width="stretch", hide_index=True)
