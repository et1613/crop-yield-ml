"""Arayüzün ortak görünümü: sayfa başlığı, kartlar, sonuç kutuları, hafif CSS ve Altair grafik teması.

Renkler .streamlit/config.toml ile aynıdır. İş mantığı burada yoktur; sadece görünüm.
"""
from contextlib import contextmanager
from html import escape

import altair as alt
import streamlit as st

INK = "#1E2420"          # ana metin
MUTED = "#5F6861"        # açıklama metni
PAPER = "#F4F5F1"        # zemin
CARD = "#FFFFFF"         # kart zemini
BORDER = "#E1E5DD"       # ince çerçeve
GRID = "#ECEFE8"         # grafik ızgarası
ACCENT = "#2F5D46"       # orman yeşili vurgu
SAGE = "#78967E"         # adaçayı yeşili (ikincil seri); beyaz zeminde ≥ 3:1
SAGE_SOFT = "#E6EEE7"    # açık adaçayı zemin (özet kutusu, artış etiketi)
SLATE = "#3E5C76"        # tahmin noktası / ikinci seri
CLAY = "#9A4B3C"         # düşüş (uyarı değil, sadece yön)
CLAY_SOFT = "#F5E9E5"
NEUTRAL = "#8A918B"      # referans çizgileri (dünya ortalaması, geçmiş ortalama); beyaz zeminde ≥ 3:1
AMBER = "#9A6416"        # sadece uyarı / aralık dışı; küçük yazıda da ≥ 4,5:1
# Kategorik seriler: doğal, birbirinden ayırt edilebilir tonlar (kehribar uyarıya ayrıldığı için yok)
SERIES = ["#2F5D46", "#3E5C76", "#78967E", "#9C6B4E", "#5B605C",
          "#7C8A3A", "#6E5A6E", "#4F7C7A", "#B8A77A", "#A3A9A4"]

# Sayısal eksen etiketlerini Türkçe yazar: 50,000 → 50.000 ve 0.5 → 0,5 (sadece sayısal eksenlerde kullanılır)
TR_LABELS = "replace(replace(replace(datum.label, /,/g, '_'), /[.]/g, ','), /_/g, '.')"


def tr_axis(**kwargs) -> alt.Axis:
    """Türkçe sayı biçimli sayısal eksen."""
    return alt.Axis(labelExpr=TR_LABELS, **kwargs)


_CSS = f"""
<style>
.block-container {{ padding-top: 2.6rem; padding-bottom: 4rem; max-width: 1160px; }}
[data-testid="stDecoration"] {{ display: none; }}
[data-testid="stHeader"] {{ background: transparent; }}
h1 {{ font-size: 2rem !important; font-weight: 700 !important; letter-spacing: -0.02em; color: {INK};
      padding-bottom: 0.2rem !important; }}
.page-sub {{ color: {MUTED}; font-size: 1.02rem; margin: -0.3rem 0 1.6rem 0; max-width: 46rem; }}

/* Kartlar: st.container(key="card-...") */
/* Görsel ağırlık: gölge yok, ince çerçeve. Yuvarlaklık ölçeği: 10 px kart/bölüm, 8 px küçük kutu/uyarı */
[class*="st-key-card-"] {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 10px;
    padding: 1.15rem 1.3rem 0.9rem 1.3rem; }}
.card-title {{ font-size: 1rem; font-weight: 600; color: {INK}; margin: 0 0 0.1rem 0; }}
.card-hint {{ font-size: 0.88rem !important; color: {MUTED}; margin: 0 0 0.4rem 0; line-height: 1.45; }}

/* Ana sonuç kutusu */
.hero-label {{ font-size: 0.9rem; color: {MUTED}; margin-bottom: 0.15rem; }}
.hero-value {{ font-size: 3rem; font-weight: 700; color: {ACCENT}; letter-spacing: -0.03em; line-height: 1.1; }}
.hero-value span {{ font-size: 1.25rem; font-weight: 500; color: {MUTED}; letter-spacing: 0; margin-left: 0.25rem; }}
.hero-note {{ color: {INK}; font-size: 0.95rem; line-height: 1.55; margin: 0.8rem 0 0 0; }}
/* Streamlit son markdown öğesine −1rem alt boşluk veriyor; padding kart içi boşluğu korur */
.hero-meta {{ color: {MUTED}; font-size: 0.86rem !important; margin: 0.35rem 0 0 0; padding-bottom: 1rem; }}
.pill {{ display: inline-block; white-space: nowrap; font-size: 0.85rem; font-weight: 600; padding: 0.18rem 0.65rem;
         border-radius: 999px; margin-top: 0.55rem; }}
.pill.up {{ background: {SAGE_SOFT}; color: {ACCENT}; }}
.pill.down {{ background: {CLAY_SOFT}; color: {CLAY}; }}
.pill.flat {{ background: #EEF0EC; color: {MUTED}; }}

/* Küçük değer kutuları */
.stats {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(min(150px, 100%), 1fr)); gap: 12px; margin: 0.2rem 0 1rem 0; }}
.stat {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 8px; padding: 0.85rem 1rem; }}
/* Kart içindeki değer kutusu çerçevesiz: iç içe kutu olmaz */
[class*="st-key-card-"] .stat {{ border: none; background: transparent; padding: 0.2rem 0; }}
.stat .note {{ font-size: 0.84rem; color: {MUTED}; margin-top: 0.35rem; line-height: 1.45; }}
.stat .k {{ font-size: 0.84rem; color: {MUTED}; }}
.stat .v {{ font-size: 1.6rem; font-weight: 650; color: {INK}; letter-spacing: -0.02em; margin-top: 0.1rem; }}
.stat .v span {{ font-size: 0.95rem; font-weight: 500; color: {MUTED}; margin-left: 0.2rem; }}
.stat .pill {{ margin-top: 0.35rem; }}

/* Tek cümlelik özet */
.takeaway {{ background: {SAGE_SOFT}; border-radius: 8px; padding: 0.8rem 1rem; color: {INK};
             font-size: 0.98rem; line-height: 1.5; margin: 0 0 1rem 0; }}
.footnote {{ color: {MUTED}; font-size: 0.86rem !important; line-height: 1.55; margin-top: 1.2rem; }}

[data-testid="stExpander"] details {{ border: 1px solid {BORDER}; border-radius: 10px; background: {CARD}; }}
[data-testid="stExpander"] summary p {{ font-weight: 500; }}
[data-testid="stAlert"] {{ border-radius: 8px; }}
[data-testid="stSidebar"] {{ background: #EEF1EB; }}
.scope {{ font-size: 0.82rem; color: {MUTED}; line-height: 1.6; margin-top: 0.2rem; }}
.scope b {{ color: {INK}; font-weight: 600; }}
[data-testid="stNumberInputContainer"] input {{ padding-left: 0.6rem; padding-right: 0.2rem; }}
.tech-label {{ font-size: 0.9rem; font-weight: 600; color: {INK}; margin: 1rem 0 0.3rem 0; }}
</style>
"""


@alt.theme.register("tarla", enable=True)
def _altair_theme() -> alt.theme.ThemeConfig:
    """Tüm Altair grafikleri için ortak stil: ince ızgara, sade eksen, doğal renkler."""
    return {
        "config": {
            "background": "transparent",
            "font": "Source Sans, sans-serif",  # Streamlit'in yüklediği aile; başka ad tarayıcıyı Arial'a düşürür
            "view": {"stroke": None},
            "padding": {"top": 8, "right": 8, "bottom": 4, "left": 4},
            "axis": {"gridColor": GRID, "domainColor": BORDER, "tickColor": BORDER, "tickSize": 4,
                     "labelColor": MUTED, "titleColor": MUTED, "titleFontWeight": 500,
                     "labelFontSize": 11, "titleFontSize": 12, "titlePadding": 10, "labelPadding": 4},
            "axisX": {"grid": False},
            "legend": {"labelColor": INK, "titleColor": INK, "orient": "bottom", "labelFontSize": 12,
                       "offset": 8, "symbolSize": 70, "columnPadding": 10},  # dar ekranda taşmasın
            "range": {"category": SERIES},
            "line": {"strokeWidth": 2.2},
            "point": {"size": 28, "filled": True},
            "bar": {"color": ACCENT, "cornerRadiusEnd": 3},
        }
    }


def setup_page(page_title: str, heading: str, subtitle: str) -> None:
    """Sayfa ayarı + başlık + tek satırlık amaç cümlesi. Her sayfada ilk çağrılır."""
    st.set_page_config(page_title=page_title, page_icon=":material/agriculture:", layout="wide")
    st.markdown(_CSS, unsafe_allow_html=True)
    st.title(heading, anchor=False)
    st.markdown(f'<p class="page-sub">{subtitle}</p>', unsafe_allow_html=True)


@contextmanager
def card(key: str, title: str | None = None, hint: str | None = None):
    """Beyaz, ince çerçeveli kart. İçindeki Streamlit öğeleri kartın içinde çizilir."""
    with st.container(key=f"card-{key}"):
        if title:
            st.markdown(f'<p class="card-title">{title}</p>', unsafe_allow_html=True)
        if hint:
            st.markdown(f'<p class="card-hint">{hint}</p>', unsafe_allow_html=True)
        yield


def pill(text: str, direction: float | None) -> str:
    """Artış (yeşil), düşüş (kil rengi) veya nötr yön etiketi; HTML döndürür."""
    kind = "flat" if direction is None or abs(direction) < 1e-9 else ("up" if direction > 0 else "down")
    arrow = {"up": "▲ ", "down": "▼ ", "flat": ""}[kind]
    return f'<span class="pill {kind}">{arrow}{text}</span>'


def stat(label: str, value: str, unit: str = "", extra: str = "") -> str:
    """Küçük değer kutusu (HTML); birden çok kutu stats() ile yan yana dizilir."""
    unit_html = f"<span>{unit}</span>" if unit else ""
    return f'<div class="stat"><div class="k">{label}</div><div class="v">{value}{unit_html}</div>{extra}</div>'


def stats(*boxes: str) -> None:
    st.markdown('<div class="stats">' + "".join(boxes) + "</div>", unsafe_allow_html=True)


def takeaway(text: str) -> None:
    """Sayfanın tek cümlelik özeti (açık yeşil kutu)."""
    st.markdown(f'<div class="takeaway">{text}</div>', unsafe_allow_html=True)


def footnote(text: str) -> None:
    st.markdown(f'<p class="footnote">{text}</p>', unsafe_allow_html=True)


def tech_label(text: str) -> None:
    """Teknik detaylar bölümündeki küçük ara başlık."""
    st.markdown(f'<p class="tech-label">{text}</p>', unsafe_allow_html=True)


def sidebar_scope(df=None, model_label: str | None = None) -> None:
    """Kenar çubuğunda veri kaynağı ve kullanılan modeli kısa biçimde gösterir."""
    lines = ["<b>Veri</b> FAO ve Dünya Bankası"]
    if df is not None:
        lines.append(f"{df['Area'].nunique()} ülke · {df['Item'].nunique()} ürün · "
                     f"{df['Year'].min()}–{df['Year'].max()}")
    if model_label:
        lines.append(f"<b>Tahmin modeli</b> {escape(model_label)}")
    st.sidebar.markdown('<div class="scope">' + "<br>".join(lines) + "</div>", unsafe_allow_html=True)
