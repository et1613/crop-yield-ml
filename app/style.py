"""Arayüzün ortak görünümü: sayfa başlığı, kapsam bilgisi, hafif CSS ve Altair grafik teması.

Renkler .streamlit/config.toml ile aynıdır. İş mantığı burada yoktur; sadece görünüm.
"""
import altair as alt
import streamlit as st

INK = "#1F2421"          # ana metin
MUTED = "#5E655F"        # açıklama metni
PAPER = "#F7F6F2"        # zemin
CARD = "#FFFFFF"         # kart zemini
BORDER = "#E2E0D8"       # ince çerçeve
GRID = "#ECEAE3"         # grafik ızgarası
ACCENT = "#2F5D46"       # koyu yeşil vurgu
AMBER = "#B7791F"        # sadece uyarı / aralık dışı
# Kategorik seriler: doğal, birbirinden ayırt edilebilir tonlar (kehribar uyarıya ayrıldığı için yok)
SERIES = ["#2F5D46", "#3E5C76", "#8AA68F", "#9C6B4E", "#5B605C",
          "#7C8A3A", "#6E5A6E", "#4F7C7A", "#B8A77A", "#A3A9A4"]

# Sayısal eksen etiketlerini Türkçe yazar: 50,000 → 50.000 ve 0.5 → 0,5 (sadece sayısal eksenlerde kullanılır)
TR_LABELS = "replace(replace(replace(datum.label, /,/g, '_'), /[.]/g, ','), /_/g, '.')"


def tr_axis(**kwargs) -> alt.Axis:
    """Türkçe sayı biçimli sayısal eksen."""
    return alt.Axis(labelExpr=TR_LABELS, **kwargs)


_CSS = f"""
<style>
.block-container {{ padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1180px; }}
h1 {{ font-size: 1.9rem !important; font-weight: 650 !important; letter-spacing: -0.01em; color: {INK}; }}
h2, h3 {{ font-weight: 600 !important; color: {INK}; }}
h3 {{ font-size: 1.15rem !important; margin-top: 0.6rem; }}
.page-sub {{ color: {MUTED}; font-size: 0.98rem; margin: -0.6rem 0 1.2rem 0; }}
.section-label {{ color: {ACCENT}; font-size: 0.88rem; font-weight: 600; letter-spacing: 0.01em;
                 margin: 0.5rem 0 0.15rem 0; padding-bottom: 0.2rem; border-bottom: 1px solid {BORDER}; }}
[data-testid="stMetric"] {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 6px;
                           padding: 0.8rem 1rem; min-height: 7.4rem; }}
[data-testid="stMetricLabel"] p {{ color: {MUTED}; font-size: 0.85rem; }}
[data-testid="stExpander"] details {{ border: 1px solid {BORDER}; border-radius: 6px; background: {CARD}; }}
[data-testid="stSidebar"] {{ border-right: 1px solid {BORDER}; }}
.scope {{ font-size: 0.82rem; color: {MUTED}; line-height: 1.55; border-top: 1px solid {BORDER};
          padding-top: 0.7rem; margin-top: 0.4rem; }}
.scope b {{ color: {INK}; font-weight: 600; }}
.result-note {{ color: {MUTED}; font-size: 0.88rem; margin-top: 0.35rem; }}
</style>
"""


@alt.theme.register("tarla", enable=True)
def _altair_theme() -> alt.theme.ThemeConfig:
    """Tüm Altair grafikleri için ortak stil: ince ızgara, sade eksen, doğal renkler."""
    return {
        "config": {
            "background": "transparent",
            "font": "Source Sans Pro, Source Sans 3, sans-serif",
            "view": {"stroke": None},
            "axis": {"gridColor": GRID, "domainColor": BORDER, "tickColor": BORDER,
                     "labelColor": MUTED, "titleColor": INK, "titleFontWeight": 500,
                     "labelFontSize": 11, "titleFontSize": 12},
            "legend": {"labelColor": INK, "titleColor": INK, "orient": "bottom", "labelFontSize": 11, "offset": 8},
            "range": {"category": SERIES},
            "line": {"strokeWidth": 2},
            "point": {"size": 30, "filled": True},
            "bar": {"color": ACCENT},
        }
    }


def setup_page(page_title: str, heading: str, subtitle: str) -> None:
    """Sayfa ayarı + başlık + tek satırlık amaç cümlesi. Her sayfada ilk çağrılır."""
    st.set_page_config(page_title=page_title, page_icon=":material/agriculture:", layout="wide")
    st.markdown(_CSS, unsafe_allow_html=True)
    st.title(heading)
    st.markdown(f'<p class="page-sub">{subtitle}</p>', unsafe_allow_html=True)


def section(label: str) -> None:
    """Küçük bölüm etiketi (büyük harfe çevrilmez: CSS Türkçe i/İ harfini bozar)."""
    st.markdown(f'<p class="section-label">{label}</p>', unsafe_allow_html=True)


def sidebar_scope(df=None, report: dict | None = None, model_label: str | None = None) -> None:
    """Kenar çubuğunda veri ve ayrım kapsamını kısa biçimde gösterir."""
    lines = ["<b>Veri</b> FAO &amp; Dünya Bankası (Kaggle)"]
    if df is not None:
        lines.append(f"{df['Area'].nunique()} ülke · {df['Item'].nunique()} ürün · "
                     f"{df['Year'].min()}–{df['Year'].max()}")
    if report:
        y0, y1 = report["test_years"]
        lines.append(f"<b>Ayrım</b> 1990–{y0 - 1} eğitim · {y0}–{y1} test")
    if model_label:
        lines.append(f"<b>Model</b> {model_label}")
    st.sidebar.markdown('<div class="scope">' + "<br>".join(lines) + "</div>", unsafe_allow_html=True)
