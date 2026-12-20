"""Arayüzün ortak görünümü: sayfa başlığı, kartlar, sonuç kutuları, hafif CSS ve Altair grafik teması.

Renkler .streamlit/config.toml ile aynıdır. İş mantığı burada yoktur; sadece görünüm.
"""
from contextlib import contextmanager
from html import escape

import altair as alt
import streamlit as st

# Kömür rengi bloklar + hasat turuncusu vurgu. Parlak turuncu (BRAND) yalnızca koyu zeminde kullanılır;
# açık zeminde aynı ailenin koyu tonları (ACCENT, PRIMARY) okunabilirlik sınırlarını sağlar.
CHARCOAL = "#231F20"     # başlık bandı, kenar çubuğu
CHARCOAL_2 = "#2E292A"   # koyu zeminde ikinci yüzey
BRAND = "#F3A537"        # hasat turuncusu: koyu zeminde üst etiket, çizgi, seçili menü
SIDEBAR_TEXT = "#E9E6E1" # koyu zeminde metin
INK = "#231F20"          # ana metin
MUTED = "#625C58"        # açıklama metni
PAPER = "#F7F6F3"        # zemin
CARD = "#FFFFFF"         # kart zemini
BORDER = "#E6E2DC"       # ince çerçeve
GRID = "#EEEBE6"         # grafik ızgarası
ACCENT = "#C77A0E"       # ana veri rengi (çizgi, en iyi model çubuğu); beyaz zeminde ≥ 3:1
PRIMARY = "#A86300"      # seçili düğme yazısı, kaydırıcı; küçük yazıda ≥ 4,5:1
BRAND_SOFT = "#FDF3E4"   # açık turuncu zemin (özet kutusu)
SECONDARY = "#6E6862"    # ikincil çubuklar (diğer modeller); beyaz zeminde ≥ 3:1
SLATE = "#3E5C76"        # tahmin noktası / ikinci seri
GREEN = "#2F6B3F"        # artış (yalnızca yön)
GREEN_SOFT = "#E7F1E9"
CLAY = "#A8432F"         # düşüş (uyarı değil, sadece yön)
CLAY_SOFT = "#F8E9E5"
NEUTRAL = "#8A8580"      # referans çizgileri (dünya ortalaması, geçmiş ortalama); beyaz zeminde ≥ 3:1
# Kategorik seriler: turuncu ve kömür başta, ardından birbirinden ayırt edilebilir toprak tonları
SERIES = ["#C77A0E", "#3A3536", "#3E5C76", "#7C8A3A", "#A8432F",
          "#3F7F7A", "#7A5C7A", "#B8A07A", "#2F6B3F", "#A39E98"]

# Sayısal eksen etiketlerini Türkçe yazar: 50,000 → 50.000 ve 0.5 → 0,5 (sadece sayısal eksenlerde kullanılır)
TR_LABELS = "replace(replace(replace(datum.label, /,/g, '_'), /[.]/g, ','), /_/g, '.')"


def tr_axis(**kwargs) -> alt.Axis:
    """Türkçe sayı biçimli sayısal eksen."""
    return alt.Axis(labelExpr=TR_LABELS, **kwargs)


_CSS = f"""
<style>
.block-container {{ padding-top: 2.2rem; padding-bottom: 4rem; max-width: 1160px; }}
[data-testid="stDecoration"] {{ display: none; }}
[data-testid="stHeader"] {{ background: transparent; }}

/* Başlık bandı: kömür zemin, turuncu üst etiket ve kısa çizgi, çok kalın başlık */
.st-key-hero {{ background: {CHARCOAL}; border-radius: 14px; padding: 2.1rem 2.4rem 1.9rem 2.4rem;
    margin-bottom: 1.4rem; gap: 0.35rem; }}
/* Streamlit markdown kutusuna −1rem alt boşluk verir; bantta sıfırlanır, aralıklar aşağıda açıkça verilir */
.st-key-hero [data-testid="stMarkdownContainer"] {{ margin-bottom: 0 !important; }}
.eyebrow {{ color: {BRAND}; font-size: 0.74rem !important; font-weight: 700; letter-spacing: 0.16em;
    margin: 0 0 0.45rem 0 !important; }}
.st-key-hero h1 {{ color: #FFFFFF !important; font-size: 2.5rem !important; font-weight: 800 !important;
    letter-spacing: -0.025em; line-height: 1.1; padding: 0 !important; }}
.st-key-hero .bar {{ width: 56px; height: 3px; background: {BRAND}; border-radius: 2px; margin: 0.5rem 0 0.9rem 0; }}
.page-sub {{ color: rgba(255,255,255,0.78); font-size: 1.04rem; margin: 0 !important; max-width: 46rem; line-height: 1.55; }}
@media (max-width: 640px) {{
  .st-key-hero {{ padding: 1.5rem 1.3rem 1.3rem 1.3rem; border-radius: 12px; }}
  .st-key-hero h1 {{ font-size: 1.9rem !important; }}
}}

/* Kartlar: st.container(key="card-...") */
/* Görsel ağırlık: gölge yok, ince çerçeve. Yuvarlaklık ölçeği: 10 px kart/bölüm, 8 px küçük kutu/uyarı */
[class*="st-key-card-"] {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 12px;
    padding: 1.2rem 1.35rem 0.9rem 1.35rem; }}
.card-title {{ font-size: 1.05rem; font-weight: 750; color: {INK}; margin: 0 0 0.1rem 0; letter-spacing: -0.01em; }}
.card-hint {{ font-size: 0.88rem !important; color: {MUTED}; margin: 0 0 0.4rem 0; line-height: 1.45; }}

/* Ana sonuç kutusu */
.hero-label {{ font-size: 0.9rem; color: {MUTED}; margin-bottom: 0.15rem; }}
.hero-value {{ font-size: 3.2rem; font-weight: 800; color: {INK}; letter-spacing: -0.035em; line-height: 1.1; }}
.hero-value span {{ font-size: 1.25rem; font-weight: 500; color: {MUTED}; letter-spacing: 0; margin-left: 0.25rem; }}
.hero-note {{ color: {INK}; font-size: 0.95rem; line-height: 1.55; margin: 0.8rem 0 0 0; }}
/* Streamlit son markdown öğesine −1rem alt boşluk veriyor; padding kart içi boşluğu korur */
.hero-meta {{ color: {MUTED}; font-size: 0.86rem !important; margin: 0.35rem 0 0 0; padding-bottom: 1rem; }}
.pill {{ display: inline-block; white-space: nowrap; font-size: 0.85rem; font-weight: 600; padding: 0.18rem 0.65rem;
         border-radius: 999px; margin-top: 0.55rem; }}
.pill.up {{ background: {GREEN_SOFT}; color: {GREEN}; }}
.pill.down {{ background: {CLAY_SOFT}; color: {CLAY}; }}
.pill.flat {{ background: #F0EEEA; color: {MUTED}; }}

/* Küçük değer kutuları */
.stats {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(min(150px, 100%), 1fr)); gap: 12px; margin: 0.2rem 0 1rem 0; }}
.stat {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 12px; padding: 0.95rem 1.1rem; }}
/* Kart içindeki değer kutusu çerçevesiz: iç içe kutu olmaz */
[class*="st-key-card-"] .stat {{ border: none; background: transparent; padding: 0.2rem 0; }}
.stat .note {{ font-size: 0.84rem; color: {MUTED}; margin-top: 0.35rem; line-height: 1.45; }}
.stat .k {{ font-size: 0.84rem; color: {MUTED}; }}
.stat .v {{ font-size: 1.7rem; font-weight: 800; color: {INK}; letter-spacing: -0.03em; margin-top: 0.1rem; }}
.stat .v span {{ font-size: 0.95rem; font-weight: 500; color: {MUTED}; margin-left: 0.2rem; }}
.stat .pill {{ margin-top: 0.35rem; }}

/* Tek cümlelik özet */
.takeaway {{ background: {BRAND_SOFT}; border-left: 4px solid {BRAND}; border-radius: 4px 10px 10px 4px;
             padding: 0.85rem 1.1rem; color: {INK};
             font-size: 0.98rem; line-height: 1.5; margin: 0 0 1rem 0; }}
.footnote {{ color: {MUTED}; font-size: 0.86rem !important; line-height: 1.55; margin-top: 1.2rem; }}

[data-testid="stExpander"] details {{ border: 1px solid {BORDER}; border-radius: 12px; background: {CARD}; }}
[data-testid="stExpander"] summary p {{ font-weight: 600; }}
[data-testid="stAlert"] {{ border-radius: 10px; }}
/* Seçim düğmeleri hap biçiminde */
[data-testid="stButtonGroup"] button {{ border-radius: 999px !important; padding-left: 1rem; padding-right: 1rem; }}

/* Kenar çubuğu: kömür zemin (renkler config.toml [theme.sidebar]); seçili sayfa turuncu çizgiyle */
[data-testid="stSidebarNav"] a {{ border-radius: 8px; }}
[data-testid="stSidebarNav"] a span {{ color: rgba(255,255,255,0.72); }}
[data-testid="stSidebarNav"] a[aria-current="page"] {{ background: rgba(243,165,55,0.14);
    border-left: 3px solid {BRAND}; border-radius: 2px 8px 8px 2px; }}
[data-testid="stSidebarNav"] a[aria-current="page"] span {{ color: {BRAND}; font-weight: 700; }}
[data-testid="stSidebarNav"] a:hover span {{ color: #FFFFFF; }}
.brand-mark {{ color: #FFFFFF; font-weight: 800; font-size: 1.05rem; letter-spacing: -0.01em; margin: 0; }}
.brand-mark span {{ color: {BRAND}; }}
.scope {{ font-size: 0.82rem; color: rgba(255,255,255,0.66); line-height: 1.6; margin-top: 0.2rem; }}
.scope b {{ color: {SIDEBAR_TEXT}; font-weight: 600; }}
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


EYEBROW = "MAKİNE ÖĞRENMESİ · ÜRÜN VERİMİ"  # Türkçe büyük harf elle yazıldı (CSS uppercase İ/I'yi bozar)


def setup_page(page_title: str, heading: str, subtitle: str) -> None:
    """Sayfa ayarı + kömür renkli başlık bandı (üst etiket, başlık, amaç cümlesi). Her sayfada ilk çağrılır."""
    st.set_page_config(page_title=page_title, page_icon=":material/agriculture:", layout="wide")
    st.markdown(_CSS, unsafe_allow_html=True)
    with st.container(key="hero"):
        st.markdown(f'<p class="eyebrow">{EYEBROW}</p>', unsafe_allow_html=True)
        st.title(heading, anchor=False)
        st.markdown(f'<div class="bar"></div><p class="page-sub">{subtitle}</p>', unsafe_allow_html=True)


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
    """Sayfanın tek cümlelik özeti (açık turuncu, sol çizgili kutu)."""
    st.markdown(f'<div class="takeaway">{text}</div>', unsafe_allow_html=True)


def footnote(text: str) -> None:
    st.markdown(f'<p class="footnote">{text}</p>', unsafe_allow_html=True)


def tech_label(text: str) -> None:
    """Teknik detaylar bölümündeki küçük ara başlık."""
    st.markdown(f'<p class="tech-label">{text}</p>', unsafe_allow_html=True)


def sidebar_scope(df=None, model_label: str | None = None) -> None:
    """Kenar çubuğunda veri kaynağı ve kullanılan modeli kısa biçimde gösterir."""
    st.sidebar.markdown('<p class="brand-mark">Ürün <span>Verimi</span></p>', unsafe_allow_html=True)
    lines = ["<b>Veri</b> FAO ve Dünya Bankası"]
    if df is not None:
        lines.append(f"{df['Area'].nunique()} ülke · {df['Item'].nunique()} ürün · "
                     f"{df['Year'].min()}–{df['Year'].max()}")
    if model_label:
        lines.append(f"<b>Tahmin modeli</b> {escape(model_label)}")
    st.sidebar.markdown('<div class="scope">' + "<br>".join(lines) + "</div>", unsafe_allow_html=True)
