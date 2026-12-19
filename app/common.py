"""Sayfaların ortak Streamlit parçaları: önbellekli veri/model yükleme ve seçim kutuları."""
import streamlit as st

from app.utils import (MODEL_LABELS, artifacts_signature, country_fallback_note, default_country, items_for_country,
                       load_artifacts)
from src.config import MODELS_DIR, REPORTS_DIR
from src.data import load_clean


@st.cache_data(show_spinner="Veri yükleniyor...")
def get_data():
    """Temiz veri. cache_data her çağrıda kopya döndürür; sayfalar tabloyu değiştirse de önbellek bozulmaz."""
    return load_clean()


@st.cache_resource(show_spinner="Modeller yükleniyor...")
def _artifacts(models_dir, report_path, signature):
    """Modeller tek kopya olarak paylaşılır (cache_resource); sayfalar onları sadece okur.

    signature (dosya adları, boyutları, değişme zamanları) anahtarın parçası: dosyalar değişince yeniden yüklenir.
    """
    return load_artifacts(models_dir, report_path)


def require_data():
    """Veri yoksa anlaşılır bir hata gösterip sayfayı durdurur."""
    try:
        return get_data()
    except FileNotFoundError:
        st.error("Veri bulunamadı. Kaggle'dan indirip `data/raw/yield_df.csv` olarak kaydedin ya da `data/processed/yield_clean.csv` dosyasının repoda olduğundan emin olun (README).")
        st.stop()


def require_artifacts():
    """Model dosyaları yoksa eğitim komutunu söyleyip sayfayı durdurur."""
    report_path = REPORTS_DIR / "metrics.json"
    artifacts = _artifacts(MODELS_DIR, report_path, artifacts_signature(MODELS_DIR, report_path))
    if artifacts is None:
        st.error("Model dosyaları bulunamadı veya okunamadı. Önce `python -m src.train` çalıştırın "
                 "(eğitim modelleri `models/`, metrikleri `reports/metrics.json` olarak kaydeder).")
        st.stop()
    return artifacts


def country_item_selectors(df, key: str):
    """Ülke ve ürün seçimi. Ürün listesi seçilen ülkenin verisiyle sınırlıdır."""
    countries = sorted(df["Area"].unique())
    col1, col2 = st.columns(2)
    country = col1.selectbox("Ülke", countries, index=countries.index(default_country(df)), key=f"{key}_country")
    items = items_for_country(df, country)
    item = col2.selectbox("Ürün", items, key=f"{key}_item")
    if note := country_fallback_note(df):
        st.caption(note)
    return country, item


def model_selector(models: dict, report: dict, key: str, default: str | None = None):
    """Tahmin modeli seçimi; varsayılan en iyi model (veya verilen default)."""
    names = list(models)
    best = report["best_model"]
    name = st.selectbox(
        "Tahmin modeli", names, index=names.index(default or best), key=f"{key}_model",
        format_func=lambda n: MODEL_LABELS[n] + (" · en iyi test skoru" if n == best else ""),
    )
    return name, models[name]


def year_line_chart(frame, y_title: str, height: int = 300):
    """Yıl indeksli (geniş) tabloyu çizgi grafiği olarak çizer; yıllar binlik ayraçsız (1990) görünür."""
    import altair as alt
    import pandas as pd

    from app.style import tr_axis

    data = pd.DataFrame(frame)
    data.index.name = "Year"
    long = data.reset_index().melt("Year", var_name="Seri", value_name="Değer").dropna()
    chart = alt.Chart(long).mark_line(point=True).encode(
        x=alt.X("Year:Q", title="Yıl", scale=alt.Scale(zero=False), axis=alt.Axis(format="d")),
        y=alt.Y("Değer:Q", title=y_title, axis=tr_axis()),
        color=alt.Color("Seri:N", title=None, legend=alt.Legend(orient="bottom") if data.shape[1] > 1 else None),
        tooltip=["Year:Q", "Seri:N", alt.Tooltip("Değer:Q", format=".2f")],
    ).properties(height=height)
    st.altair_chart(chart, width="stretch")
