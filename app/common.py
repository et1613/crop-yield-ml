"""Sayfaların ortak Streamlit parçaları: önbellekli veri/model yükleme ve seçim kutuları."""
import streamlit as st

from app.utils import MODEL_LABELS, default_country, items_for_country, load_artifacts
from src.config import MODELS_DIR, REPORTS_DIR
from src.data import clean, load_raw


@st.cache_data(show_spinner="Veri yükleniyor...")
def get_data():
    return clean(load_raw())


@st.cache_resource(show_spinner="Modeller yükleniyor...")
def _artifacts():
    return load_artifacts(MODELS_DIR, REPORTS_DIR / "metrics.json")


def require_data():
    """Veri yoksa anlaşılır bir hata gösterip sayfayı durdurur."""
    try:
        return get_data()
    except FileNotFoundError:
        st.error("Veri bulunamadı. Kaggle'dan indirip `data/raw/yield_df.csv` olarak kaydedin (README).")
        st.stop()


def require_artifacts():
    """Model dosyaları yoksa eğitim komutunu söyleyip sayfayı durdurur."""
    artifacts = _artifacts()
    if artifacts is None:
        st.error("Model dosyaları bulunamadı. Önce `python -m src.train` çalıştırın.")
        st.stop()
    return artifacts


def country_item_selectors(df, key: str):
    """Ülke ve ürün seçimi. Ürün listesi seçilen ülkenin verisiyle sınırlıdır."""
    countries = sorted(df["Area"].unique())
    col1, col2 = st.columns(2)
    country = col1.selectbox("Ülke", countries, index=countries.index(default_country(df)), key=f"{key}_country")
    items = items_for_country(df, country)
    item = col2.selectbox("Ürün", items, key=f"{key}_item")
    return country, item


def model_selector(models: dict, report: dict, key: str):
    """Tahmin modeli seçimi; varsayılan en iyi model."""
    names = list(models)
    best = report["best_model"]
    name = st.selectbox(
        "Tahmin modeli", names, index=names.index(best), key=f"{key}_model",
        format_func=lambda n: MODEL_LABELS[n] + ("  ⭐ en iyi" if n == best else ""),
    )
    return name, models[name]
