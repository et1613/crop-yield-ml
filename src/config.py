"""Proje genelinde kullanılan yollar, kolon adları ve sabitler."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT / "data" / "raw" / "yield_df.csv"
# Temizlenmiş veri (13.130 satır); ham veri olmayan ortamlarda (ör. Streamlit Cloud) uygulama bunu okur
CLEAN_CSV = ROOT / "data" / "processed" / "yield_clean.csv"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RAW_TARGET = "hg/ha_yield"  # ham hedef: hektogram/hektar
TARGET = "yield_t_ha"  # model hedefi: ton/hektar (hg/ha / 10000)

CAT_COLS = ["Area", "Item"]
NUM_COLS = ["Year", "average_rain_fall_mm_per_year", "pesticides_tonnes", "avg_temp"]
# yield_df.csv'de bulunması gereken kolonlar (ilk kolon "Unnamed: 0" indekstir, zorunlu değil)
REQUIRED_COLS = CAT_COLS + ["Year", RAW_TARGET] + NUM_COLS[1:]

TEST_START_YEAR = 2010  # zamansal ayrım: eğitim <= 2009, test >= 2010
RANDOM_STATE = 42

N_CLUSTERS = 4  # K-means iklim kümesi sayısı; EDA'da dirsek + silüet ile güncellenir
