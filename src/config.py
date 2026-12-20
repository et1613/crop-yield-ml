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

N_CLUSTERS = 4  # K-means iklim kümesi sayısı; eğitim verisinde dirsek + silüet ile seçildi (notebook 01)

# Arayüzde ve grafiklerde gösterilen Türkçe adlar (kod adları İngilizce kalır)
MODEL_LABELS = {
    "linear": "Lineer Regresyon",
    "poly_ridge": "Polinom Regresyon + Ridge",
    "knn": "KNN Regresyon",
    "tree": "Karar Ağacı",
    "random_forest": "Random Forest",
}
COLUMN_LABELS = {
    "Year": "Yıl",
    "average_rain_fall_mm_per_year": "Yıllık yağış (mm)",
    "pesticides_tonnes": "Pestisit (ton)",
    "avg_temp": "Ortalama sıcaklık (°C)",
}
# Veri setindeki (FAO) İngilizce ürün adlarının arayüzde ve grafiklerde görünen Türkçe karşılıkları; veri değişmez
ITEM_LABELS = {
    "Cassava": "Manyok", "Maize": "Mısır", "Plantains and others": "Plantain muzu",
    "Potatoes": "Patates", "Rice, paddy": "Çeltik", "Sorghum": "Sorgum", "Soybeans": "Soya fasulyesi",
    "Sweet potatoes": "Tatlı patates", "Wheat": "Buğday", "Yams": "Yam",
}
# Makine öğrenmesi kullanmayan karşılaştırma tahminleri (src/evaluate.py::naive_predictions)
NAIVE_LABELS = {
    "persistence": "Naif: son yılın verimi",
    "series_mean": "Naif: ülke-ürün ortalaması",
    "item_mean": "Naif: ürün ortalaması",
}
