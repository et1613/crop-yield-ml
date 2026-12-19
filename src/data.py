"""Veri yükleme, temizleme, train/test ayrımı ve veri kontrolleri."""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import CLEAN_CSV, RANDOM_STATE, RAW_CSV, RAW_TARGET, REQUIRED_COLS, TARGET, TEST_START_YEAR

KEYS = ["Area", "Item", "Year"]
FOCUS_COUNTRY = "Turkey"  # rapordaki odak ülke; veride yoksa uygulama başka ülkeye düşer


def missing_columns(df: pd.DataFrame) -> list[str]:
    """Beklenen şemada olup veride olmayan kolonlar."""
    return [c for c in REQUIRED_COLS if c not in df.columns]


def load_raw(path: Path = RAW_CSV) -> pd.DataFrame:
    """Kaggle'dan indirilen yield_df.csv dosyasını okur."""
    if not Path(path).exists():
        raise FileNotFoundError(
            f"{path} bulunamadı. Veriyi Kaggle'dan indirip data/raw/ klasörüne açın (README)."
        )
    df = pd.read_csv(path)
    if missing := missing_columns(df):
        raise ValueError(f"{path} beklenen kolonları içermiyor: {', '.join(missing)}. Doğru dosya yield_df.csv olmalı.")
    return df


def _drop_index_and_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Index kolonunu (varsa) atar ve beklenen kolonlarda eksik değeri olan satırları çıkarır.

    Gerçek veride eksik değer yok (0); bu adım, eksik bir hedefin sessizce eğitime girmesini engeller.
    """
    out = df.drop(columns=["Unnamed: 0"], errors="ignore")
    return out.dropna(subset=[c for c in REQUIRED_COLS if c in out.columns])


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Index kolonunu atar, eksik satırları ve tekrarları giderir, hedefi t/ha'ya çevirir, yıla göre sıralar.

    1. Birebir kopyalar silinir.
    2. Aynı (ülke, ürün, yıl) için kalan satırlar (sıcaklık şehir/istasyon bazlı geldiği için)
       sıcaklık ortalaması alınarak tek satıra indirilir.
    Verim, yağış ve pestisit grup içinde aynı olmalıdır; değilse sessizce birini seçmek yerine hata verilir.
    """
    out = _drop_index_and_missing(df).drop_duplicates()
    other_cols = [c for c in out.columns if c not in KEYS + ["avg_temp"]]
    varying = [c for c in other_cols if (out.groupby(KEYS)[c].nunique() > 1).any()]
    if varying:
        raise ValueError(f"Aynı (ülke, ürün, yıl) için farklı değerler var: {', '.join(varying)}")
    agg = {c: "first" for c in other_cols} | {"avg_temp": "mean"}
    out = out.groupby(KEYS, as_index=False).agg(agg)
    out[TARGET] = out[RAW_TARGET] / 10000
    return out.sort_values(["Year", "Area", "Item"]).reset_index(drop=True)


def cleaning_summary(raw: pd.DataFrame) -> dict:
    """Temizlik adımlarında kalan satır sayıları (rapordaki öncesi/sonrası tablosu)."""
    no_missing = _drop_index_and_missing(raw)
    deduped = no_missing.drop_duplicates()
    per_key = deduped.groupby(KEYS).size()
    return {
        "raw_rows": int(len(raw)),
        "dropped_missing": int(len(raw) - len(no_missing)),
        "after_exact_dedup": int(len(deduped)),
        "after_key_merge": int(len(per_key)),
        "keys_merged": int((per_key > 1).sum()),
    }


def export_clean(df: pd.DataFrame, path: Path = CLEAN_CSV) -> Path:
    """Temizlenmiş veriyi CSV olarak kaydeder (repoya konur, ham veri lisansı/boyutu yüzünden)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def load_clean(raw_path: Path = RAW_CSV, clean_path: Path = CLEAN_CSV) -> pd.DataFrame:
    """Temiz veriyi döndürür: ham veri varsa onu temizler, yoksa kaydedilmiş temiz CSV'yi okur."""
    if Path(raw_path).exists():
        return clean(load_raw(raw_path))
    if Path(clean_path).exists():
        return pd.read_csv(clean_path)
    raise FileNotFoundError(
        f"Ne {raw_path} ne de {clean_path} bulundu. Veriyi Kaggle'dan indirip data/raw/ klasörüne açın (README)."
    )


def temporal_split(df: pd.DataFrame, test_start: int = TEST_START_YEAR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Zamansal ayrım: test_start'tan önceki yıllar eğitim, sonrası test."""
    train = df[df["Year"] < test_start].reset_index(drop=True)
    test = df[df["Year"] >= test_start].reset_index(drop=True)
    return train, test


def random_split(df: pd.DataFrame, test_size: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Karşılaştırma için klasik rastgele ayrım (ezber riskini göstermek için)."""
    train, test = train_test_split(df, test_size=test_size, random_state=RANDOM_STATE)
    return train.sort_values("Year", kind="stable").reset_index(drop=True), test.reset_index(drop=True)


def data_checks(raw: pd.DataFrame) -> dict:
    """Ham veri hakkında rapora girecek ölçülmüş kontrolleri döndürür.

    Rapor, README ve tasarım dokümanındaki veri sayıları bu fonksiyonun gerçek veride verdiği
    değerlerdir (tests/test_data.py::test_real_dataset_matches_documented_facts).
    """
    no_index = raw.drop(columns=["Unnamed: 0"], errors="ignore")
    deduped = no_index.drop_duplicates()
    years = set(raw["Year"].unique())
    is_test = raw["Year"] >= TEST_START_YEAR
    pest_constant = (
        bool((no_index.groupby(["Area", "Year"])["pesticides_tonnes"].nunique() <= 1).all())
        if "pesticides_tonnes" in no_index else None
    )
    rain_constant = (
        bool((no_index.groupby("Area")["average_rain_fall_mm_per_year"].nunique() == 1).all())
        if "average_rain_fall_mm_per_year" in no_index else None
    )
    return {
        "n_rows": int(len(raw)),
        "n_cols": int(raw.shape[1]),
        "missing_columns": missing_columns(raw),
        "n_missing": int(no_index.isna().sum().sum()),
        "n_exact_duplicates": int(no_index.duplicated().sum()),
        "n_key_duplicates": int(deduped.duplicated(KEYS).sum()),
        "max_rows_per_key": int(deduped.groupby(KEYS).size().max()),
        "year_min": int(raw["Year"].min()),
        "year_max": int(raw["Year"].max()),
        "missing_years": [y for y in range(int(raw["Year"].min()), int(raw["Year"].max()) + 1) if y not in years],
        "n_countries": int(raw["Area"].nunique()),
        "n_items": int(raw["Item"].nunique()),
        "rain_constant_per_country": rain_constant,
        "pesticides_constant_per_country_year": pest_constant,
        "has_turkey": bool((raw["Area"] == FOCUS_COUNTRY).any()),
        "turkey_items": sorted(raw.loc[raw["Area"] == FOCUS_COUNTRY, "Item"].unique().tolist()),
        "test_only_countries": sorted(set(raw.loc[is_test, "Area"]) - set(raw.loc[~is_test, "Area"])),
    }
