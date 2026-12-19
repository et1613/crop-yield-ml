"""Veri yükleme, temizleme, train/test ayrımı ve veri kontrolleri."""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import CLEAN_CSV, RANDOM_STATE, RAW_CSV, RAW_TARGET, TARGET, TEST_START_YEAR

KEYS = ["Area", "Item", "Year"]


def load_raw(path: Path = RAW_CSV) -> pd.DataFrame:
    """Kaggle'dan indirilen yield_df.csv dosyasını okur."""
    if not Path(path).exists():
        raise FileNotFoundError(
            f"{path} bulunamadı. Veriyi Kaggle'dan indirip data/raw/ klasörüne açın (README)."
        )
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Index kolonunu atar, tekrarları giderir, hedefi t/ha'ya çevirir, yıla göre sıralar.

    Aynı (ülke, ürün, yıl) için birden fazla satır varsa (sıcaklık şehir bazlı geldiği için),
    sıcaklıkların ortalaması alınarak tek satıra indirilir. Diğer kolonlar grup içinde aynıdır.
    """
    out = df.drop(columns=["Unnamed: 0"], errors="ignore").drop_duplicates()
    other_cols = [c for c in out.columns if c not in KEYS + ["avg_temp"]]
    agg = {c: "first" for c in other_cols} | {"avg_temp": "mean"}
    out = out.groupby(KEYS, as_index=False).agg(agg)
    out[TARGET] = out[RAW_TARGET] / 10000
    return out.sort_values(["Year", "Area", "Item"]).reset_index(drop=True)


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
    """Ham veri hakkında rapora girecek temel kontrolleri döndürür."""
    no_index = raw.drop(columns=["Unnamed: 0"], errors="ignore")
    deduped = no_index.drop_duplicates()
    return {
        "n_rows": int(len(raw)),
        "n_exact_duplicates": int(no_index.duplicated().sum()),
        "n_key_duplicates": int(deduped.duplicated(KEYS).sum()),
        "has_turkey": bool((raw["Area"] == "Turkey").any()),
        "rain_constant_per_country": bool(
            (no_index.groupby("Area")["average_rain_fall_mm_per_year"].nunique() == 1).all()
        ),
        "n_countries": int(raw["Area"].nunique()),
        "n_items": int(raw["Item"].nunique()),
        "year_min": int(raw["Year"].min()),
        "year_max": int(raw["Year"].max()),
        "n_missing": int(no_index.isna().sum().sum()),
    }
