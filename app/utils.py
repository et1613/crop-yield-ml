"""Streamlit sayfalarının ortak kullandığı yardımcılar (arayüzden bağımsız, test edilebilir)."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import NUM_COLS
from src.train import FEATURES, MODEL_NAMES

DEFAULT_COUNTRY = "Turkey"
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


def load_artifacts(models_dir: Path, report_path: Path) -> tuple[dict, dict] | None:
    """Eğitilmiş modelleri ve metrics.json'u yükler.

    metrics.json veya en iyi modelin dosyası yoksa None döner (sayfa uyarı gösterir).
    Diğer model dosyalarından eksik olan atlanır: Random Forest dosyası (~96 MB) GitHub'a
    konmadığı için repo klonlandığında sadece yeniden eğitilince gelir.
    """
    models_dir, report_path = Path(models_dir), Path(report_path)
    if not report_path.exists():
        return None
    report = json.loads(report_path.read_text(encoding="utf-8"))
    paths = {name: models_dir / f"{name}.joblib" for name in MODEL_NAMES}
    best = report.get("best_model")
    if best in paths and not paths[best].exists():
        # En iyi modelin kendi dosyası yoksa (ör. git'e konmayan random_forest) kopyası kullanılır
        paths[best] = models_dir / "best_model.joblib"
    if not paths.get(best, models_dir / "_").exists():
        return None
    models = {name: joblib.load(p) for name, p in paths.items() if p.exists()}
    return models, report


def default_country(df: pd.DataFrame) -> str:
    """Veride Türkiye varsa onu, yoksa alfabetik ilk ülkeyi döndürür."""
    countries = sorted(df["Area"].unique())
    return DEFAULT_COUNTRY if DEFAULT_COUNTRY in countries else countries[0]


def items_for_country(df: pd.DataFrame, country: str) -> list[str]:
    """Seçilen ülkede verisi olan ürünler (ülkede yetiştirilmeyen ürün seçilemesin diye)."""
    return sorted(df.loc[df["Area"] == country, "Item"].unique())


def default_inputs(df: pd.DataFrame, country: str, item: str) -> dict:
    """Formu doldurmak için o ülke ve ürünün verideki son yılına ait değerler."""
    row = df[(df["Area"] == country) & (df["Item"] == item)].sort_values("Year").iloc[-1]
    return {col: (row[col].item() if hasattr(row[col], "item") else row[col]) for col in FEATURES}


def predict_yield(model, inputs: dict) -> float:
    """Tek bir giriş için tahmini verim (t/ha). Verim negatif olamayacağı için 0'da kırpılır."""
    pred = float(model.predict(pd.DataFrame([inputs])[FEATURES])[0])
    return max(0.0, pred)


def extrapolation_flags(inputs: dict, train_ranges: dict) -> list[str]:
    """Eğitim verisinin aralığı dışında kalan sayısal girişlerin kolon adları."""
    return [c for c in NUM_COLS if c in train_ranges
            and not (train_ranges[c][0] <= inputs[c] <= train_ranges[c][1])]


def scenario_model_name(models: dict) -> str:
    """İklim senaryosu için varsayılan model.

    KNN en iyi test skorunu verse de tahmini sıcaklıkla değişmez: en yakın komşular her zaman aynı
    ülke-ürünün kayıtlarıdır (notebook 02, bölüm 8). Bu yüzden senaryoda iklime duyarlı bir ağaç
    modeli tercih edilir: varsa Random Forest, yoksa Karar Ağacı.
    """
    return "random_forest" if "random_forest" in models else "tree"


def scenario_curve(model, base_inputs: dict, deltas=np.arange(-1, 3.25, 0.25)) -> pd.DataFrame:
    """Sıcaklık değişimine (°C) göre tahmini verim eğrisi; diğer girişler sabit."""
    rows = pd.DataFrame([base_inputs] * len(deltas))
    rows["avg_temp"] = base_inputs["avg_temp"] + np.asarray(deltas)
    preds = np.clip(model.predict(rows[FEATURES]), 0, None)
    return pd.DataFrame({"delta_temp": np.asarray(deltas, dtype=float), "yield_t_ha": preds})
