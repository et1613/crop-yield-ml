import pytest
import numpy as np

from app.utils import (
    default_country,
    default_inputs,
    extrapolation_flags,
    items_for_country,
    load_artifacts,
    predict_yield,
    scenario_curve,
)
from src.data import clean


class ConstModel:
    """Sabit tahmin yapan sahte model (negatif tahmin senaryosu için)."""

    def __init__(self, value):
        self.value = value

    def predict(self, X):
        return np.full(len(X), self.value, dtype=float)


class TempModel:
    """Sıcaklığa bağlı tahmin yapan sahte model."""

    def predict(self, X):
        return 10 - 0.5 * X["avg_temp"].to_numpy()


def test_default_country_fallback(toy_df):
    df = clean(toy_df)
    assert default_country(df) == "Turkey"
    assert default_country(df[df.Area != "Turkey"]) == "Albania"


def test_items_for_country(toy_df):
    df = clean(toy_df)
    df = df[~((df.Area == "Albania") & (df.Item == "Maize"))]
    assert items_for_country(df, "Albania") == ["Wheat"]
    assert items_for_country(df, "Turkey") == ["Maize", "Wheat"]


def test_default_inputs_last_year(toy_df):
    df = clean(toy_df)
    inputs = default_inputs(df, "Turkey", "Wheat")
    assert inputs["Year"] == 2012
    assert set(inputs) == {"Area", "Item", "Year", "average_rain_fall_mm_per_year", "pesticides_tonnes", "avg_temp"}


def test_extrapolation_flags():
    ranges = {"Year": [1990, 2009], "avg_temp": [1.3, 30.6],
              "average_rain_fall_mm_per_year": [51, 3240], "pesticides_tonnes": [0.04, 367778]}
    inside = {"Year": 2000, "avg_temp": 15, "average_rain_fall_mm_per_year": 600, "pesticides_tonnes": 100}
    assert extrapolation_flags(inside, ranges) == []
    outside = inside | {"Year": 2030, "avg_temp": 40}
    assert set(extrapolation_flags(outside, ranges)) == {"Year", "avg_temp"}


def test_prediction_non_negative(toy_df):
    inputs = default_inputs(clean(toy_df), "Turkey", "Wheat")
    assert predict_yield(ConstModel(-3.0), inputs) == 0.0
    assert predict_yield(ConstModel(4.5), inputs) == 4.5


def test_missing_artifacts_message(tmp_path):
    assert load_artifacts(tmp_path, tmp_path / "metrics.json") is None


def test_load_artifacts_skips_missing_optional_model(tmp_path):
    import json

    import joblib

    from src.train import MODEL_NAMES

    for name in MODEL_NAMES:
        if name != "random_forest":  # repoya girmeyen büyük model
            joblib.dump(ConstModel(1.0), tmp_path / f"{name}.joblib")
    (tmp_path / "metrics.json").write_text(json.dumps({"best_model": "knn"}), encoding="utf-8")
    models, report = load_artifacts(tmp_path, tmp_path / "metrics.json")
    assert "random_forest" not in models
    assert "knn" in models and report["best_model"] == "knn"


def test_load_artifacts_requires_best_model(tmp_path):
    import json

    import joblib

    joblib.dump(ConstModel(1.0), tmp_path / "linear.joblib")
    (tmp_path / "metrics.json").write_text(json.dumps({"best_model": "knn"}), encoding="utf-8")
    assert load_artifacts(tmp_path, tmp_path / "metrics.json") is None


def test_load_artifacts_falls_back_to_best_model_file(tmp_path, toy_df):
    import json

    import joblib

    # En iyi model random_forest ama dosyası repoda yok; best_model.joblib var
    joblib.dump(ConstModel(3.0), tmp_path / "best_model.joblib")
    joblib.dump(ConstModel(1.0), tmp_path / "knn.joblib")
    (tmp_path / "metrics.json").write_text(json.dumps({"best_model": "random_forest"}), encoding="utf-8")
    models, _ = load_artifacts(tmp_path, tmp_path / "metrics.json")
    assert set(models) == {"random_forest", "knn"}
    inputs = default_inputs(clean(toy_df), "Turkey", "Wheat")
    assert predict_yield(models["random_forest"], inputs) == 3.0


def test_scenario_model_prefers_climate_sensitive():
    from app.utils import scenario_model_name

    all_models = {n: object() for n in ["linear", "poly_ridge", "knn", "tree", "random_forest"]}
    assert scenario_model_name(all_models) == "random_forest"
    without_rf = {n: m for n, m in all_models.items() if n != "random_forest"}
    assert scenario_model_name(without_rf) == "tree"


def test_scenario_curve_shape(toy_df):
    inputs = default_inputs(clean(toy_df), "Turkey", "Wheat")
    deltas = np.arange(-1, 3.25, 0.25)
    curve = scenario_curve(TempModel(), inputs, deltas)
    assert list(curve.columns) == ["delta_temp", "yield_t_ha"]
    assert len(curve) == len(deltas)
    assert curve["yield_t_ha"].is_monotonic_decreasing


def test_extrapolation_details_lists_value_and_range():
    from app.utils import extrapolation_details

    ranges = {"avg_temp": [1.88, 30.32], "pesticides_tonnes": [0.04, 335742.0]}
    lines = extrapolation_details({"avg_temp": 40.0, "pesticides_tonnes": 0.0}, ranges, ["avg_temp", "pesticides_tonnes"])
    assert lines[0] == "Ortalama sıcaklık: 40,0 °C (eğitim aralığı 1,9–30,3 °C)"
    assert lines[1] == "Pestisit: 0 ton (eğitim aralığı 0,04–335.742 ton)"


def test_scenario_summary_best_and_worst():
    import pandas as pd

    from app.utils import scenario_summary

    curve = pd.DataFrame({"delta_temp": [-1.0, 0.0, 1.0, 2.0], "yield_t_ha": [2.0, 2.5, 3.0, 1.5]})
    s = scenario_summary(curve, now=2.5)
    assert (s["best_delta"], s["best_yield"]) == (1.0, 3.0)
    assert (s["worst_delta"], s["worst_yield"]) == (2.0, 1.5)
    assert s["best_pct"] == pytest.approx(20.0)
    assert s["worst_pct"] == pytest.approx(-40.0)


def test_scenario_summary_zero_baseline_has_no_percent():
    import pandas as pd

    from app.utils import scenario_summary

    curve = pd.DataFrame({"delta_temp": [0.0, 1.0], "yield_t_ha": [0.0, 0.0]})
    s = scenario_summary(curve, now=0.0)
    assert s["best_pct"] is None and s["worst_pct"] is None


def test_country_fallback_note(toy_df):
    from app.utils import country_fallback_note

    df = clean(toy_df)
    assert country_fallback_note(df) is None
    note = country_fallback_note(df[df.Area != "Turkey"])
    assert "Turkey" in note and "Albania" in note


def test_fallback_country_crops_are_filtered(toy_df):
    df = clean(toy_df)
    df = df[(df.Area != "Turkey") & ~((df.Area == "Albania") & (df.Item == "Wheat"))]
    country = default_country(df)
    assert country == "Albania"
    assert items_for_country(df, country) == ["Maize"]
    # Varsayılan girişler de seçilebilir bir ürünle oluşturulabilmeli
    assert default_inputs(df, country, "Maize")["Area"] == "Albania"


def test_items_for_unknown_country_is_empty(toy_df):
    assert items_for_country(clean(toy_df), "Atlantis") == []
