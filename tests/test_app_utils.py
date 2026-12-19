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


def test_scenario_curve_shape(toy_df):
    inputs = default_inputs(clean(toy_df), "Turkey", "Wheat")
    deltas = np.arange(-1, 3.25, 0.25)
    curve = scenario_curve(TempModel(), inputs, deltas)
    assert list(curve.columns) == ["delta_temp", "yield_t_ha"]
    assert len(curve) == len(deltas)
    assert curve["yield_t_ha"].is_monotonic_decreasing
