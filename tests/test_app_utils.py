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


def _write_report(folder, best):
    """Uygulamanın okuduğu metrics.json şemasında küçük bir rapor yazar."""
    import json

    report = {"best_model": best, "test_years": [2010, 2013], "models": [], "split_comparison": [],
              "per_item": [], "train_ranges": {"Year": [1990, 2009], "avg_temp": [1.9, 30.3],
                                               "average_rain_fall_mm_per_year": [51, 3240],
                                               "pesticides_tonnes": [0.04, 367778]}}
    (folder / "metrics.json").write_text(json.dumps(report), encoding="utf-8")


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
    _write_report(tmp_path, "knn")
    models, report = load_artifacts(tmp_path, tmp_path / "metrics.json")
    assert "random_forest" not in models
    assert "knn" in models and report["best_model"] == "knn"


def test_load_artifacts_requires_best_model(tmp_path):
    import json

    import joblib

    joblib.dump(ConstModel(1.0), tmp_path / "linear.joblib")
    _write_report(tmp_path, "knn")
    assert load_artifacts(tmp_path, tmp_path / "metrics.json") is None


def test_load_artifacts_falls_back_to_best_model_file(tmp_path, toy_df):
    import json

    import joblib

    # En iyi model random_forest ama kendi dosyası eksik; best_model.joblib var
    joblib.dump(ConstModel(3.0), tmp_path / "best_model.joblib")
    joblib.dump(ConstModel(1.0), tmp_path / "knn.joblib")
    _write_report(tmp_path, "random_forest")
    models, _ = load_artifacts(tmp_path, tmp_path / "metrics.json")
    assert set(models) == {"random_forest", "knn"}
    inputs = default_inputs(clean(toy_df), "Turkey", "Wheat")
    assert predict_yield(models["random_forest"], inputs) == 3.0


def test_interactive_model_prefers_input_sensitive_models():
    """Etkileşimli sayfaların varsayılanı girdilere tepki veren model; KNN sadece son çare."""
    from app.utils import interactive_model_name

    all_models = {n: object() for n in ["linear", "poly_ridge", "knn", "tree", "random_forest"]}
    assert interactive_model_name(all_models) == "random_forest"
    without_rf = {n: m for n, m in all_models.items() if n != "random_forest"}
    assert interactive_model_name(without_rf) == "tree"
    assert interactive_model_name({"knn": object()}) == "knn"  # sadece en iyi model yüklüyse çökmez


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
    assert lines[0] == "Ortalama sıcaklık: 40,0 °C (geçmiş veride 1,9–30,3 °C)"
    assert lines[1] == "Pestisit: 0 ton (geçmiş veride 0,04–335.742 ton)"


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


# --- Uygulama dayanıklılığı -----------------------------------------------------------------
RANGES = {"Year": [1990, 2009], "avg_temp": [1.9, 30.3], "average_rain_fall_mm_per_year": [51.0, 3240.0],
          "pesticides_tonnes": [0.04, 367778.0]}


def _inputs(**over):
    base = {"Area": "Turkey", "Item": "Wheat", "Year": 2005, "avg_temp": 15.0,
            "average_rain_fall_mm_per_year": 593.0, "pesticides_tonnes": 30000.0}
    return {**base, **over}


@pytest.mark.parametrize("over, expected", [
    ({"avg_temp": 40.0}, ["avg_temp"]),
    ({"Year": 2030}, ["Year"]),
    ({"pesticides_tonnes": 0.0}, ["pesticides_tonnes"]),
    ({"pesticides_tonnes": 1e7}, ["pesticides_tonnes"]),
    ({"avg_temp": 30.3, "Year": 1990}, []),  # sınırlar dahil
])
def test_extrapolation_flags_edge_values(over, expected):
    assert extrapolation_flags(_inputs(**over), RANGES) == expected


def test_load_artifacts_corrupt_report_returns_none(tmp_path):
    import joblib

    joblib.dump(ConstModel(1.0), tmp_path / "knn.joblib")
    (tmp_path / "metrics.json").write_text("{bozuk", encoding="utf-8")
    assert load_artifacts(tmp_path, tmp_path / "metrics.json") is None


def test_load_artifacts_report_missing_keys_returns_none(tmp_path):
    import json

    import joblib

    joblib.dump(ConstModel(1.0), tmp_path / "knn.joblib")
    (tmp_path / "metrics.json").write_text(json.dumps({"best_model": "knn"}), encoding="utf-8")
    assert load_artifacts(tmp_path, tmp_path / "metrics.json") is None


def test_load_artifacts_unreadable_best_model_returns_none(tmp_path):
    (tmp_path / "knn.joblib").write_bytes(b"joblib degil")
    _write_report(tmp_path, "knn")
    assert load_artifacts(tmp_path, tmp_path / "metrics.json") is None


def test_load_artifacts_skips_unreadable_optional_model(tmp_path):
    import joblib

    joblib.dump(ConstModel(1.0), tmp_path / "knn.joblib")
    (tmp_path / "tree.joblib").write_bytes(b"bozuk")
    _write_report(tmp_path, "knn")
    models, _ = load_artifacts(tmp_path, tmp_path / "metrics.json")
    assert set(models) == {"knn"}


def test_artifacts_signature_changes_when_files_change(tmp_path):
    import os

    import joblib

    from app.utils import artifacts_signature

    joblib.dump(ConstModel(1.0), tmp_path / "knn.joblib")
    _write_report(tmp_path, "knn")
    before = artifacts_signature(tmp_path, tmp_path / "metrics.json")
    os.utime(tmp_path / "knn.joblib", ns=(1, 2_000_000_000_000_000_000))
    assert artifacts_signature(tmp_path, tmp_path / "metrics.json") != before


def test_default_inputs_are_plain_python_values(toy_df):
    inputs = default_inputs(clean(toy_df), "Turkey", "Wheat")
    assert type(inputs["Year"]) is int and type(inputs["avg_temp"]) is float
    assert inputs["Year"] == clean(toy_df).query("Area == 'Turkey' and Item == 'Wheat'")["Year"].max()


def test_real_pipeline_handles_unseen_country(toy_df):
    from src.train import FEATURES, make_pipeline

    df = clean(toy_df)
    model = make_pipeline("tree", n_clusters=2).fit(df[FEATURES], df["yield_t_ha"])
    pred = predict_yield(model, _inputs(Area="Atlantis", Item="Wheat"))
    assert np.isfinite(pred) and pred >= 0


# --- Arayüz metin yardımcıları ------------------------------------------------------------------
def test_item_label_translates_known_crops_and_keeps_unknown():
    from app.utils import item_label

    assert item_label("Wheat") == "Buğday"
    assert item_label("Rice, paddy") == "Çeltik"
    assert item_label("Quinoa") == "Quinoa"  # sözlükte yoksa ham ad


def test_every_crop_in_data_has_turkish_label():
    from app.utils import ITEM_LABELS
    from src.config import CLEAN_CSV, RAW_CSV

    if not (CLEAN_CSV.exists() or RAW_CSV.exists()):
        pytest.skip("veri yok")
    from src.data import load_clean

    assert set(load_clean()["Item"].unique()) <= set(ITEM_LABELS)


def test_format_params_is_readable_turkish():
    from app.utils import format_params

    text = format_params({"n_neighbors": 2, "p": 1, "weights": "distance"})
    assert text == "komşu sayısı 2 · uzaklık Manhattan · ağırlık uzaklığa göre"
    assert format_params({"max_depth": None, "alpha": 0.01}) == "en fazla derinlik sınırsız · Ridge cezası (α) 0,01"
    assert format_params({}) == "—"
    assert "regressor__" not in format_params({"regressor__model__n_neighbors": 3})



def test_items_sorted_by_turkish_alphabet():
    from app.utils import items_by_turkish_name

    assert items_by_turkish_name(["Wheat", "Rice, paddy", "Cassava", "Sweet potatoes", "Sorghum"]) == [
        "Wheat", "Rice, paddy", "Cassava", "Sorghum", "Sweet potatoes"]  # Buğday, Çeltik, Manyok, Sorgum, Tatlı patates



# --- Geçmiş ve belirsizlik notları, Türkçe ekler, önbellek ------------------------------------------------------
import pandas as pd  # noqa: E402

from app.utils import history_note, history_status, tr_suffix  # noqa: E402


def _history_df():
    rows = [("A", "X", y) for y in range(1995, 2014) if y != 2003]  # uzun seri (eğitimde 14 yıl)
    rows += [("A", "Y", y) for y in range(2010, 2014)]  # ülke biliniyor, bu ürün eğitimde yok
    rows += [("A", "Z", y) for y in range(2006, 2014)]  # eğitimde yalnızca 4 yıl
    rows += [("B", "X", y) for y in (2012, 2013)]  # ülke eğitimde hiç yok (Sudan gibi)
    return pd.DataFrame(rows, columns=["Area", "Item", "Year"]).assign(yield_t_ha=1.0)


@pytest.mark.parametrize("country, item, level, n_train", [
    ("A", "X", "normal", 14), ("A", "Y", "no_history", 0), ("A", "Z", "short", 4), ("B", "X", "new_country", 0)])
def test_history_status_levels(country, item, level, n_train):
    status = history_status(_history_df(), country, item, train_end=2009)
    assert status["level"] == level
    assert status["n_train_years"] == n_train


def test_history_note_only_for_weak_histories():
    df = _history_df()
    report = {"models": [{"model": "random_forest", "variant": "tuned", "mae": 1.186}],
              "unseen_country": [{"model": "random_forest", "mae": 2.891}]}
    assert history_note(history_status(df, "A", "X", 2009), "A", "Ürün X") is None
    new = history_note(history_status(df, "B", "X", 2009), "B", "Ürün X", report, "random_forest")
    assert "B" in new and "2012–2013" in new and "hiç görmedi" in new
    assert "2,89" in new and "1,19" in new  # yeni ve bilinen ülke sapması metrics.json'dan
    missing = history_note(history_status(df, "A", "Y", 2009), "A", "Ürün Y")
    assert "hiç yok" in missing and "2010–2013" in missing
    short = history_note(history_status(df, "A", "Z", 2009), "A", "Ürün Z")
    assert "yalnızca 4 yıl" in short and "2006–2009" in short


@pytest.mark.parametrize("n, case, expected", [
    (1990, "ablative", "1990'dan"), (2012, "ablative", "2012'den"), (2013, "ablative", "2013'ten"),
    (2006, "ablative", "2006'dan"), (2000, "ablative", "2000'den"), (2010, "ablative", "2010'dan"),
    (1994, "ablative", "1994'ten"), (2009, "dative", "2009'a"), (2012, "dative", "2012'ye"),
    (2013, "dative", "2013'e"), (2013, "locative", "2013'te"), (2010, "locative", "2010'da")])
def test_tr_suffix_follows_vowel_harmony(n, case, expected):
    assert tr_suffix(n, case) == expected


def test_cached_artifacts_reload_after_model_file_changes(tmp_path):
    """Önbellek anahtarı dosya imzasıdır: model dosyası değişince sayfalar yeni modeli kullanır."""
    import os

    import joblib
    import streamlit as st

    from app import common
    from app.utils import artifacts_signature

    joblib.dump(ConstModel(1.0), tmp_path / "best_model.joblib")
    joblib.dump(ConstModel(1.0), tmp_path / "knn.joblib")
    _write_report(tmp_path, "knn")
    report = tmp_path / "metrics.json"
    st.cache_resource.clear()
    first = common._artifacts(tmp_path, report, artifacts_signature(tmp_path, report))
    assert common._artifacts(tmp_path, report, artifacts_signature(tmp_path, report)) is first  # önbellekten
    joblib.dump(ConstModel(2.0), tmp_path / "knn.joblib")
    os.utime(tmp_path / "knn.joblib", ns=(1, 2_000_000_000_000_000_000))
    fresh = common._artifacts(tmp_path, report, artifacts_signature(tmp_path, report))
    st.cache_resource.clear()
    assert fresh is not first
    assert fresh[0]["knn"].predict([0])[0] == 2.0


# --- Görsel tutarlılık (UI denetimi) -------------------------------------------------------------
def _contrast(a: str, b: str) -> float:
    def lum(h):
        c = [int(h.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4)]
        c = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
        return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
    hi, lo = sorted([lum(a), lum(b)], reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def test_chart_font_matches_the_font_streamlit_loads():
    """Streamlit 'Source Sans' yükler; grafik başka ad isterse tarayıcı Arial'a düşer."""
    from app.style import _altair_theme

    first = _altair_theme()["config"]["font"].split(",")[0].strip().strip('"')
    assert first == "Source Sans"


def test_signal_colors_meet_contrast_minimums():
    """Küçük yazı ≥ 4,5:1; grafik öğeleri (çizgi, çubuk, referans çizgisi) ≥ 3:1.

    Parlak turuncu (BRAND) açık zeminde okunmaz; yalnızca kömür rengi zeminde (başlık bandı, kenar çubuğu) kullanılır.
    """
    from app.style import (ACCENT, BRAND, CARD, CHARCOAL, GREEN, CLAY, NEUTRAL, PRIMARY, SECONDARY,
                           SIDEBAR_TEXT)

    assert _contrast(PRIMARY, CARD) >= 4.5      # seçili düğme yazısı, kaydırıcı
    assert _contrast(GREEN, CARD) >= 4.5        # artış etiketi
    assert _contrast(CLAY, CARD) >= 4.5         # düşüş etiketi
    assert _contrast(ACCENT, CARD) >= 3.0
    assert _contrast(SECONDARY, CARD) >= 3.0
    assert _contrast(NEUTRAL, CARD) >= 3.0
    assert _contrast(BRAND, CHARCOAL) >= 4.5
    assert _contrast(SIDEBAR_TEXT, CHARCOAL) >= 4.5


def test_streamlit_theme_uses_the_same_colors_as_style():
    """config.toml ve app/style.py aynı paleti kullanır; biri değişip öteki unutulursa yakalanır."""
    import tomllib

    from app.style import BORDER, BRAND, CHARCOAL, INK, PAPER, PRIMARY, SIDEBAR_TEXT
    from src.config import ROOT

    theme = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))["theme"]
    assert theme["primaryColor"] == PRIMARY
    assert theme["backgroundColor"] == PAPER
    assert theme["textColor"] == INK
    assert theme["borderColor"] == BORDER
    assert theme["sidebar"]["backgroundColor"] == CHARCOAL
    assert theme["sidebar"]["textColor"] == SIDEBAR_TEXT
    assert theme["sidebar"]["primaryColor"] == BRAND


@pytest.mark.parametrize("delta, text", [(-1.0, "−1 °C"), (3.0, "+3 °C"), (-0.25, "−0,25 °C"),
                                         (0.5, "+0,5 °C"), (0.0, "0 °C")])
def test_temperature_delta_label_uses_true_minus_and_turkish_decimals(delta, text):
    from app.utils import temp_delta_label

    assert temp_delta_label(delta) == text
