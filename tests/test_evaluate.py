import json
import math

import pytest

from src.data import clean, temporal_split
from src.evaluate import (
    cluster_ablation,
    compare_models,
    per_item_error,
    regression_metrics,
    split_comparison,
    write_report,
)
from src.train import FEATURES, MODEL_NAMES, train_all
from tests.conftest import _make_toy_df

from src.config import TARGET


@pytest.fixture(scope="module")
def trained():
    df = clean(_make_toy_df())
    train, test = temporal_split(df)
    results = train_all(train, quick=True, n_clusters=2)
    return df, train, test, results


def test_regression_metrics_known_values():
    m = regression_metrics([1, 2, 3], [1, 2, 4])
    assert m["mae"] == pytest.approx(1 / 3)
    assert m["rmse"] == pytest.approx(math.sqrt(1 / 3))
    assert set(m) == {"r2", "mae", "rmse"}


def test_compare_models_sorted(trained):
    _, _, test, results = trained
    table = compare_models(results, test[FEATURES], test[TARGET])
    assert list(table.columns) == ["model", "variant", "r2", "mae", "rmse", "fit_seconds"]
    assert len(table) == 2 * len(MODEL_NAMES)
    assert table["rmse"].is_monotonic_increasing


def test_split_comparison_has_both_splits(trained):
    df, _, _, results = trained
    table = split_comparison(df, results, n_clusters=2)
    assert set(table["split"]) == {"random", "temporal"}
    assert len(table) == 2 * len(MODEL_NAMES)


def test_per_item_error_columns(trained):
    _, _, test, results = trained
    table = per_item_error(results["tree"]["tuned"], test)
    assert list(table.columns) == ["Item", "mae", "rmse", "n"]
    assert set(table["Item"]) == set(test["Item"])


def test_cluster_ablation_two_rows(trained):
    _, train, test, results = trained
    table = cluster_ablation("tree", results, train, test, n_clusters=2)
    assert list(table["use_cluster"]) == [True, False]


def test_plots_write_png(trained, tmp_path):
    from src.evaluate import plot_feature_importance, plot_shallow_tree

    _, train, _, results = trained
    assert plot_feature_importance(results["random_forest"]["tuned"], tmp_path / "fi.png").exists()
    assert plot_shallow_tree(train, tmp_path / "tree.png", n_clusters=2).exists()


def test_write_report_schema(trained, tmp_path):
    df, train, test, results = trained
    path = tmp_path / "metrics.json"
    write_report(results, train, test, df=df, path=path, n_clusters=2)
    report = json.loads(path.read_text(encoding="utf-8"))
    for key in ["best_model", "test_years", "models", "split_comparison", "per_item", "train_ranges"]:
        assert key in report, key
    assert report["best_model"] in MODEL_NAMES
    assert report["test_years"] == [2010, 2012]
    assert set(report["train_ranges"]) >= {"Year", "avg_temp"}
    assert {"model", "variant", "r2", "mae", "rmse", "fit_seconds", "best_params"} <= set(report["models"][0])


def test_write_report_has_default_and_tuned_cv(trained, tmp_path):
    df, train, test, results = trained
    path = tmp_path / "metrics.json"
    write_report(results, train, test, df=df, path=path, n_clusters=2)
    rows = json.loads(path.read_text(encoding="utf-8"))["models"]
    for row in rows:
        assert row["cv_rmse"] is not None and row["cv_rmse"] > 0
        assert {"r2", "mae", "rmse", "fit_seconds", "best_params"} <= set(row)
    knn_default = next(r for r in rows if r["model"] == "knn" and r["variant"] == "default")
    assert knn_default["best_params"]["n_neighbors"] == 5


# --- Değerlendirme denetimi ----------------------------------------------------------------
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REQUIRED_KEYS = ["best_model", "test_years", "models", "split_comparison", "per_item", "train_ranges"]


def test_regression_metrics_perfect_and_constant_predictions():
    y = [1.0, 2.0, 3.0, 4.0]
    assert regression_metrics(y, y) == {"r2": 1.0, "mae": 0.0, "rmse": 0.0}
    m = regression_metrics(y, [2.5] * 4)  # ortalamayı tahmin etmek: R² = 0
    assert m["r2"] == pytest.approx(0.0)
    assert m["mae"] == pytest.approx(1.0)
    assert m["rmse"] == pytest.approx(math.sqrt(1.25))


def test_select_best_model_uses_lowest_tuned_rmse():
    from src.evaluate import select_best_model

    table = pd.DataFrame({"model": ["knn", "tree", "tree", "linear"],
                          "variant": ["tuned", "tuned", "default", "default"],
                          "rmse": [2.0, 2.5, 1.0, 0.5]})
    # Kaydedilen dosyalar optimize sürümler olduğu için seçim sadece optimize satırlar arasında
    assert select_best_model(table) == "knn"


def test_write_report_exact_schema_and_best_model(trained, tmp_path):
    df, train, test, results = trained
    report = write_report(results, train, test, df=df, path=tmp_path / "m.json", n_clusters=2)
    assert list(report) == REQUIRED_KEYS
    tuned = [r for r in report["models"] if r["variant"] == "tuned"]
    assert report["best_model"] == min(tuned, key=lambda r: r["rmse"])["model"]
    assert {r["model"] for r in report["models"]} == set(MODEL_NAMES)
    assert {r["variant"] for r in report["models"]} == {"default", "tuned"}
    assert {"model", "split", "r2", "mae", "rmse"} <= set(report["split_comparison"][0])
    assert set(report["train_ranges"]) == {"Year", "average_rain_fall_mm_per_year", "pesticides_tonnes", "avg_temp"}
    assert report["train_ranges"]["Year"][1] <= 2009


def test_report_metrics_reproduce_from_models(trained, tmp_path):
    df, train, test, results = trained
    report = write_report(results, train, test, df=df, path=tmp_path / "m.json", n_clusters=2)
    for row in report["models"]:
        model = results[row["model"]][row["variant"]]
        m = regression_metrics(test[TARGET], model.predict(test[FEATURES]))
        assert m["rmse"] == pytest.approx(row["rmse"])


def test_per_item_error_matches_manual_and_survives_duplicate_index(trained):
    _, _, test, results = trained
    model = results["knn"]["tuned"]
    dup = pd.concat([test, test])  # tekrar eden index: konumsal eşleştirme gerekir
    table = per_item_error(model, dup).set_index("Item")
    pred = model.predict(test[FEATURES])
    for item in test["Item"].unique():
        mask = (test["Item"] == item).to_numpy()
        err = test[TARGET].to_numpy()[mask] - pred[mask]
        assert table.loc[item, "mae"] == pytest.approx(np.abs(err).mean())
        assert table.loc[item, "rmse"] == pytest.approx(np.sqrt((err ** 2).mean()))
        assert table.loc[item, "n"] == 2 * mask.sum()


def test_per_item_error_empty_test_returns_empty_table(trained):
    _, _, test, results = trained
    table = per_item_error(results["knn"]["tuned"], test.iloc[0:0])
    assert table.empty and list(table.columns) == ["Item", "mae", "rmse", "n"]


def test_cluster_ablation_same_split_and_deterministic(trained):
    _, train, test, results = trained
    a = cluster_ablation("random_forest", results, train, test, n_clusters=2)
    b = cluster_ablation("random_forest", results, train, test, n_clusters=2)
    pd.testing.assert_frame_equal(a, b)  # sabit tohum: tekrar çalıştırınca aynı sonuç


def test_turkish_display_names():
    from src.evaluate import feature_display_name

    assert feature_display_name("cat__Item_Potatoes") == "Ürün: Potatoes"
    assert feature_display_name("cat__Area_Turkey") == "Ülke: Turkey"
    assert feature_display_name("cat__iklim_kumesi_K2") == "İklim kümesi: K2"
    assert feature_display_name("num__avg_temp") == "Ortalama sıcaklık (°C)"


def test_extrapolation_plot_and_flat_tree_outside_range(trained, tmp_path):
    from src.evaluate import extrapolation_curves, plot_extrapolation

    df, train, _, results = trained
    models = {n: r["tuned"] for n, r in results.items()}
    base = df.iloc[-1]
    ranges = {c: [float(train[c].min()), float(train[c].max())] for c in ["avg_temp", "Year", "pesticides_tonnes"]}
    curves = extrapolation_curves(models, base, ranges)
    assert set(curves) == {"avg_temp", "Year", "pesticides_tonnes"}
    tree = curves["avg_temp"]
    far = tree[tree["value"] > ranges["avg_temp"][1] + 1]["tree"]
    assert far.nunique() == 1  # ağaç eğitim aralığının dışında sabit tahmin verir
    assert (curves["Year"][list(models)] >= 0).all().all()
    assert plot_extrapolation(curves, ranges, tmp_path / "ex.png").exists()


def test_plots_write_png_with_turkish_labels(trained, tmp_path):
    from src.evaluate import plot_model_comparison, plot_validation_curve

    df, train, test, results = trained
    table = compare_models(results, test[FEATURES], test[TARGET])
    assert plot_model_comparison(table, tmp_path / "cmp.png").exists()
    assert plot_validation_curve("knn", "n_neighbors", [1, 2], train[FEATURES], train[TARGET],
                                 tmp_path / "val.png", n_clusters=2).exists()
