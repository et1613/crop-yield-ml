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
