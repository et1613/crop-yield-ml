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

REQUIRED_KEYS = ["best_model", "selection_metric", "test_years", "models", "baselines", "bootstrap", "per_year",
                 "split_comparison", "unseen_country", "per_item", "permutation_importance", "train_ranges"]


def test_regression_metrics_perfect_and_constant_predictions():
    y = [1.0, 2.0, 3.0, 4.0]
    assert regression_metrics(y, y) == {"r2": 1.0, "mae": 0.0, "rmse": 0.0}
    m = regression_metrics(y, [2.5] * 4)  # ortalamayı tahmin etmek: R² = 0
    assert m["r2"] == pytest.approx(0.0)
    assert m["mae"] == pytest.approx(1.0)
    assert m["rmse"] == pytest.approx(math.sqrt(1.25))


def test_select_best_model_uses_validation_not_test_scores():
    from src.evaluate import select_best_model

    table = pd.DataFrame({"model": ["knn", "tree", "tree", "linear"],
                          "variant": ["tuned", "tuned", "default", "tuned"],
                          "rmse": [2.0, 1.5, 1.0, 0.5],        # test RMSE: linear en iyi görünüyor
                          "cv_rmse": [1.7, 2.2, 0.1, 3.5]})   # doğrulama: knn en iyi
    # Test seti seçimde kullanılmaz; seçim optimize satırlar arasında CV RMSE'ye göre yapılır
    assert select_best_model(table) == "knn"


def test_write_report_exact_schema_and_best_model(trained, tmp_path):
    df, train, test, results = trained
    report = write_report(results, train, test, df=df, path=tmp_path / "m.json", n_clusters=2)
    assert list(report) == REQUIRED_KEYS
    tuned = [r for r in report["models"] if r["variant"] == "tuned"]
    assert report["best_model"] == min(tuned, key=lambda r: r["cv_rmse"])["model"]
    assert report["selection_metric"] == "cv_rmse"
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

    assert feature_display_name("cat__Item_Potatoes") == "Ürün: Patates"  # ürünler uygulamadaki Türkçe adıyla
    assert feature_display_name("cat__Item_Teff") == "Ürün: Teff"  # çevirisi olmayan ad olduğu gibi kalır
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



def _capture_figures(monkeypatch):
    """Grafik fonksiyonlarının kaydettiği Figure nesnelerini yakalar (kaydetme yine gerçekten yapılır)."""
    import src.evaluate as ev

    figures, real = [], ev.save_figure

    def spy(fig, path, **kwargs):
        figures.append(fig)
        return real(fig, path, **kwargs)

    monkeypatch.setattr(ev, "save_figure", spy)
    return figures


def _figure_texts(fig) -> list[str]:
    return [t.get_text() for ax in fig.axes for t in ax.texts] + [t.get_text() for t in fig.texts]


def test_shallow_tree_figure_uses_readable_turkish_labels(trained, tmp_path, monkeypatch):
    """Ağaç görselinde ham sklearn adları (cat__, num__, squared_error, samples, value) yok; tahmin t/ha cinsinden."""
    from src.evaluate import plot_shallow_tree

    figures = _capture_figures(monkeypatch)
    _, train, _, _ = trained
    plot_shallow_tree(train, tmp_path / "tree.png", n_clusters=2)
    text = "\n".join(_figure_texts(figures[0]))
    for raw in ("cat__", "num__", "squared_error", "samples", "value", "True", "False"):
        assert raw not in text, raw
    assert "t/ha" in text and "kayıt" in text
    assert "≤" in text or "≠" in text  # bölme koşulları okunur biçimde


def test_model_comparison_bar_labels_use_decimal_comma(trained, tmp_path, monkeypatch):
    from src.evaluate import plot_model_comparison

    figures = _capture_figures(monkeypatch)
    _, _, test, results = trained
    plot_model_comparison(compare_models(results, test[FEATURES], test[TARGET]), tmp_path / "cmp.png")
    labels = [t for t in _figure_texts(figures[0]) if t]
    assert labels and all("," in t and "." not in t for t in labels), labels


def test_pred_vs_actual_long_title_is_not_clipped(tmp_path):
    """Notebook'taki uzun başlık (model adı + test yılları) 5 inçlik grafikte kesilmeden görünür."""
    from src.evaluate import plot_pred_vs_actual
    from tests.conftest import png_border

    import numpy as np

    y = np.linspace(0.1, 60, 300)
    path = plot_pred_vs_actual(y, y * 1.1, tmp_path / "pva.png",
                               title="Tahmin ve gerçek (Polinom Regresyon + Ridge, test 2010–2013)")
    assert (png_border(path) > 0.98).all()

# --- Dürüst değerlendirme: naif karşılaştırma, belirsizlik, ufuk, yeni ülkeler, permütasyon önemi ---------------
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.evaluate import (bootstrap_rmse_diff, country_folds, naive_predictions, permutation_table,  # noqa: E402
                          per_year_error, unseen_country_error)


def _panel(rows):
    return pd.DataFrame(rows, columns=["Area", "Item", "Year", TARGET])


def test_naive_predictions_use_only_training_history():
    train = _panel([("A", "W", 2007, 1.0), ("A", "W", 2008, 2.0), ("A", "W", 2009, 3.0), ("B", "W", 2009, 10.0)])
    test = _panel([("A", "W", 2010, 3.5), ("A", "W", 2011, 4.0), ("B", "W", 2010, 9.0), ("C", "W", 2010, 5.0)])
    preds = naive_predictions(train, test)
    assert list(preds["persistence"]) == [3.0, 3.0, 10.0, 4.0]   # C'nin geçmişi yok → ürün ortalaması (4,0)
    assert list(preds["series_mean"]) == [2.0, 2.0, 10.0, 4.0]
    assert list(preds["item_mean"]) == [4.0] * 4
    # Testteki gerçek değerler tahmine sızmaz: test hedefleri değişse de tahmin aynı kalır
    changed = test.assign(**{TARGET: [99.0] * 4})
    pd.testing.assert_frame_equal(naive_predictions(train, changed), preds)


def test_naive_predictions_unknown_item_falls_back_to_global_mean():
    train = _panel([("A", "W", 2009, 2.0), ("A", "M", 2009, 4.0)])
    test = _panel([("A", "Rice", 2010, 1.0)])
    assert naive_predictions(train, test).iloc[0].tolist() == [3.0, 3.0, 3.0]


def test_per_year_error_splits_by_year():
    test = pd.DataFrame({"Year": [2010, 2010, 2011], TARGET: [1.0, 3.0, 5.0]})
    out = per_year_error({"m": np.array([1.0, 1.0, 5.0])}, test).set_index("year")
    assert out.loc[2010, "mae"] == 1.0 and out.loc[2010, "n"] == 2
    assert out.loc[2011, "rmse"] == 0.0


def test_bootstrap_rmse_diff_zero_for_identical_and_positive_for_worse_model():
    rng = np.random.default_rng(0)
    y = rng.normal(5, 1, 400)
    groups = np.repeat(np.arange(100), 4)
    good = y + rng.normal(0, 0.1, 400)
    same = bootstrap_rmse_diff(y, good, good, groups, n_boot=300)
    assert same["rmse_diff"] == 0 and same["ci_low"] == 0 and same["ci_high"] == 0
    worse = bootstrap_rmse_diff(y, y + rng.normal(0, 1.0, 400), good, groups, n_boot=300)
    assert worse["rmse_diff"] > 0 and worse["ci_low"] > 0      # aralık 0'ı içermiyor: fark anlamlı
    assert bootstrap_rmse_diff(y, good, y, groups, n_boot=300) == bootstrap_rmse_diff(y, good, y, groups, n_boot=300)


def test_country_folds_never_share_countries(trained):
    df = trained[0]
    folds = list(country_folds(df, n_splits=5))
    assert len(folds) == df["Area"].nunique()  # toy veride 3 ülke: kat sayısı ülke sayısıyla sınırlanır
    for tr, te in folds:
        assert not set(df.iloc[tr]["Area"]) & set(df.iloc[te]["Area"])


def test_unseen_country_error_rows_and_baseline(trained):
    df, _, _, results = trained
    out = unseen_country_error(df, results, n_clusters=2)
    assert set(out["model"]) == set(MODEL_NAMES) | {"item_mean"}
    assert np.isfinite(out[["r2", "mae", "rmse"]].to_numpy()).all()


from sklearn.base import BaseEstimator, RegressorMixin  # noqa: E402


class _ItemOnly(RegressorMixin, BaseEstimator):
    """Sadece ürüne bakan sahte model: sıcaklığın permütasyon önemi tam 0 olmalı."""

    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.where(X["Item"] == "Wheat", 3.0, 5.0)


def test_permutation_table_zero_for_ignored_feature(trained):
    test = trained[2]
    out = permutation_table({"fake": _ItemOnly()}, test, n_repeats=3).set_index("feature")
    assert set(out.index) == set(FEATURES)
    assert out.loc["avg_temp", "mean"] == 0
    assert out.loc["Item", "mean"] > 0


def test_compare_models_adds_train_metrics_when_train_is_given(trained):
    """Aşırı öğrenme kontrolü: aynı modelin eğitim verisindeki başarısı test başarısının yanında."""
    _, train, test, results = trained
    table = compare_models(results, test[FEATURES], test[TARGET], train[FEATURES], train[TARGET])
    assert {"train_r2", "train_mae", "train_rmse"} <= set(table.columns)
    row = table[(table["model"] == "knn") & (table["variant"] == "tuned")].iloc[0]
    expected = regression_metrics(train[TARGET], results["knn"]["tuned"].predict(train[FEATURES]))
    assert row["train_rmse"] == pytest.approx(expected["rmse"])
    assert row["train_r2"] == pytest.approx(expected["r2"])


def test_write_report_records_train_metrics_and_cv_spread(trained, tmp_path):
    df, train, test, results = trained
    report = write_report(results, train, test, df=df, path=tmp_path / "m.json", n_clusters=2)
    for row in report["models"]:
        assert {"train_r2", "train_mae", "train_rmse", "cv_rmse_std", "cv_fold_rmse"} <= set(row), row["model"]
        assert len(row["cv_fold_rmse"]) == 5
        model = results[row["model"]][row["variant"]]
        assert row["train_rmse"] == pytest.approx(
            regression_metrics(train[TARGET], model.predict(train[FEATURES]))["rmse"])
