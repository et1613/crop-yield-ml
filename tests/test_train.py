import numpy as np
import pytest

from src.config import CAT_COLS, NUM_COLS, TARGET
from src.data import clean, temporal_split
from src.train import MODEL_NAMES, PARAM_GRIDS, make_pipeline, train_all, tune

FEATURES = CAT_COLS + NUM_COLS


@pytest.fixture
def train_df(toy_df):
    return temporal_split(clean(toy_df))[0]


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_all_pipelines_fit_predict(name, train_df):
    model = make_pipeline(name, n_clusters=2).fit(train_df[FEATURES], train_df[TARGET])
    pred = model.predict(train_df[FEATURES])
    assert np.isfinite(pred).all()
    assert (pred >= 0).all()


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_param_grid_keys_valid(name):
    params = make_pipeline(name).get_params()
    for key in PARAM_GRIDS[name]:
        assert key in params, key


def test_tune_uses_year_aligned_timeseries_split(train_df):
    from src.train import YearTimeSeriesSplit

    search = tune("tree", train_df[FEATURES], train_df[TARGET], quick=True, n_clusters=2)
    assert isinstance(search.cv, YearTimeSeriesSplit)
    assert search.cv.n_splits == 5


def test_train_all_result_shape(train_df):
    results = train_all(train_df, quick=True, n_clusters=2)
    assert set(results) == set(MODEL_NAMES)
    for res in results.values():
        assert {"default", "tuned", "best_params", "cv_rmse", "fit_seconds"} <= set(res)
        assert res["cv_rmse"] > 0


# --- Model geliştirme sözleşmesi ------------------------------------------------------------
import joblib  # noqa: E402
from sklearn.compose import TransformedTargetRegressor  # noqa: E402
from sklearn.ensemble import RandomForestRegressor  # noqa: E402
from sklearn.linear_model import LinearRegression, Ridge  # noqa: E402
from sklearn.neighbors import KNeighborsRegressor  # noqa: E402
from sklearn.tree import DecisionTreeRegressor  # noqa: E402

from src.config import MODELS_DIR, RANDOM_STATE, REPORTS_DIR, ROOT  # noqa: E402

ROSTER = {  # ders konularıyla eşleşen beş model; başka model yok
    "linear": LinearRegression,
    "poly_ridge": Ridge,
    "knn": KNeighborsRegressor,
    "tree": DecisionTreeRegressor,
    "random_forest": RandomForestRegressor,
}


def test_model_roster_is_exactly_the_five_course_models():
    assert MODEL_NAMES == list(ROSTER)
    for name, cls in ROSTER.items():
        assert type(make_pipeline(name).regressor.named_steps["model"]) is cls


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_every_model_trains_on_log_target_with_shared_preprocessing(name):
    model = make_pipeline(name)
    assert isinstance(model, TransformedTargetRegressor)
    assert model.func is np.log1p and model.inverse_func is np.expm1
    assert list(model.regressor.named_steps) == ["prep", "model"]
    assert list(model.regressor.named_steps["prep"].named_steps) == ["cluster", "columns"]


def test_stochastic_parts_use_fixed_random_state():
    for name in ["tree", "random_forest"]:
        assert make_pipeline(name).regressor.named_steps["model"].random_state == RANDOM_STATE
    for name in MODEL_NAMES:  # K-means iklim kümesi her modelde aynı tohumla
        assert make_pipeline(name).regressor.named_steps["prep"].named_steps["cluster"].random_state == RANDOM_STATE


def _prep_width(model, X):
    return model.regressor_.named_steps["prep"].transform(X).shape[1]


def test_poly_ridge_expands_only_numeric_features(train_df):
    X, y = train_df[FEATURES], train_df[TARGET]
    linear = make_pipeline("linear", n_clusters=2).fit(X, y)
    poly = make_pipeline("poly_ridge", n_clusters=2).fit(X, y)
    n_cat = _prep_width(linear, X) - len(NUM_COLS)
    assert _prep_width(poly, X) == n_cat + 14  # 4 sayısal kolon → derece 2'de 14 kolon


def test_knn_without_scaling_has_no_scaler_and_predicts_differently(train_df):
    X, y = train_df[FEATURES], train_df[TARGET]
    scaled = make_pipeline("knn", n_clusters=2).fit(X, y)
    raw = make_pipeline("knn", scale=False, n_clusters=2).fit(X, y)
    num = raw.regressor_.named_steps["prep"].named_steps["columns"].named_transformers_["num"]
    assert "scale" not in num.named_steps
    pred = raw.predict(X)
    assert np.isfinite(pred).all() and (pred >= 0).all()
    assert not np.allclose(pred, scaled.predict(X))


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_serialization_round_trip_gives_same_predictions(name, train_df, tmp_path):
    X, y = train_df[FEATURES], train_df[TARGET]
    model = make_pipeline(name, n_clusters=2).fit(X, y)
    path = tmp_path / f"{name}.joblib"
    joblib.dump(model, path, compress=3)
    # Random Forest ağaçları paralel topladığı için (n_jobs=-1) son basamakta (~1e-15) fark olabilir
    np.testing.assert_allclose(joblib.load(path).predict(X), model.predict(X), rtol=1e-12, atol=0)


def test_no_out_of_scope_libraries():
    reqs = (ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
    for lib in ["torch", "tensorflow", "keras", "statsmodels", "pmdarima", "prophet"]:
        assert lib not in reqs


ARTIFACTS_READY = (REPORTS_DIR / "metrics.json").exists() and (MODELS_DIR / "best_model.joblib").exists()


@pytest.mark.skipif(not ARTIFACTS_READY, reason="eğitilmiş modeller yok")
def test_saved_artifacts_match_code_definitions(toy_df):
    import json

    report = json.loads((REPORTS_DIR / "metrics.json").read_text(encoding="utf-8"))
    X = clean(toy_df)[FEATURES].head(5)
    for name, cls in ROSTER.items():
        path = MODELS_DIR / f"{name}.joblib"
        if not path.exists():  # eğitim hiç çalıştırılmadıysa
            continue
        model = joblib.load(path)
        assert isinstance(model, TransformedTargetRegressor)
        assert type(model.regressor_.named_steps["model"]) is cls
        assert np.isfinite(model.predict(X)).all()
    best = joblib.load(MODELS_DIR / "best_model.joblib")
    best_file = MODELS_DIR / f"{report['best_model']}.joblib"
    if best_file.exists():
        np.testing.assert_array_equal(best.predict(X), joblib.load(best_file).predict(X))


def test_committed_model_files_stay_small():
    """GitHub 50 MB üstünde uyarır, 100 MB'ta reddeder. Bütün modeller (Random Forest dahil) repoda olmalı."""
    ignored = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "models/" not in ignored  # temiz klon, uygulamanın kullandığı her modeli içerir
    for path in MODELS_DIR.glob("*.joblib"):
        assert path.stat().st_size < 50 * 1024 * 1024, path.name


def test_random_forest_tree_budget_keeps_model_committable():
    """Ağaç sayısı bir kapasite ayarı değil, varyans/süre ayarıdır: 350 ağaç CV RMSE'yi 100 ağaca göre yalnızca
    %0,4 iyileştiriyordu (1,931 → 1,924) ama dosyayı 27 MB'tan 96 MB'a çıkarıyordu. Üst sınır 100 ağaç."""
    from src.train import M

    assert max(PARAM_GRIDS["random_forest"][M + "n_estimators"]) <= 100


# --- Hiperparametre optimizasyonu -----------------------------------------------------------
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, TimeSeriesSplit  # noqa: E402

from src.train import QUICK_GRIDS  # noqa: E402


def test_tune_cv_is_a_timeseries_split_with_five_folds(train_df):
    search = tune("knn", train_df[FEATURES], train_df[TARGET], quick=True, n_clusters=2)
    assert isinstance(search.cv, TimeSeriesSplit)  # yıl bazlı sürüm TimeSeriesSplit'in alt sınıfı
    assert search.cv.n_splits == 5
    assert search.scoring == "neg_root_mean_squared_error"


def test_build_search_types_and_seed():
    from src.train import build_search

    rf = build_search("random_forest")
    assert isinstance(rf, RandomizedSearchCV)
    assert rf.n_iter == 30 and rf.random_state == RANDOM_STATE
    assert isinstance(build_search("random_forest", quick=True), GridSearchCV)
    for name in ["linear", "poly_ridge", "knn", "tree"]:
        assert isinstance(build_search(name), GridSearchCV)


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_quick_grid_keys_valid(name):
    params = make_pipeline(name).get_params()
    for key in QUICK_GRIDS[name]:
        assert key in params, key


def test_param_grids_match_design_document():
    from src.train import M, POLY

    assert PARAM_GRIDS["poly_ridge"] == {POLY: [1, 2, 3], M + "alpha": [0.01, 0.1, 1, 10, 100]}
    assert PARAM_GRIDS["knn"] == {M + "n_neighbors": list(range(1, 31)), M + "weights": ["uniform", "distance"],
                                  M + "p": [1, 2]}
    assert set(PARAM_GRIDS["tree"]) == {M + "max_depth", M + "min_samples_split", M + "min_samples_leaf"}
    assert set(PARAM_GRIDS["random_forest"]) == {M + "n_estimators", M + "max_depth", M + "max_features",
                                                 M + "min_samples_leaf"}
    assert POLY.startswith("regressor__prep__columns__num__")  # polinom derecesi sadece sayısal dalda


def test_tuning_does_not_see_test_years(train_df, toy_df):
    """Arama sadece kendisine verilen eğitim yıllarıyla yapılır; doğrulama katları da bu yıllardan."""
    search = tune("tree", train_df[FEATURES], train_df[TARGET], quick=True, n_clusters=2)
    years = train_df["Year"].to_numpy()
    for tr, va in search.cv.split(train_df[FEATURES]):
        assert years[va].max() <= 2009 and years[tr].max() < years[va].min()


def test_train_all_records_default_and_tuned_side_by_side(train_df):
    results = train_all(train_df, quick=True, n_clusters=2)
    for name, res in results.items():
        assert res["default_cv_rmse"] > 0
        assert set(res["default_params"]) == set(res["best_params"]), name
    assert results["knn"]["default_params"]["n_neighbors"] == 5  # sklearn varsayılanı


def test_train_all_records_cv_fold_spread(train_df):
    """Her model için 5 katın RMSE'leri ve yayılımı saklanır: en iyi model farkı katlar arası oynamadan büyük mü?"""
    import numpy as np

    results = train_all(train_df, quick=True, n_clusters=2)
    for name, res in results.items():
        for prefix in ("", "default_"):
            folds = res[f"{prefix}cv_fold_rmse"]
            assert len(folds) == 5, name
            assert np.mean(folds) == pytest.approx(res[f"{prefix}cv_rmse"]), name
            assert res[f"{prefix}cv_rmse_std"] == pytest.approx(np.std(folds)), name
