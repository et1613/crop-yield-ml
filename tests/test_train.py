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
