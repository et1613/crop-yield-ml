import numpy as np
import pandas as pd

from src.config import CAT_COLS, NUM_COLS
from src.data import clean, temporal_split
from src.features import ClimateClusterer, build_preprocessor, choose_k

FEATURES = CAT_COLS + NUM_COLS


def test_scaler_fit_on_train_only(toy_df):
    df = clean(toy_df)
    train, _ = temporal_split(df)
    prep = build_preprocessor(use_cluster=False).fit(train[FEATURES])
    scaler = prep.named_steps["columns"].named_transformers_["num"].named_steps["scale"]
    year_idx = NUM_COLS.index("Year")
    assert scaler.mean_[year_idx] == train["Year"].mean()
    assert scaler.mean_[year_idx] != df["Year"].mean()


def test_cluster_column_added(toy_df):
    df = clean(toy_df)
    out = ClimateClusterer(n_clusters=2).fit_transform(df[FEATURES])
    assert "iklim_kumesi" in out.columns
    assert (out.assign(Area=df["Area"]).groupby("Area")["iklim_kumesi"].nunique() == 1).all()


def test_unknown_category_does_not_crash(toy_df):
    df = clean(toy_df)
    prep = build_preprocessor(use_cluster=True, n_clusters=2).fit(df[FEATURES])
    new = df[FEATURES].head(2).copy()
    new["Area"] = "Atlantis"
    out = prep.transform(new)
    assert out.shape[0] == 2
    assert np.isfinite(out).all()


def test_poly_increases_features(toy_df):
    X = clean(toy_df)[FEATURES]
    base = build_preprocessor(use_cluster=False).fit_transform(X)
    poly = build_preprocessor(use_cluster=False, poly_degree=2).fit_transform(X)
    assert poly.shape[1] > base.shape[1]


def test_scale_false_skips_scaler(toy_df):
    X = clean(toy_df)[FEATURES]
    prep = build_preprocessor(use_cluster=False, scale=False).fit(X)
    assert "scale" not in prep.named_steps["columns"].named_transformers_["num"].named_steps


def test_feature_names_available(toy_df):
    X = clean(toy_df)[FEATURES]
    prep = build_preprocessor(use_cluster=True, n_clusters=2).fit(X)
    names = list(prep.named_steps["columns"].get_feature_names_out())
    assert "num__avg_temp" in names
    assert "cat__Item_Wheat" in names
    assert any(n.startswith("cat__iklim_kumesi_") for n in names)


def test_choose_k_columns(toy_df):
    res = choose_k(clean(toy_df), k_range=range(2, 3))
    assert list(res.columns) == ["k", "inertia", "silhouette"]
    assert isinstance(res, pd.DataFrame)


def test_cluster_learns_train_countries_only(toy_df):
    # Sızıntı kontrolü: K-means sadece fit'e verilen (eğitim) ülkeleri öğrenir
    df = clean(toy_df)
    train = df[df["Area"] != "Brazil"]
    clusterer = ClimateClusterer(n_clusters=2).fit(train[FEATURES])
    assert set(clusterer.area_to_cluster_) == {"Turkey", "Albania"}
    out = clusterer.transform(df[df["Area"] == "Brazil"][FEATURES])
    assert out["iklim_kumesi"].str.match(r"^K[01]$").all()


def test_cluster_deterministic_with_random_state(toy_df):
    df = clean(toy_df)[FEATURES]
    a = ClimateClusterer(n_clusters=2, random_state=42).fit(df).area_to_cluster_
    b = ClimateClusterer(n_clusters=2, random_state=42).fit(df).area_to_cluster_
    assert a == b


# --- Sızıntı ve öznitelik kontrolleri --------------------------------------------------------

def test_year_cv_never_shares_a_year(toy_df):
    from src.train import YearTimeSeriesSplit

    train, _ = temporal_split(clean(toy_df))
    X = train.sort_values("Year", kind="stable")
    folds = list(YearTimeSeriesSplit(n_splits=3).split(X))
    assert len(folds) == 3
    for tr, va in folds:
        assert X["Year"].iloc[tr].max() < X["Year"].iloc[va].min()


def test_year_cv_used_for_tuning():
    from src.train import YearTimeSeriesSplit, cv_splitter

    assert isinstance(cv_splitter(), YearTimeSeriesSplit)


def test_clusterer_scaler_fit_on_train_area_means(toy_df):
    df = clean(toy_df)
    train, _ = temporal_split(df)
    cc = ClimateClusterer(n_clusters=2).fit(train[FEATURES])
    expected = train.groupby("Area")[["average_rain_fall_mm_per_year", "avg_temp"]].mean().mean().to_numpy()
    np.testing.assert_allclose(cc.scaler_.mean_, expected)


def test_unknown_country_cluster_uses_only_its_own_row(toy_df):
    df = clean(toy_df)
    cc = ClimateClusterer(n_clusters=2).fit(df[df.Area != "Brazil"][FEATURES])
    brazil = df[df.Area == "Brazil"][FEATURES]
    batch = cc.transform(brazil)["iklim_kumesi"].to_numpy()
    one_by_one = [cc.transform(brazil.iloc[[i]])["iklim_kumesi"].iloc[0] for i in range(len(brazil))]
    assert list(batch) == one_by_one  # başka test satırlarına bakmıyor


def test_unseen_area_one_hot_is_all_zero(toy_df):
    df = clean(toy_df)
    prep = build_preprocessor(use_cluster=False).fit(df[FEATURES])
    names = list(prep.named_steps["columns"].get_feature_names_out())
    area_idx = [i for i, n in enumerate(names) if n.startswith("cat__Area_")]
    new = df[FEATURES].head(1).assign(Area="Atlantis")
    assert prep.transform(new)[0, area_idx].sum() == 0


def test_poly_expands_numeric_columns_only(toy_df):
    X = clean(toy_df)[FEATURES]
    base = build_preprocessor(use_cluster=True, n_clusters=2).fit(X)
    poly = build_preprocessor(use_cluster=True, n_clusters=2, poly_degree=2).fit(X)
    base_names = list(base.named_steps["columns"].get_feature_names_out())
    poly_names = list(poly.named_steps["columns"].get_feature_names_out())
    n_cat = sum(n.startswith("cat__") for n in base_names)
    assert sum(n.startswith("cat__") for n in poly_names) == n_cat  # one-hot kolonlara polinom yok
    assert len(poly_names) - n_cat == 14  # 4 sayısal kolon, derece 2: 4 + 4 kare + 6 çarpım
    np.testing.assert_array_equal(base.transform(X)[:, :n_cat], poly.transform(X)[:, :n_cat])


def test_knn_without_scaling_runs(toy_df):
    from src.train import make_pipeline

    df = clean(toy_df)
    train, test = temporal_split(df)
    model = make_pipeline("knn", scale=False, n_clusters=2).fit(train[FEATURES], train["yield_t_ha"])
    assert np.isfinite(model.predict(test[FEATURES])).all()


def test_log_transform_is_stateless_and_targets_skewed_columns(toy_df):
    from src.features import SKEWED_COLS, log_skewed

    X = clean(toy_df)[FEATURES]
    out = log_skewed(X)
    np.testing.assert_allclose(out["pesticides_tonnes"], np.log1p(X["pesticides_tonnes"]))
    assert (out["avg_temp"] == X["avg_temp"]).all() and (out["Year"] == X["Year"]).all()
    assert set(SKEWED_COLS) == {"average_rain_fall_mm_per_year", "pesticides_tonnes"}


def test_target_log_inverse_round_trip(toy_df):
    from src.train import make_pipeline

    df = clean(toy_df)
    model = make_pipeline("linear", use_cluster=False).fit(df[FEATURES], df["yield_t_ha"])
    inner = model.regressor_.predict(df[FEATURES].head(3))
    np.testing.assert_allclose(model.predict(df[FEATURES].head(3)), np.expm1(inner))
