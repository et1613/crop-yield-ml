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
