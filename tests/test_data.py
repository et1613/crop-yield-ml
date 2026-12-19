import pandas as pd
import pytest

from src.data import clean, data_checks, random_split, temporal_split


def test_clean_removes_duplicates(toy_df):
    raw_temps = toy_df[(toy_df.Area == "Brazil") & (toy_df.Item == "Wheat") & (toy_df.Year == 2005)]["avg_temp"]
    out = clean(toy_df)
    assert not out.duplicated(["Area", "Item", "Year"]).any()
    merged = out[(out.Area == "Brazil") & (out.Item == "Wheat") & (out.Year == 2005)]["avg_temp"].iloc[0]
    assert merged == pytest.approx(raw_temps.mean())


def test_clean_target_conversion(toy_df):
    out = clean(toy_df)
    assert (out["yield_t_ha"] == out["hg/ha_yield"] / 10000).all()
    assert "Unnamed: 0" not in out.columns
    assert out["Year"].is_monotonic_increasing


def test_temporal_split_no_overlap(toy_df):
    df = clean(toy_df)
    train, test = temporal_split(df)
    assert train.Year.max() <= 2009
    assert test.Year.min() >= 2010
    assert len(train) + len(test) == len(df)


def test_random_split_sizes(toy_df):
    df = clean(toy_df)
    train, test = random_split(df)
    assert len(train) + len(test) == len(df)
    assert len(test) == pytest.approx(0.2 * len(df), abs=1)


def test_data_checks_keys(toy_df):
    checks = data_checks(toy_df)
    assert checks["has_turkey"] is True
    assert checks["n_exact_duplicates"] == 1
    assert checks["n_key_duplicates"] >= 1
    assert checks["rain_constant_per_country"] is True
    assert checks["n_countries"] == 3
    assert checks["year_min"] == 2000 and checks["year_max"] == 2012


def test_random_split_reproducible(toy_df):
    df = clean(toy_df)
    a, _ = random_split(df)
    b, _ = random_split(df)
    assert a.index.equals(b.index)


def test_data_checks_flags(toy_df):
    checks = data_checks(toy_df)
    assert checks["n_exact_duplicates"] >= 1
    assert checks["n_key_duplicates"] >= 1


def test_load_clean_prefers_raw(toy_df, tmp_path):
    from src.data import load_clean

    raw = tmp_path / "raw.csv"
    toy_df.to_csv(raw, index=False)
    out = load_clean(raw, tmp_path / "yok.csv")
    pd.testing.assert_frame_equal(out, clean(toy_df))


def test_load_clean_falls_back_to_exported_csv(toy_df, tmp_path):
    from src.data import export_clean, load_clean

    clean_csv = tmp_path / "processed" / "yield_clean.csv"
    export_clean(clean(toy_df), clean_csv)
    out = load_clean(tmp_path / "yok.csv", clean_csv)
    pd.testing.assert_frame_equal(out, clean(toy_df))


def test_load_clean_missing_both_raises(tmp_path):
    from src.data import load_clean

    with pytest.raises(FileNotFoundError):
        load_clean(tmp_path / "a.csv", tmp_path / "b.csv")
