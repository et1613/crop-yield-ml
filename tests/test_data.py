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


# --- Problem tanımı / veri seti doğrulama -------------------------------------------------

def test_data_checks_schema_and_shape(toy_df):
    checks = data_checks(toy_df)
    assert checks["n_cols"] == 8
    assert checks["missing_columns"] == []
    assert checks["max_rows_per_key"] == 2  # Brazil/Wheat/2005: şehir bazlı iki sıcaklık
    assert checks["pesticides_constant_per_country_year"] is True
    assert checks["missing_years"] == []


def test_data_checks_reports_missing_year(toy_df):
    checks = data_checks(toy_df[toy_df.Year != 2003])
    assert checks["missing_years"] == [2003]


def test_data_checks_turkey_items(toy_df):
    checks = data_checks(toy_df)
    assert checks["turkey_items"] == ["Maize", "Wheat"]


def test_data_checks_without_turkey(toy_df):
    checks = data_checks(toy_df[toy_df.Area != "Turkey"])
    assert checks["has_turkey"] is False
    assert checks["turkey_items"] == []
    assert checks["n_countries"] == 2


def test_data_checks_test_only_countries(toy_df):
    late = toy_df[toy_df.Area == "Albania"].assign(Area="Sudan")
    late = late[late.Year >= 2010]
    checks = data_checks(pd.concat([toy_df, late], ignore_index=True))
    assert checks["test_only_countries"] == ["Sudan"]


def test_load_raw_rejects_missing_column(toy_df, tmp_path):
    from src.data import load_raw

    path = tmp_path / "eksik.csv"
    toy_df.drop(columns=["avg_temp"]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="avg_temp"):
        load_raw(path)


def test_data_checks_flags_missing_column(toy_df):
    assert data_checks(toy_df.drop(columns=["pesticides_tonnes"]))["missing_columns"] == ["pesticides_tonnes"]


from src.config import RAW_CSV  # noqa: E402


@pytest.mark.skipif(not RAW_CSV.exists(), reason="ham veri (data/raw/yield_df.csv) yok")
def test_real_dataset_matches_documented_facts():
    """Rapor, README ve tasarım dokümanındaki sayılar gerçek veriyle aynı kalmalı."""
    from src.data import load_raw

    raw = load_raw()
    checks = data_checks(raw)
    assert (checks["n_rows"], checks["n_cols"]) == (28242, 8)
    assert checks["n_missing"] == 0
    assert checks["n_exact_duplicates"] == 2310
    assert checks["n_key_duplicates"] == 12802
    assert checks["max_rows_per_key"] == 19
    assert (checks["year_min"], checks["year_max"], checks["missing_years"]) == (1990, 2013, [2003])
    assert (checks["n_countries"], checks["n_items"]) == (101, 10)
    assert checks["rain_constant_per_country"] and checks["pesticides_constant_per_country_year"]
    assert checks["turkey_items"] == ["Maize", "Potatoes", "Rice, paddy", "Sorghum", "Soybeans", "Wheat"]
    assert checks["test_only_countries"] == ["Sudan"]
    assert len(clean(raw)) == 13130


# --- Ön işleme: temizlik, eksik değer ve ayrım bütünlüğü ------------------------------------

def test_clean_without_index_column(toy_df):
    out = clean(toy_df.drop(columns=["Unnamed: 0"]))
    pd.testing.assert_frame_equal(out, clean(toy_df))


def test_clean_drops_rows_with_missing_values(toy_df):
    broken = toy_df.copy()
    broken.loc[broken.index[0], "hg/ha_yield"] = None
    out = clean(broken)
    assert not out.isna().any().any()
    assert len(out) == len(clean(toy_df)) - 1


def test_clean_rejects_inconsistent_duplicate_keys(toy_df):
    bad = toy_df[(toy_df.Area == "Brazil") & (toy_df.Item == "Wheat") & (toy_df.Year == 2005)].head(1).copy()
    bad["hg/ha_yield"] += 1000
    bad["avg_temp"] += 5  # birebir kopya olmasın
    with pytest.raises(ValueError, match="hg/ha_yield"):
        clean(pd.concat([toy_df, bad], ignore_index=True))


def test_cleaning_summary_counts(toy_df):
    from src.data import cleaning_summary

    s = cleaning_summary(toy_df)
    assert s["raw_rows"] == len(toy_df)
    assert s["dropped_missing"] == 0
    assert s["after_exact_dedup"] == len(toy_df) - 1
    assert s["after_key_merge"] == len(clean(toy_df)) == s["after_exact_dedup"] - 1
    assert s["keys_merged"] == 1


def test_temporal_split_keys_disjoint(toy_df):
    train, test = temporal_split(clean(toy_df))
    keys = ["Area", "Item", "Year"]
    assert train.merge(test, on=keys).empty
    assert set(train.Year) == set(range(2000, 2010)) and set(test.Year) == {2010, 2011, 2012}


def test_random_split_disjoint_and_complete(toy_df):
    df = clean(toy_df)
    train, test = random_split(df)
    keys = ["Area", "Item", "Year"]
    assert train.merge(test, on=keys).empty
    assert len(pd.concat([train, test]).drop_duplicates(keys)) == len(df)
