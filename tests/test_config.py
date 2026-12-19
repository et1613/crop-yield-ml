from src import config


def test_columns_defined():
    assert set(config.CAT_COLS).isdisjoint(config.NUM_COLS)
    assert config.TEST_START_YEAR == 2010
    assert config.RAW_CSV.name == "yield_df.csv"
    assert config.TARGET == "yield_t_ha"
    assert config.RANDOM_STATE == 42
