"""Testler için küçük, sentetik veri (gerçek yield_df.csv ile aynı şema)."""
import numpy as np
import pandas as pd
import pytest

COUNTRIES = {  # ülke: (yağış mm, temel sıcaklık °C, pestisit ton)
    "Turkey": (593.0, 13.0, 40000.0),
    "Albania": (1485.0, 16.0, 900.0),
    "Brazil": (1761.0, 25.0, 300000.0),
}
ITEMS = {"Wheat": 30000, "Maize": 50000}  # temel verim (hg/ha)
YEARS = range(2000, 2013)


def _make_toy_df() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for area, (rain, temp, pest) in COUNTRIES.items():
        for item, base in ITEMS.items():
            for year in YEARS:
                t = temp + rng.normal(0, 0.5)
                y = base * (1 + 0.02 * (year - 2000)) - 500 * (t - temp)
                rows.append([area, item, year, int(y), rain, pest * (1 + 0.01 * (year - 2000)), round(t, 2)])
    df = pd.DataFrame(rows, columns=["Area", "Item", "Year", "hg/ha_yield",
                                     "average_rain_fall_mm_per_year", "pesticides_tonnes", "avg_temp"])
    # Brazil/Wheat/2005 için farklı sıcaklıkla ikinci satır (şehir bazlı sıcaklık tekrarı)
    dup_key = df[(df.Area == "Brazil") & (df.Item == "Wheat") & (df.Year == 2005)].copy()
    dup_key["avg_temp"] = dup_key["avg_temp"] + 2.0
    # Turkey/Maize/2003 tam tekrar
    exact = df[(df.Area == "Turkey") & (df.Item == "Maize") & (df.Year == 2003)].copy()
    df = pd.concat([df, dup_key, exact], ignore_index=True)
    df.insert(0, "Unnamed: 0", range(len(df)))
    return df


@pytest.fixture
def toy_df() -> pd.DataFrame:
    return _make_toy_df()


def png_border(path, px: int = 2) -> np.ndarray:
    """PNG'nin dış çerçevesindeki pikseller (RGB, 0–1). Hepsi beyazsa kenarda kesilmiş yazı/çizgi yoktur."""
    import matplotlib.image as mpimg

    rgb = mpimg.imread(path)[..., :3]
    return np.concatenate([rgb[:px].reshape(-1, 3), rgb[-px:].reshape(-1, 3),
                           rgb[:, :px].reshape(-1, 3), rgb[:, -px:].reshape(-1, 3)])
