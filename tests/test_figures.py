"""Grafik dosyaları: kesilmeyen başlıklar, Türkçe sayı biçimi ve repodaki PNG'lerin bütünlüğü."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from src.config import FIGURES_DIR  # noqa: E402
from tests.conftest import png_border  # noqa: E402


def test_save_figure_wraps_long_title_and_cuts_nothing(tmp_path):
    from src.figures import save_figure

    fig, ax = plt.subplots(figsize=(4, 3))
    ax.plot([0, 1], [0, 1])
    ax.set_title("Çok uzun bir başlık: " + "kelime " * 20)
    path = save_figure(fig, tmp_path / "uzun.png")
    assert "\n" in ax.title.get_text()  # başlık satırlara bölündü
    assert (png_border(path) > 0.98).all()  # kenarda kesilmiş yazı yok


def test_save_figure_writes_decimal_comma_on_numeric_axes(tmp_path):
    from src.figures import save_figure

    fig, ax = plt.subplots()
    ax.plot([0, 0.5, 1.5], [0.25, 0.75, 1.25])
    save_figure(fig, tmp_path / "ondalik.png")
    labels = [t.get_text() for t in ax.get_xticklabels() + ax.get_yticklabels() if t.get_text()]
    assert any("," in s for s in labels)
    assert not any("." in s for s in labels)


def test_tr_number_uses_turkish_separators():
    from src.figures import tr_number

    assert tr_number(2.16249, 2) == "2,16"
    assert tr_number(10775, 0) == "10.775"


# Notebook'ların ürettiği analiz grafikleri (app_*.png uygulama ekran görüntüleridir, aşağıda ayrıca)
ANALYSIS_FIGURES = sorted(p for p in FIGURES_DIR.glob("*.png") if not p.name.startswith("app_"))


@pytest.mark.parametrize("path", ANALYSIS_FIGURES, ids=lambda p: p.stem)
def test_committed_figures_are_readable_and_not_clipped(path):
    img = mpimg.imread(path)
    assert img.shape[0] > 200 and img.shape[1] > 200
    assert img[..., :3].std() > 0.05  # boş (tek renk) bir görsel değil
    assert (png_border(path) > 0.98).all(), f"{path.name}: kenarda kesilmiş yazı veya çizgi var"


APP_SCREENSHOTS = ["app_tahmin", "app_iklim_senaryosu", "app_model_karsilastirma", "app_veri_kesfi"]


@pytest.mark.parametrize("stem", APP_SCREENSHOTS)
def test_app_screenshots_end_on_page_background(stem):
    """Rapor ve README'deki ekran görüntüleri: geniş, ve alt kenarı boş zemin (hiçbir kart ortadan kesilmemiş)."""
    path = FIGURES_DIR / f"{stem}.png"
    assert path.exists(), path.name
    rgb = mpimg.imread(path)[..., :3]
    assert rgb.shape[1] >= 1000
    bottom = rgb[-4:]
    assert np.abs(bottom - bottom[0]).max() < 0.02, f"{stem}: alt kenarda yazı veya grafik kesilmiş"
    # Kartlar ve grafikler beyaz zeminli; sayfa zemini ve kenar çubuğu değil. Son satırda beyaz piksel = kesik kart
    assert not (bottom[0] > 0.99).all(axis=-1).any(), f"{stem}: alt kenar bir kartın ortasından geçiyor"
