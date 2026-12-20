"""Grafik kaydetme yardımcıları: Türkçe sayı biçimi, uzun başlıkları satırlara bölme, kenarda hiçbir şeyi kesmeme.

src/evaluate.py ve iki notebook bütün PNG'leri save_figure ile kaydeder; böylece rapordaki ve uygulamadaki bütün
grafikler aynı kurallara uyar (ondalık virgül, kesilmeyen başlık ve açıklamalar).
"""
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

CHAR_WIDTH = 0.6  # kalın yazıda ortalama karakter genişliği, yazı boyutunun katı olarak (yaklaşık)


def tr_number(value: float, decimals: int = 2) -> str:
    """Grafik etiketleri için Türkçe sayı: ondalık virgül, binlik nokta (2,16 ve 10.775)."""
    text = f"{value:,.{decimals}f}"
    return text.replace(",", "_").replace(".", ",").replace("_", ".")


class TurkishFormatter(ScalarFormatter):
    """Sayısal eksen etiketlerinde ondalık ayıracı virgüldür: 0.5 → 0,5 (yıllar 1990 olarak kalır)."""

    def __call__(self, x, pos=None):
        return super().__call__(x, pos).replace(".", ",")


def wrap_text(text: str, width_inches: float, fontsize: float) -> str:
    """Metni verilen genişliğe sığacak satırlara böler (var olan satır sonları korunur)."""
    chars = max(12, int(width_inches * 72 / (fontsize * CHAR_WIDTH)))
    return "\n".join(textwrap.fill(line, chars) for line in text.split("\n"))


def _wrap_axes_titles(fig) -> None:
    for ax in fig.axes:
        if ax.get_title():
            width = ax.get_position().width * fig.get_figwidth()
            ax.set_title(wrap_text(ax.get_title(), width, ax.title.get_fontsize()))


def _turkish_ticks(fig) -> None:
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            if type(axis.get_major_formatter()) is ScalarFormatter:  # kategorik ve log eksenlere dokunma
                axis.set_major_formatter(TurkishFormatter())


def save_figure(fig, path: Path, dpi: int = 120, rect: tuple | None = None) -> Path:
    """PNG olarak kaydeder ve figürü kapatır.

    Uzun eksen başlıkları satırlara bölünür, sayısal eksenler Türkçe yazılır; bbox_inches="tight" görsel alanı
    bütün yazıları (başlık, eksen adı, dışarıdaki açıklama kutusu) içerecek kadar büyütür, hiçbir şey kesilmez.
    rect: figür altında ortak açıklama gibi elemanlara yer bırakmak için tight_layout alanı.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _wrap_axes_titles(fig)
    _turkish_ticks(fig)
    fig.tight_layout(**({"rect": rect} if rect else {}))
    fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return path
