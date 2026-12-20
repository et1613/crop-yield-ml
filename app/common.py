"""Sayfaların ortak Streamlit parçaları: önbellekli veri/model yükleme ve seçim kutuları."""
import numpy as np
import pandas as pd
import streamlit as st

from app.utils import (MODEL_LABELS, artifacts_signature, country_fallback_note, default_country, item_label,
                       items_by_turkish_name, items_for_country, load_artifacts)
from src.config import MODELS_DIR, REPORTS_DIR
from src.data import load_clean


@st.cache_data(show_spinner="Veri yükleniyor...")
def get_data():
    """Temiz veri. cache_data her çağrıda kopya döndürür; sayfalar tabloyu değiştirse de önbellek bozulmaz."""
    return load_clean()


@st.cache_resource(show_spinner="Modeller yükleniyor...")
def _artifacts(models_dir, report_path, signature):
    """Modeller tek kopya olarak paylaşılır (cache_resource); sayfalar onları sadece okur.

    signature (dosya adları, boyutları, değişme zamanları) anahtarın parçası: dosyalar değişince yeniden yüklenir.
    """
    return load_artifacts(models_dir, report_path)


@st.cache_data(show_spinner=False)
def test_predictions(name: str, _model) -> pd.DataFrame:
    """Test yıllarındaki gerçek verim ve modelin tahmini (Model Karşılaştırma'daki tahmin–gerçek grafiği için).

    _model önbellek anahtarına girmez (modeller zaten tek kopya); anahtar model adıdır.
    """
    from src.config import TARGET
    from src.data import temporal_split
    from src.train import FEATURES

    _, test = temporal_split(get_data())
    out = test[["Area", "Item", "Year"]].copy()
    out["actual"] = test[TARGET].to_numpy()
    out["pred"] = np.clip(_model.predict(test[FEATURES]), 0, None)
    return out.reset_index(drop=True)


def require_data():
    """Veri yoksa anlaşılır bir hata gösterip sayfayı durdurur."""
    try:
        return get_data()
    except FileNotFoundError:
        st.error("Veri bulunamadı. Kaggle'dan indirip `data/raw/yield_df.csv` olarak kaydedin ya da `data/processed/yield_clean.csv` dosyasının repoda olduğundan emin olun (README).")
        st.stop()


def require_artifacts():
    """Model dosyaları yoksa eğitim komutunu söyleyip sayfayı durdurur."""
    report_path = REPORTS_DIR / "metrics.json"
    artifacts = _artifacts(MODELS_DIR, report_path, artifacts_signature(MODELS_DIR, report_path))
    if artifacts is None:
        st.error("Model dosyaları bulunamadı veya okunamadı. Önce `python -m src.train` çalıştırın "
                 "(eğitim modelleri `models/`, metrikleri `reports/metrics.json` olarak kaydeder).")
        st.stop()
    return artifacts


def country_item_selectors(df, key: str, item_label_text: str = "Ürün"):
    """Ülke ve ürün seçimi. Ürün listesi seçilen ülkenin verisiyle sınırlıdır; ürünler Türkçe adıyla görünür."""
    countries = sorted(df["Area"].unique())
    col1, col2 = st.columns(2)
    # placeholder: yazarak arama sırasında görünen İngilizce varsayılan ("Choose an option") yerine
    country = col1.selectbox("Ülke", countries, index=countries.index(default_country(df)), key=f"{key}_country",
                             placeholder="Ülke seçin")
    items = items_by_turkish_name(items_for_country(df, country))
    item = col2.selectbox(item_label_text, items, key=f"{key}_item", format_func=item_label, placeholder="Ürün seçin")
    if note := country_fallback_note(df):
        st.caption(note)
    return country, item


def model_selector(models: dict, report: dict, key: str, default: str | None = None):
    """Tahmin modeli seçimi. Varsayılan verilen default (yoksa CV ile seçilen en iyi model) "önerilen" diye,
    çapraz doğrulamayla seçilen genel en iyi model (metrics.json best_model) ayrıca işaretlenir."""
    names = list(models)
    chosen = default or report["best_model"]

    def label(name: str) -> str:
        tags = (["önerilen"] if name == chosen else []) + \
               (["çapraz doğrulamada en iyi"] if name == report.get("best_model") else [])
        return MODEL_LABELS[name] + "".join(f" · {tag}" for tag in tags)

    name = st.selectbox("Tahmin modeli", names, index=names.index(chosen), key=f"{key}_model", format_func=label,
                        placeholder="Model seçin")
    return name, models[name]


def year_line_chart(frame, y_title: str, height: int = 300, colors: dict | None = None,
                    dashed: tuple = (), legend_columns: int | None = None, highlight: str | None = None):
    """Yıl indeksli (geniş) tabloyu çizgi grafiği olarak çizer; yıllar binlik ayraçsız (1990) görünür.

    colors: seri adı → renk (verilmezse ortak palet); dashed: kesikli çizilecek referans seriler;
    highlight: kalın ve tam opak çizilecek seri (diğerleri ince ve soluk kalır).
    """
    import altair as alt
    import pandas as pd

    from app.style import ACCENT, SERIES, tr_axis

    data = pd.DataFrame(frame)
    data.index.name = "Year"
    long = data.reset_index().melt("Year", var_name="Seri", value_name="Değer").dropna()
    names = list(data.columns)
    if highlight in names and not colors:
        # Vurgulanan seri ana renkte; diğerleri paletin geri kalanından
        others = iter([c for c in SERIES if c != ACCENT] * 2)
        colors = {n: ACCENT if n == highlight else next(others) for n in names}
    scale = alt.Scale(domain=names, range=[colors[n] for n in names]) if colors else alt.Scale(domain=names)
    multi = len(names) > 1
    legend = (alt.Legend(orient="bottom", **({"columns": legend_columns} if legend_columns else {}))
              if multi else None)
    chart = alt.Chart(long).mark_line(point=alt.OverlayMarkDef(size=22)).encode(
        x=alt.X("Year:Q", title=None, scale=alt.Scale(zero=False, nice=False), axis=alt.Axis(format="d", tickCount=6)),
        y=alt.Y("Değer:Q", title=y_title, axis=tr_axis(tickCount=5), scale=alt.Scale(zero=False)),
        color=alt.Color("Seri:N", title=None, scale=scale, legend=legend),
        strokeDash=alt.condition(alt.FieldOneOfPredicate("Seri", list(dashed) or ["__yok__"]),
                                 alt.value([5, 4]), alt.value([1, 0])),
        tooltip=[alt.Tooltip("Year:Q", title="Yıl"), alt.Tooltip("Seri:N", title="Seri"),
                 alt.Tooltip("Değer:Q", title=y_title, format=".2f")],
    ).properties(height=height)
    if highlight in names:
        chosen = alt.FieldEqualPredicate(field="Seri", equal=highlight)
        chart = chart.encode(strokeWidth=alt.condition(chosen, alt.value(3.2), alt.value(1.6)),
                             opacity=alt.condition(chosen, alt.value(1.0), alt.value(0.45)))
    st.altair_chart(chart, width="stretch")
