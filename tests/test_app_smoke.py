"""Streamlit sayfalarının hatasız açıldığını doğrular (AppTest).

Veri veya model dosyaları yoksa sayfalar çökmek yerine st.error mesajı göstermelidir.
"""
import pytest
from streamlit.testing.v1 import AppTest

from src.config import CLEAN_CSV, MODELS_DIR, RAW_CSV, REPORTS_DIR, ROOT

PAGES = ["app/Tahmin.py", "app/pages/2_İklim_Senaryosu.py",
         "app/pages/3_Model_Karşılaştırma.py", "app/pages/4_Veri_Keşfi.py"]
READY = (RAW_CSV.exists() or CLEAN_CSV.exists()) and (REPORTS_DIR / "metrics.json").exists() and (MODELS_DIR / "best_model.joblib").exists()


@pytest.mark.parametrize("page", PAGES)
def test_page_runs_without_exception(page):
    at = AppTest.from_file(str(ROOT / page), default_timeout=120).run()
    assert not at.exception, at.exception
    # AppTest derleme hatasını exception olarak göstermez, sayfa sadece boş kalır: başlığın çizildiğini de denetle
    assert len(at.title) == 1, "sayfa çizilmedi (sözdizimi hatası olabilir)"
    if not READY:
        assert len(at.error) >= 1  # eksik veri/model için kullanıcıya mesaj


def test_all_sources_compile():
    """Uygulama ve kaynak kodundaki her dosya derlenir (AppTest boş sayfayı hata saymadığı için ayrı güvence)."""
    files = sorted([*(ROOT / "app").rglob("*.py"), *(ROOT / "src").glob("*.py")])
    assert len(files) >= 10
    for path in files:
        compile(path.read_bytes(), str(path), "exec")


# --- Eksik dosya ve uç değer senaryoları -------------------------------------------------------
import app.common as common  # noqa: E402
import streamlit as st  # noqa: E402

MODEL_PAGES = PAGES[:3]  # Veri Keşfi model kullanmaz


@pytest.mark.parametrize("page", MODEL_PAGES)
def test_pages_stop_with_message_when_models_missing(page, tmp_path, monkeypatch):
    monkeypatch.setattr(common, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(common, "REPORTS_DIR", tmp_path)
    st.cache_resource.clear()
    at = AppTest.from_file(str(ROOT / page), default_timeout=120).run()
    assert not at.exception, at.exception
    assert any("python -m src.train" in e.value for e in at.error)


@pytest.mark.parametrize("page", ["app/Tahmin.py", "app/pages/4_Veri_Keşfi.py"])
def test_pages_stop_with_message_when_data_missing(page, monkeypatch):
    def missing():
        raise FileNotFoundError("yok")

    monkeypatch.setattr(common, "load_clean", missing)
    st.cache_data.clear()
    at = AppTest.from_file(str(ROOT / page), default_timeout=120).run()
    st.cache_data.clear()
    assert not at.exception, at.exception
    assert any("Veri bulunamadı" in e.value for e in at.error)


needs_artifacts = pytest.mark.skipif(not READY, reason="veri veya model dosyaları yok")


@needs_artifacts
def test_prediction_page_warns_for_out_of_range_inputs():
    at = AppTest.from_file(str(ROOT / "app/Tahmin.py"), default_timeout=120).run()
    temp = next(n for n in at.number_input if n.label.startswith("Sıcaklık"))
    year = next(n for n in at.number_input if n.label == "Yıl")
    temp.set_value(40.0)
    year.set_value(2030)
    at.run()
    assert not at.exception, at.exception
    assert any("geçmiş verinin dışında" in w.value for w in at.warning)
    assert any("2009" in i.value for i in at.info)  # 2030 için eğitim sonrası yıl notu
    assert any("hero-value" in m.value and "t/ha" in m.value for m in at.markdown)  # sonuç kartı


@needs_artifacts
def test_prediction_page_defaults_to_input_sensitive_model():
    """Tahmin sayfası girdilere tepki veren modelle açılır (KNN sıcaklık/yağış/pestisit kutularına tepki vermez)."""
    expected = "random_forest" if (MODELS_DIR / "random_forest.joblib").exists() else "tree"
    at = AppTest.from_file(str(ROOT / "app/Tahmin.py"), default_timeout=120).run()
    assert at.selectbox(key="tahmin_model").value == expected


@needs_artifacts
def test_prediction_follows_temperature_input():
    """Koşul kutuları süs değil: sıcaklık değişince ekrandaki tahmin, modelin yeni girdiyle tahminine eşit olur."""
    import joblib

    from app.utils import format_tr, predict_yield

    at = AppTest.from_file(str(ROOT / "app/Tahmin.py"), default_timeout=120).run()

    def shown():
        return next(m.value for m in at.markdown if 'class="hero-value"' in m.value)  # CSS bloğu değil, sonuç kartı

    before = shown()
    temp = next(n for n in at.number_input if n.label.startswith("Sıcaklık"))
    new_temp = round(float(temp.value) - 5.0, 1)
    temp.set_value(new_temp).run()
    assert not at.exception, at.exception
    inputs = {"Area": at.selectbox(key="tahmin_country").value, "Item": at.selectbox(key="tahmin_item").value,
              "avg_temp": new_temp}
    for n in at.number_input:
        if n.label.startswith("Yıl"):
            inputs["Year"] = int(n.value)
        elif n.label.startswith("Yağış"):
            inputs["average_rain_fall_mm_per_year"] = float(n.value)
        elif n.label.startswith("Pestisit"):
            inputs["pesticides_tonnes"] = float(n.value)
    model = joblib.load(MODELS_DIR / f"{at.selectbox(key='tahmin_model').value}.joblib")
    expected = format_tr(predict_yield(model, inputs), 2)
    assert f'class="hero-value">{expected}<span>' in shown()
    assert shown() != before  # varsayılan Random Forest'ta −5 °C Türkiye/Buğday tahminini değiştirir


@needs_artifacts
def test_scenario_page_knn_shows_flat_line_warning():
    at = AppTest.from_file(str(ROOT / "app/pages/2_İklim_Senaryosu.py"), default_timeout=120).run()
    at.selectbox(key="senaryo_model").set_value("knn").run()
    assert not at.exception, at.exception
    assert any("KNN" in w.value for w in at.warning)


@needs_artifacts
def test_scenario_page_marks_out_of_range_temperatures():
    at = AppTest.from_file(str(ROOT / "app/pages/2_İklim_Senaryosu.py"), default_timeout=120).run()
    at.selectbox(key="senaryo_country").set_value("Mali").run()  # sıcak ülke: +3 °C eğitim aralığını aşar
    assert not at.exception, at.exception
    assert any("ekstrapolasyon" in w.value for w in at.warning)


@needs_artifacts
def test_comparison_page_figures_exist_and_params_in_expander():
    import re

    from src.config import FIGURES_DIR

    source = (ROOT / "app/pages/3_Model_Karşılaştırma.py").read_text(encoding="utf-8")
    stems = set(re.findall(r'"([a-z_0-9]+)"\]?[,\]]', source.split("FIGURES = {")[1].split("}")[0]))
    stems = {s for s in stems if (FIGURES_DIR / f"{s}.png").exists() or "_" in s}
    for stem in stems:
        assert (FIGURES_DIR / f"{stem}.png").exists(), stem
    at = AppTest.from_file(str(ROOT / "app/pages/3_Model_Karşılaştırma.py"), default_timeout=120).run()
    assert not at.exception, at.exception
    # Teknik ayrıntılar (hiperparametreler, ayrım karşılaştırması) tek bir kapalı bölümde
    tech = [e for e in at.expander if e.label == "Teknik detaylar"]
    assert len(tech) == 1
    assert any("hiperparametre" in m.value.lower() for m in tech[0].markdown)


@needs_artifacts
@pytest.mark.parametrize("page", PAGES)
def test_main_view_has_no_developer_jargon(page):
    """Ana görünümde (Teknik detaylar dışında) ham parametre adları ve dosya yolları görünmez."""
    at = AppTest.from_file(str(ROOT / page), default_timeout=120).run()
    assert not at.exception, at.exception
    tech_ids = {id(m) for e in at.expander if e.label == "Teknik detaylar" for m in e.markdown}
    main_text = " ".join(m.value for m in at.markdown if id(m) not in tech_ids)
    for word in ("n_neighbors", "regressor__", "log1p", "OneHotEncoder", "metrics.json", ".joblib", "RMSE"):
        assert word not in main_text, (page, word)
    assert len([e for e in at.expander if e.label == "Teknik detaylar"]) == 1


@needs_artifacts
@pytest.mark.parametrize("page", MODEL_PAGES)
def test_pages_tolerate_legacy_metrics_and_missing_forest(page, tmp_path, monkeypatch):
    """Denetim öncesi biçimdeki metrics.json (naif tahmin, bootstrap, yıllık hata, yeni ülke ve permütasyon bölümleri
    yok) ve eksik Random Forest dosyası sayfaları çökertmez; etkileşimli sayfalar Karar Ağacı'na düşer."""
    import json
    import shutil

    report = json.loads((REPORTS_DIR / "metrics.json").read_text(encoding="utf-8"))
    for key in ["selection_metric", "baselines", "bootstrap", "per_year", "unseen_country", "permutation_importance"]:
        report.pop(key)
    (tmp_path / "metrics.json").write_text(json.dumps(report), encoding="utf-8")
    for path in MODELS_DIR.glob("*.joblib"):
        if path.stem != "random_forest":
            shutil.copy(path, tmp_path / path.name)
    monkeypatch.setattr(common, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(common, "REPORTS_DIR", tmp_path)
    st.cache_resource.clear()
    at = AppTest.from_file(str(ROOT / page), default_timeout=120).run()
    st.cache_resource.clear()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    if page != "app/pages/3_Model_Karşılaştırma.py":
        key = "tahmin_model" if page == "app/Tahmin.py" else "senaryo_model"
        assert at.selectbox(key=key).value == "tree"
