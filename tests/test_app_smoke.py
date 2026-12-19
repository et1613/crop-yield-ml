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
    if not READY:
        assert len(at.error) >= 1  # eksik veri/model için kullanıcıya mesaj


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
def test_prediction_page_defaults_to_best_model():
    import json

    best = json.loads((REPORTS_DIR / "metrics.json").read_text(encoding="utf-8"))["best_model"]
    at = AppTest.from_file(str(ROOT / "app/Tahmin.py"), default_timeout=120).run()
    assert at.selectbox(key="tahmin_model").value == best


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
