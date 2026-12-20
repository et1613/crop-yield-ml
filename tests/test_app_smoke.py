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
    words = ["n_neighbors", "regressor__", "log1p", "OneHotEncoder", "metrics.json", ".joblib"]
    # Model Karşılaştırma bir değerlendirme sayfası: metrik adları içeriğin kendisi, ama açıklamasıyla birlikte
    if "Model_Karşılaştırma" in page:
        assert "RMSE" in main_text and "büyük hataları" in main_text
    else:
        words.append("RMSE")
    for word in words:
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



# --- Belirsizlik ipuçları, model ayrımı ve grafiklerin gerçekten çizilmesi ----------------------------------------
SELECT_KEYS = {"app/Tahmin.py": "tahmin", "app/pages/2_İklim_Senaryosu.py": "senaryo", "app/pages/4_Veri_Keşfi.py": "kesif"}


def _main_text(at) -> str:
    """Ana görünümdeki (Teknik detaylar dışındaki) markdown, uyarı, bilgi ve açıklama metinleri."""
    tech = {id(m) for e in at.expander if e.label == "Teknik detaylar" for m in e.markdown}
    parts = [m.value for m in at.markdown if id(m) not in tech]
    parts += [w.value for w in at.warning] + [i.value for i in at.info] + [c.value for c in at.caption]
    return " ".join(parts)


@needs_artifacts
@pytest.mark.parametrize("page", list(SELECT_KEYS))
def test_new_country_shows_uncertainty_note(page):
    """Sudan eğitim verisinde hiç yok (yalnızca 2012–2013): üç sayfa da bunu açıkça uyarır."""
    at = AppTest.from_file(str(ROOT / page), default_timeout=120).run()
    at.selectbox(key=f"{SELECT_KEYS[page]}_country").set_value("Sudan").run()
    assert not at.exception, at.exception
    notes = " ".join(w.value for w in at.warning)
    assert "Sudan" in notes and "hiç görmedi" in notes


@needs_artifacts
@pytest.mark.parametrize("country, item, expected", [
    ("Austria", "Sorghum", "hiç yok"), ("Montenegro", "Maize", "yalnızca 4 yıl")])
def test_prediction_page_flags_series_without_training_history(country, item, expected):
    at = AppTest.from_file(str(ROOT / "app/Tahmin.py"), default_timeout=120).run()
    at.selectbox(key="tahmin_country").set_value(country).run()
    at.selectbox(key="tahmin_item").set_value(item).run()
    assert not at.exception, at.exception
    assert expected in " ".join(n.value for n in list(at.warning) + list(at.info))


@needs_artifacts
def test_prediction_page_shows_typical_error_and_no_history_note_for_long_series():
    at = AppTest.from_file(str(ROOT / "app/Tahmin.py"), default_timeout=120).run()
    assert not at.warning  # Türkiye / Buğday: uzun geçmiş, aralık içi girdiler
    hero = next(m.value for m in at.markdown if 'class="hero-value"' in m.value)
    assert "ortalama" in hero and "sapıyor" in hero  # belirsizlik ipucu sonuç kartının içinde


@needs_artifacts
def test_new_country_error_is_stated_once_with_the_matching_number():
    """Sudan: sonuç kartı yeni ülke sapmasını bilinen ülkelerle kıyaslar, uyarı aynı sayıyı tekrarlamaz;
    İklim sayfasının dipnotu senaryo farkları için bilinen ülke değil yeni ülke sapmasını eşik alır."""
    import json

    from app.utils import format_tr

    report = json.loads((REPORTS_DIR / "metrics.json").read_text(encoding="utf-8"))
    at = AppTest.from_file(str(ROOT / "app/Tahmin.py"), default_timeout=120).run()
    at.selectbox(key="tahmin_country").set_value("Sudan").run()
    assert not at.exception, at.exception
    model = at.selectbox(key="tahmin_model").value
    unseen = format_tr(next(u["mae"] for u in report["unseen_country"] if u["model"] == model), 2)
    known = format_tr(next(m["mae"] for m in report["models"] if m["model"] == model and m["variant"] == "tuned"), 2)
    hero = next(m.value for m in at.markdown if 'class="hero-value"' in m.value)
    assert f"{unseen} t/ha" in hero and f"bilinen ülkelerde {known} t/ha" in hero
    notes = " ".join(w.value for w in at.warning)
    assert "hiç görmedi" in notes and unseen not in notes

    at = AppTest.from_file(str(ROOT / "app/pages/2_İklim_Senaryosu.py"), default_timeout=120).run()
    at.selectbox(key="senaryo_country").set_value("Sudan").run()
    assert not at.exception, at.exception
    # Eşik, fark sapmadan küçükse özet cümlesinde, değilse dipnotta söylenir (ikisinde birden değil)
    text = " ".join(m.value for m in at.markdown if 'class="footnote"' in m.value or 'class="takeaway"' in m.value)
    stated = [f"hiç görülmemiş ülkelerde ortalama {unseen} t/ha saptı" in text,
              f"hiç görülmemiş ülkelerdeki ortalama sapmasından ({unseen} t/ha)" in text]
    assert stated.count(True) == 1, text


@needs_artifacts
def test_model_choice_separates_cv_best_from_app_default():
    """CV ile seçilen en iyi model (KNN) ile uygulamanın varsayılanı (Random Forest) ayrı ayrı adlandırılır."""
    at = AppTest.from_file(str(ROOT / "app/Tahmin.py"), default_timeout=120).run()
    options = at.selectbox(key="tahmin_model").options
    assert any("önerilen" in o for o in options) and any("çapraz doğrulamada en iyi" in o for o in options)
    at = AppTest.from_file(str(ROOT / "app/pages/3_Model_Karşılaştırma.py"), default_timeout=120).run()
    assert not at.exception, at.exception
    main = _main_text(at)
    assert "Çapraz doğrulamada en iyi" in main and "Uygulamanın modeli" in main


def _chart_rows(chart) -> int:
    """Bir Altair grafiğinin (Vega-Lite) veri tablolarındaki toplam satır sayısı."""
    import pyarrow as pa

    blobs = [d.data.data for d in chart.proto.datasets] + ([chart.proto.data.data] if chart.proto.data.data else [])
    return sum(pa.ipc.open_stream(b).read_all().num_rows for b in blobs)


@needs_artifacts
@pytest.mark.parametrize("page, minimum", [("app/Tahmin.py", 1), ("app/pages/2_İklim_Senaryosu.py", 1),
                                           ("app/pages/3_Model_Karşılaştırma.py", 4), ("app/pages/4_Veri_Keşfi.py", 4)])
def test_pages_render_non_empty_charts(page, minimum):
    import json

    at = AppTest.from_file(str(ROOT / page), default_timeout=120).run()
    assert not at.exception, at.exception
    charts = at.get("vega_lite_chart")
    assert len(charts) >= minimum
    for chart in charts:
        spec = json.loads(chart.proto.spec)
        assert "layer" in spec or "mark" in spec
        assert _chart_rows(chart) > 0


# --- UI denetimi: belirsizlik, tekrar, vurgu ve tutarlılık ---------------------------------------
SCENARIO = "app/pages/2_İklim_Senaryosu.py"


@needs_artifacts
def test_scenario_takeaway_states_when_change_is_within_typical_error():
    """Türkiye / Buğday +3 °C: değişim (≈0,4 t/ha) modelin ortalama sapmasından küçük; özet cümlesi bunu söyler."""
    at = AppTest.from_file(str(ROOT / SCENARIO), default_timeout=120).run()
    assert not at.exception, at.exception
    takeaway = next(m.value for m in at.markdown if 'class="takeaway"' in m.value)
    assert "ortalama sapmasından (1,19 t/ha) küçük" in takeaway
    foot = next(m.value for m in at.markdown if 'class="footnote"' in m.value)
    assert "1,19" not in foot  # aynı uyarı dipnotta tekrarlanmaz


@needs_artifacts
def test_scenario_does_not_repeat_the_same_box_twice():
    """En yüksek tahmin aralığın üst ucundaysa ayrı 'En yüksek tahmin' kutusu gösterilmez."""
    at = AppTest.from_file(str(ROOT / SCENARIO), default_timeout=120).run()
    boxes = next(m.value for m in at.markdown if 'class="stats"' in m.value)
    assert boxes.count('class="stat"') == 2
    assert "En yüksek tahmin" not in boxes
    assert "+%" not in boxes  # yön oktan okunur; etiket Tahmin sayfasıyla aynı biçimde (▲ %18)


@needs_artifacts
def test_scenario_chart_hint_mentions_grey_zone_only_when_drawn():
    """Turuncu artık ana vurgu rengi; veri dışı alan gri çizilir ve metin de gri der."""
    at = AppTest.from_file(str(ROOT / SCENARIO), default_timeout=120).run()
    hints = [m.value for m in at.markdown if 'class="card-hint"' in m.value]
    assert hints and not any("gri alan" in h.lower() for h in hints)
    at.selectbox(key="senaryo_country").set_value("Mali").run()  # +3 °C eğitim aralığını aşar
    hints = [m.value for m in at.markdown if 'class="card-hint"' in m.value]
    assert any("gri alan" in h.lower() for h in hints)
    assert not any("kehribar" in w.value.lower() for w in at.warning)


@pytest.mark.parametrize("page", PAGES)
def test_every_page_opens_with_the_dark_title_band(page):
    """Her sayfa aynı başlık bandıyla açılır: küçük üst etiket, başlık, amaç cümlesi."""
    at = AppTest.from_file(str(ROOT / page), default_timeout=120).run()
    band = [m.value for m in at.markdown if 'class="eyebrow"' in m.value]
    assert len(band) == 1
    assert any('class="page-sub"' in m.value for m in at.markdown)


@needs_artifacts
def test_scenario_slider_says_which_end_the_boxes_use():
    at = AppTest.from_file(str(ROOT / SCENARIO), default_timeout=120).run()
    slider = at.get("select_slider")[0]
    assert "üst uç" in slider.proto.help


@needs_artifacts
def test_data_page_highlights_the_selected_crop_among_all_crops():
    import json

    at = AppTest.from_file(str(ROOT / "app/pages/4_Veri_Keşfi.py"), default_timeout=120).run()
    assert not at.exception, at.exception
    specs = [json.loads(c.proto.spec) for c in at.get("vega_lite_chart")]
    widths = [s["encoding"]["strokeWidth"] for s in specs if "strokeWidth" in s.get("encoding", {})]
    assert len(widths) == 1, "yalnız 'tüm ürünler' grafiği vurgu kullanır"
    assert "Buğday" in json.dumps(widths[0]["condition"], ensure_ascii=False)


@needs_artifacts
def test_comparison_table_numbers_are_right_aligned_and_naive_row_explained():
    import json

    at = AppTest.from_file(str(ROOT / "app/pages/3_Model_Karşılaştırma.py"), default_timeout=120).run()
    assert not at.exception, at.exception
    hint = next(m.value for m in at.markdown if 'class="card-hint"' in m.value and "Naif" in m.value)
    assert "ürün ortalaması" in hint and "son yılın verimi" in hint
    columns = json.loads(at.dataframe[0].proto.columns)
    assert all(columns[c].get("alignment") == "right" for c in ("Bilinen ülke", "Yeni ülke"))


@needs_artifacts
@pytest.mark.parametrize("page", PAGES)
def test_sidebar_shows_the_same_data_scope_on_every_page(page):
    at = AppTest.from_file(str(ROOT / page), default_timeout=120).run()
    assert not at.exception, at.exception
    assert any("101 ülke · 10 ürün" in m.value for m in at.sidebar.markdown)


COMPARISON = "app/pages/3_Model_Karşılaştırma.py"


def _main_view(at):
    """Teknik detaylar dışındaki öğeler (ana görünüm)."""
    tech = [e for e in at.expander if e.label == "Teknik detaylar"]
    tech_ids = {id(x) for e in tech for x in [*e.dataframe, *e.markdown, *e.get("vega_lite_chart")]}
    return tech_ids


def _dataset_rows(chart) -> list[int]:
    """Grafiğin her veri kümesindeki satır sayısı (katman başına ayrı)."""
    import pyarrow as pa

    return [pa.ipc.open_stream(d.data.data).read_all().num_rows for d in chart.proto.datasets]


@needs_artifacts
def test_comparison_page_shows_all_three_metrics_up_front():
    """R², MAE ve RMSE ana görünümde aynı tabloda; çapraz doğrulama ortalaması ve katlar arası yayılımıyla."""
    at = AppTest.from_file(str(ROOT / COMPARISON), default_timeout=120).run()
    assert not at.exception, at.exception
    tech_ids = _main_view(at)
    tables = [d.value for d in at.dataframe if id(d) not in tech_ids]
    full = [t for t in tables if {"R²", "MAE (t/ha)", "RMSE (t/ha)", "CV RMSE"} <= set(t.columns)]
    assert len(full) == 1
    assert "±" in " ".join(full[0]["CV RMSE"].astype(str))
    assert "Naif tahmin" in set(full[0]["Model"])


@needs_artifacts
def test_comparison_page_shows_train_vs_test_overfitting_check():
    import json

    at = AppTest.from_file(str(ROOT / COMPARISON), default_timeout=120).run()
    assert not at.exception, at.exception
    tech_ids = _main_view(at)
    main_md = " ".join(m.value for m in at.markdown if id(m) not in tech_ids)
    assert "Aşırı öğrenme" in main_md and "ezber" in main_md
    charts = [c for c in at.get("vega_lite_chart") if id(c) not in tech_ids]
    specs = [json.dumps(json.loads(c.proto.spec), ensure_ascii=False) for c in charts]
    assert any("Eğitim" in s and "Test" in s for s in specs)


@needs_artifacts
def test_comparison_page_plots_predictions_against_actual_test_values():
    """Tahmin–gerçek grafiği ana görünümde ve test yıllarının bütün satırlarını çizer."""
    import json

    from src.data import temporal_split
    from app.common import get_data

    n_test = len(temporal_split(get_data())[1])
    at = AppTest.from_file(str(ROOT / COMPARISON), default_timeout=120).run()
    assert not at.exception, at.exception
    tech_ids = _main_view(at)
    charts = [c for c in at.get("vega_lite_chart") if id(c) not in tech_ids]
    scatter = [c for c in charts if "Gerçek verim" in json.dumps(json.loads(c.proto.spec), ensure_ascii=False)]
    assert len(scatter) == 1
    assert n_test in _dataset_rows(scatter[0])
