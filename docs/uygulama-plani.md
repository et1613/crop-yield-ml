# Tarımsal Ürün Verimi Tahmini — Uygulama Planı

> **Tarihsel belge:** Bu doküman projenin başlangıç planıdır ve sonradan değişen kararları içerir. Güncel yöntem ve sonuçlar için [reports/rapor.docx](../reports/rapor.docx) geçerlidir. Başlıca farklar: en iyi model test RMSE'si yerine çapraz doğrulama (CV) RMSE'siyle seçilir; Random Forest en fazla 100 ağaçla sınırlıdır ve repodadır; değerlendirmeye naif tahminler, bootstrap güven aralıkları, ülke bazlı CV ve permütasyon önemi eklendi; uygulamanın varsayılan modeli Random Forest'tır.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Kaggle Crop Yield verisiyle verim (t/ha) tahmin eden 5 regresyon modelini eğitip karşılaştırmak, en iyilerini 4 sayfalı bir Streamlit uygulamasında sunmak.

**Architecture:** Tekrar kullanılabilir mantık `src/` paketinde (veri → öznitelik → eğitim → değerlendirme). Notebook'lar ve Streamlit uygulaması bu paketi çağırır, kendi içinde iş mantığı yazmaz. Eğitim `python -m src.train` ile bir kez çalışır, `models/*.joblib` ve `reports/metrics.json` üretir. Uygulama sadece bu çıktıları okur.

**Tech Stack:** Python, pandas, numpy, scikit-learn, matplotlib, seaborn, joblib, Streamlit, pytest, Jupyter.

**Spec:** `docs/tasarim-dokumani.md`

## Global Constraints

- Proje kökü: `crop-yield-ml/`. Tüm komutlar bu klasörde, `.venv` aktifken çalışır.
- Windows 11 + PowerShell'de çalışmalı. Yollar `pathlib` ile kurulur.
- Ham veri (`data/raw/`), işlenmiş veri (`data/processed/`) ve `.venv/` repoya girmez.
- Tüm rastgelelik `random_state=42`.
- Zamansal ayrım: eğitim `Year <= 2009`, test `Year >= 2010`.
- Hedef: `yield_t_ha = hg/ha_yield / 10000`. Modeller `log1p` hedefle eğitilir (`TransformedTargetRegressor`), metrikler t/ha cinsinden raporlanır.
- Çapraz doğrulama: yıla göre sıralı eğitim seti üzerinde `TimeSeriesSplit(n_splits=5)`, skor `neg_root_mean_squared_error`. *(19 Aralık: yıl sınırına uyan `YearTimeSeriesSplit` ile değiştirildi; satır bazlı bölme kat sınırındaki yılı ikiye bölüyordu.)*
- Uygulama arayüzü ve rapor Türkçe. Kod tanımlayıcıları İngilizce, yorumlar Türkçe.
- Teslim son sınırı: 25 Aralık 2026 14:00 (sınavla aynı saat). **Hedef teslim: 24 Aralık akşamı.** Takvim ve zaman kutusu için spec bölüm 7.
- Türkiye'ye özel içerik (varsayılan ülke, Türkiye trend grafiği, rapordaki Türkiye senaryosu) sadece gerçek veride `data_checks(...)["has_turkey"]` True ise üretilir. False ise verideki başka bir ülke kullanılır ve rapor buna göre yazılır.

## Review Focus

1. **Türkiye veride yok** → uygulama varsayılan ülke olarak verideki ilk ülkeyi seçer, hata vermez. (Test: Task 7, `test_default_country_fallback`)
2. **Eğitim aralığı dışında giriş** (ör. 40 °C, yıl 2030, pestisit 0) → tahmin yine gösterilir, ekstrapolasyon uyarısı çıkar, verim asla negatif olmaz. (Test: Task 7, `test_extrapolation_flags`, `test_prediction_non_negative`)
3. **Ülkede hiç yetiştirilmeyen ürün** (ör. Türkiye + Yams) → ürün listesi seçilen ülkenin verisindeki ürünlerle sınırlanır. (Test: Task 7, `test_items_for_country`)
4. **Model dosyaları yokken uygulamanın açılması** → çökmek yerine "Önce `python -m src.train` çalıştırın" mesajı gösterilir. (Test: Task 7, `test_missing_artifacts_message`)
5. **Test setinde görülmemiş ülke veya kategori** → `OneHotEncoder(handle_unknown="ignore")` sayesinde tahmin hata vermez. (Test: Task 3, `test_unknown_category_does_not_crash`)

---

## Dosya yapısı

| Dosya | Sorumluluk |
|---|---|
| `src/config.py` | Yollar, kolon adları, sabitler (`TEST_START_YEAR=2010`, `RANDOM_STATE=42`) |
| `src/data.py` | Ham CSV'yi yükleme, temizleme, zamansal ayrım, veri kontrolleri |
| `src/features.py` | `ColumnTransformer`, K-means iklim kümesi transformer'ı, k seçimi |
| `src/train.py` | Model tanımları, hiperparametre arama, model kaydetme (CLI: `python -m src.train`) |
| `src/evaluate.py` | Metrikler, karşılaştırma tablosu, grafikler, `metrics.json` |
| `app/utils.py` | Uygulama yardımcıları (artifact yükleme, varsayılan giriş, tahmin, senaryo) |
| `app/Tahmin.py`, `app/pages/*.py` | Streamlit sayfaları (sadece arayüz) |
| `notebooks/01_eda.ipynb`, `notebooks/02_modelleme.ipynb` | Anlatım ve grafikler, `src` fonksiyonlarını çağırır |
| `tests/` | pytest testleri, sentetik küçük veriyle (`tests/conftest.py`) |

---

### Task 1: Proje iskeleti, ortam ve veri

**Files:**
- Create: `.gitignore`, `requirements.txt`, `pytest.ini`, `src/__init__.py`, `src/config.py`, `tests/__init__.py`, `tests/conftest.py`, `tests/test_config.py`, `README.md` (taslak)

**Interfaces:**
- Produces: `src.config` sabitleri: `ROOT: Path`, `RAW_CSV = ROOT/"data/raw/yield_df.csv"`, `MODELS_DIR`, `REPORTS_DIR`, `FIGURES_DIR`, `TARGET = "yield_t_ha"`, `RAW_TARGET = "hg/ha_yield"`, `CAT_COLS = ["Area", "Item"]`, `NUM_COLS = ["Year", "average_rain_fall_mm_per_year", "pesticides_tonnes", "avg_temp"]`, `TEST_START_YEAR = 2010`, `RANDOM_STATE = 42`.
- Produces: `tests/conftest.py` fixture `toy_df() -> pd.DataFrame`. Ham şemada 3 ülke (`Turkey`, `Albania`, `Brazil`), 2 ürün, 2005–2012 yılları, `Brazil` için aynı (Area, Item, Year) satırının farklı `avg_temp` ile iki kez geçtiği bir tekrar, bir tam tekrar satır ve bir `Unnamed: 0` kolonu içerir.

- [ ] **Step 1: Python sürümünü doğrula.** `python -m venv .venv` ile ortamı kur, aktif et, `pip install -r requirements.txt` çalıştır (`pandas numpy scikit-learn matplotlib seaborn joblib streamlit pytest jupyter nbconvert`). Python 3.15 için wheel bulunamazsa dur ve kullanıcıya Python 3.13 kurmasını öner (`py install 3.13`), sonra `py -3.13 -m venv .venv`.
- [ ] **Step 2: `git init`, `.gitignore`** (`.venv/`, `data/raw/`, `data/processed/`, `__pycache__/`, `.ipynb_checkpoints/`, `*.zip`). `models/` repoya girer (küçükse). Random Forest dosyası 50 MB'ı geçerse `.gitignore`'a eklenir ve README'de yeniden eğitme talimatı verilir.
- [ ] **Step 3: Testi yaz** `tests/test_config.py::test_columns_defined`: `CAT_COLS` ve `NUM_COLS` kesişimi boş, `TEST_START_YEAR == 2010`, `RAW_CSV.name == "yield_df.csv"`.
- [ ] **Step 4: `pytest -q` çalıştır** → beklenen: FAIL (`src.config` yok).
- [ ] **Step 5: `src/config.py` yaz**, `pytest -q` → PASS.
- [ ] **Step 6: Kullanıcı adımı.** Kullanıcıdan ZIP'i https://www.kaggle.com/datasets/patelris/crop-yield-prediction-dataset adresinden indirip `data/raw/` klasörüne açmasını iste. Doğrulama: `python -c "import pandas as pd; print(pd.read_csv('data/raw/yield_df.csv').shape)"` → `(28242, 8)`.
- [ ] **Step 7: Commit** `chore: proje iskeleti ve ortam`.

### Task 2: Veri yükleme, temizleme, ayrım ve kontroller

**Files:**
- Create: `src/data.py`, `tests/test_data.py`

**Interfaces:**
- Consumes: `src.config`.
- Produces:
  - `load_raw(path: Path = RAW_CSV) -> pd.DataFrame`
  - `clean(df: pd.DataFrame) -> pd.DataFrame`: `Unnamed: 0` kolonunu atar, tam tekrarları siler, (Area, Item, Year) tekrarlarını `avg_temp` ortalaması alarak birleştirir (diğer kolonlar o grupta sabittir, `first` ile alınır), `yield_t_ha` ekler, `RAW_TARGET` kolonunu korur, index'i sıfırlar, yıla göre sıralar.
  - `temporal_split(df, test_start: int = TEST_START_YEAR) -> tuple[pd.DataFrame, pd.DataFrame]`
  - `random_split(df, test_size: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]` (`random_state=42`)
  - `data_checks(raw: pd.DataFrame) -> dict` anahtarları: `n_rows`, `n_exact_duplicates`, `n_key_duplicates`, `has_turkey: bool`, `rain_constant_per_country: bool`, `n_countries`, `n_items`, `year_min`, `year_max`, `n_missing`. *(19 Aralık güncellemesi: `n_cols`, `missing_columns`, `max_rows_per_key`, `missing_years`, `pesticides_constant_per_country_year`, `turkey_items`, `test_only_countries` eklendi; `load_raw` eksik kolonda `ValueError` verir.)*

- [ ] **Step 1: Testleri yaz** (`toy_df` ile):
  - `test_clean_removes_duplicates`: temizlik sonrası (Area, Item, Year) tekil; `Brazil` satırının `avg_temp` değeri iki değerin ortalaması.
  - `test_clean_target_conversion`: `yield_t_ha == hg/ha_yield / 10000`; `"Unnamed: 0" not in columns`.
  - `test_temporal_split_no_overlap`: `train.Year.max() <= 2009`, `test.Year.min() >= 2010`, satır toplamı korunur.
  - `test_data_checks_keys`: `has_turkey is True`, `n_exact_duplicates == 1`, `n_key_duplicates >= 1`.
- [ ] **Step 2: `pytest tests/test_data.py -v`** → FAIL.
- [ ] **Step 3: `src/data.py` fonksiyonlarını yaz.**
- [ ] **Step 4: `pytest tests/test_data.py -v`** → PASS.
- [ ] **Step 5: Gerçek veride çalıştır:** `python -c "from src.data import *; print(data_checks(load_raw()))"`. Çıktıyı kullanıcıya bildir: **Türkiye var mı, tekrar sayısı, yağış sabit mi.** `has_turkey` False ise spec 2. bölümdeki B planı geçerli olur.
- [ ] **Step 6: Commit** `feat: veri yükleme, temizleme ve zamansal ayrım`.

### Task 3: Öznitelik pipeline'ı ve K-means iklim kümesi

**Files:**
- Create: `src/features.py`, `tests/test_features.py`

**Interfaces:**
- Consumes: `src.config`, `src.data.clean`.
- Produces:
  - `class ClimateClusterer(BaseEstimator, TransformerMixin)`: `__init__(self, n_clusters: int = 4, random_state: int = 42)`. `fit(X)`: X içindeki ülke bazında ortalama yağış ve sıcaklığı hesaplar, `StandardScaler` + `KMeans` uygular. `transform(X)`: `iklim_kumesi` kolonunu (str) ekleyerek X'i döndürür. Bilinmeyen ülkeye en yakın merkez, ülkenin kendi yağış ve sıcaklık değerinden atanır.
  - `choose_k(df: pd.DataFrame, k_range=range(2, 11)) -> pd.DataFrame` kolonları: `k`, `inertia`, `silhouette`.
  - `build_preprocessor(use_cluster: bool, poly_degree: int | None = None, scale: bool = True) -> Pipeline` (`scale=False` sadece KNN ölçekleme karşılaştırması için, `StandardScaler` atlanır): `[ClimateClusterer (use_cluster ise)] → ColumnTransformer`. Kategorik: `OneHotEncoder(handle_unknown="ignore")` (`iklim_kumesi` dahil). Sayısal: pestisit ve yağışa `log1p` (`FunctionTransformer`), ardından `StandardScaler`. `poly_degree` verilirse sayısal dala `PolynomialFeatures(degree, include_bias=False)` eklenir.

- [ ] **Step 1: Testleri yaz:**
  - `test_scaler_fit_on_train_only`: train üzerinde fit edilen preprocessor'ın scaler ortalaması, test dahil verinin ortalamasından farklı ve train'in ortalamasına eşit.
  - `test_cluster_column_added`: `ClimateClusterer().fit_transform(df)` çıktısında `iklim_kumesi` var, ülke başına tek değer.
  - `test_unknown_category_does_not_crash`: train'de olmayan bir ülke içeren satır `transform` edilince hata yok, çıktı satır sayısı doğru.
  - `test_poly_increases_features`: `poly_degree=2` ile çıktı kolon sayısı, `None` ile olandan büyük.
- [ ] **Step 2: Çalıştır** → FAIL. **Step 3: Yaz.** **Step 4: Çalıştır** → PASS.
- [ ] **Step 5: Commit** `feat: öznitelik pipeline'ı ve iklim kümesi`.

### Task 4: EDA notebook'u

**Files:**
- Create: `notebooks/01_eda.ipynb`, `reports/figures/eda_*.png`

**Interfaces:**
- Consumes: `load_raw`, `clean`, `data_checks`, `choose_k`.

- [ ] **Step 1: Notebook bölümleri:** veri kontrolleri tablosu (`data_checks`), hedef dağılımı (ham ve log), ürün bazında verim kutu grafiği ve IQR uç değer sayıları, korelasyon ısı haritası, yıllara göre dünya ve Türkiye trendi (Türkiye varsa), K-means için dirsek ve silüet grafiği (`choose_k`, eğitim dönemi verisiyle) ve seçilen k'nin gerekçesi. Her grafiğin altında 2–3 cümlelik Türkçe yorum.
- [ ] **Step 2: Doğrula:** `jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb` hatasız biter. `reports/figures/` altında en az 5 `eda_*.png` dosyası oluşur.
- [ ] **Step 3:** Seçilen k değerini `src/config.py` içine `N_CLUSTERS` olarak yaz.
- [ ] **Step 4: Commit** `docs: keşifsel veri analizi`.

### Task 5: Modeller, hiperparametre arama ve eğitim komutu

**Files:**
- Create: `src/train.py`, `tests/test_train.py`

**Interfaces:**
- Consumes: `build_preprocessor`, `clean`, `temporal_split`, `random_split`, `N_CLUSTERS`.
- Produces:
  - `MODEL_NAMES = ["linear", "poly_ridge", "knn", "tree", "random_forest"]`
  - `make_pipeline(name: str, use_cluster: bool = True, scale: bool = True) -> TransformedTargetRegressor`: `Pipeline([("prep", build_preprocessor(...)), ("model", ...)])`, `func=np.log1p`, `inverse_func=np.expm1`.
  - `PARAM_GRIDS: dict[str, dict]`: spec 6.3'teki ızgaralar, `regressor__` önekiyle (ör. `regressor__model__n_neighbors`, `regressor__prep__...degree`).
  - `tune(name: str, X: pd.DataFrame, y: pd.Series, n_iter: int = 30) -> GridSearchCV | RandomizedSearchCV`: `random_forest` için RandomizedSearchCV, diğerleri GridSearchCV. `cv=TimeSeriesSplit(5)`, `n_jobs=-1`. X yıla göre sıralı olmalı.
  - `train_all(df: pd.DataFrame, quick: bool = False) -> dict[str, dict]`: Her model için varsayılan ve optimize sürümü eğitir. `{name: {"default": est, "tuned": est, "best_params": dict, "cv_rmse": float, "fit_seconds": float}}` döndürür. `quick=True` ızgaraları küçültür (test ve deneme için).
  - CLI `python -m src.train [--quick]`: zamansal ayrımla `train_all` çalıştırır, `models/{name}.joblib` (tuned) ve `models/best_model.joblib` kaydeder, ardından `src.evaluate.write_report(...)` çağırır.

- [ ] **Step 1: Testleri yaz** (`toy_df` genişletilmiş hâli, `quick=True`):
  - `test_all_pipelines_fit_predict`: her `MODEL_NAMES` için fit ve predict çalışır, tahminler sonlu ve `>= 0`.
  - `test_param_grid_keys_valid`: her ızgara anahtarı `make_pipeline(name).get_params()` içinde var.
  - `test_tune_uses_timeseries_split`: `tune(...).cv` bir `TimeSeriesSplit` ve `n_splits == 5`.
- [ ] **Step 2: Çalıştır** → FAIL. **Step 3: Yaz.** **Step 4: Çalıştır** → PASS.
- [ ] **Step 5: Commit** `feat: modeller ve hiperparametre arama`.

### Task 6: Değerlendirme, grafikler ve modelleme notebook'u

**Files:**
- Create: `src/evaluate.py`, `tests/test_evaluate.py`, `notebooks/02_modelleme.ipynb`

**Interfaces:**
- Consumes: `train_all`, `temporal_split`, `random_split`, `make_pipeline`.
- Produces:
  - `regression_metrics(y_true, y_pred) -> dict` anahtarları: `r2`, `mae`, `rmse`.
  - `compare_models(results: dict, X_test, y_test) -> pd.DataFrame` kolonları: `model`, `variant` (`default`/`tuned`), `r2`, `mae`, `rmse`, `fit_seconds`. RMSE'ye göre sıralı.
  - `split_comparison(df) -> pd.DataFrame`: her model, optimize parametrelerle hem rastgele hem zamansal ayrımda değerlendirilir (kolonlar: `model`, `split`, `r2`, `rmse`).
  - `per_item_error(model, test_df) -> pd.DataFrame` (ürün bazında MAE ve RMSE).
  - `cluster_ablation(df) -> pd.DataFrame`: en iyi model `use_cluster=True/False` ile.
  - `plot_validation_curve(name, param, values, X, y, path)`, `plot_pred_vs_actual(...)`, `plot_residuals(...)`, `plot_feature_importance(...)`, `plot_model_comparison(...)`: hepsi PNG'yi `reports/figures/` klasörüne kaydeder.
  - `write_report(results, test_df, path=REPORTS_DIR/"metrics.json")`. JSON şeması: `{"best_model": str, "test_years": [2010, 2013], "models": [{"model","variant","r2","mae","rmse","fit_seconds","best_params"}], "split_comparison": [...], "per_item": [...], "train_ranges": {kolon: [min, max]}}`.

- [ ] **Step 1: Testleri yaz:**
  - `test_regression_metrics_known_values`: `y_true=[1,2,3]`, `y_pred=[1,2,4]` → `mae == 1/3`, `rmse == sqrt(1/3)`.
  - `test_write_report_schema`: `quick` eğitim sonucu ile yazılan JSON'da yukarıdaki anahtarların hepsi var, `best_model in MODEL_NAMES`.
- [ ] **Step 2: Çalıştır** → FAIL. **Step 3: Yaz.** **Step 4: Çalıştır** → PASS.
- [ ] **Step 5: Gerçek eğitim:** Önce `python -m src.train --quick` ile süreyi ölç, sonra `python -m src.train` (arka planda; uzun sürebilir). Beklenen çıktılar: `models/` altında 5 model + `best_model.joblib`, `reports/metrics.json`. Random Forest araması 20 dakikayı aşarsa `n_iter` 15'e düşürülür ve bu raporda belirtilir.
- [ ] **Step 6: `02_modelleme.ipynb`:** `metrics.json` ve modelleri yükler. Karşılaştırma tablosu, varsayılan ve optimize sonuçlar, KNN k eğrisi, karar ağacı derinlik eğrisi, KNN ölçeklemeli/ölçeklemesiz karşılaştırması, rastgele ve zamansal ayrım tablosu, ürün bazında hata, iklim kümesi ablation'ı, sığ bir karar ağacının (`max_depth=3`) görselleştirmesi. Her bölümün altında Türkçe yorum. Doğrulama: `nbconvert --execute` hatasız biter ve şu dosyalar oluşur: `reports/figures/val_knn_k.png`, `reports/figures/val_tree_depth.png`, `reports/figures/model_comparison.png`, `reports/figures/pred_vs_actual.png`, `reports/figures/residuals.png`, `reports/figures/feature_importance.png`, `reports/figures/tree_depth3.png`. Rapor (Task 8) bu dosyaları gömer.
- [ ] **Step 7: Commit** `feat: değerlendirme ve modelleme analizi`.

### Task 7: Streamlit uygulaması

**Files:**
- Create: `app/utils.py`, `app/Tahmin.py`, `app/pages/2_Iklim_Senaryosu.py`, `app/pages/3_Model_Karsilastirma.py`, `app/pages/4_Veri_Kesfi.py`, `tests/test_app_utils.py`, `tests/test_app_smoke.py`

**Interfaces:**
- Consumes: `models/*.joblib`, `reports/metrics.json`, `src.data.load_raw`, `src.data.clean`.
- Produces (`app/utils.py`):
  - `load_artifacts(models_dir: Path, report_path: Path) -> tuple[dict[str, object], dict] | None`. Dosya yoksa `None` döner. Sayfalar `None` görünce `st.error("Model dosyaları bulunamadı. Önce `python -m src.train` çalıştırın.")` gösterir ve `st.stop()` çağırır.
  - `default_country(df) -> str`: veride `"Turkey"` varsa onu, yoksa alfabetik ilk ülkeyi döndürür.
  - `items_for_country(df, country) -> list[str]`
  - `default_inputs(df, country, item) -> dict`: o ülke ve ürünün son yılındaki `Year`, yağış, pestisit ve `avg_temp` değerleri.
  - `predict_yield(model, inputs: dict) -> float`: t/ha cinsinden, `max(0.0, ...)` ile kırpılmış.
  - `extrapolation_flags(inputs: dict, train_ranges: dict) -> list[str]`: aralık dışındaki kolon adları.
  - `scenario_curve(model, base_inputs: dict, deltas=np.arange(-1, 3.25, 0.25)) -> pd.DataFrame` kolonları: `delta_temp`, `yield_t_ha`.
- Sayfa içerikleri spec 6.5'te. Uygulama içinde eğitim yapılmaz. Veri ve modeller `@st.cache_data` / `@st.cache_resource` ile önbelleğe alınır.

- [ ] **Step 1: Testleri yaz** (`tests/test_app_utils.py`, sahte bir model ve `toy_df` ile):
  - `test_default_country_fallback`: `Turkey` çıkarılmış df'de dönen değer `"Albania"`.
  - `test_items_for_country`: sadece o ülkenin ürünleri döner.
  - `test_extrapolation_flags`: `avg_temp=40` ve `Year=2030` girilince ikisi de listede; aralık içi girişte liste boş.
  - `test_prediction_non_negative`: negatif tahmin yapan sahte modelde `predict_yield == 0.0`.
  - `test_missing_artifacts_message`: boş klasörde `load_artifacts` `None` döner.
  - `test_scenario_curve_shape`: satır sayısı `len(deltas)`.
- [ ] **Step 2: Çalıştır** → FAIL. **Step 3: `app/utils.py` yaz.** **Step 4: Çalıştır** → PASS.
- [ ] **Step 5: Sayfaları yaz.** Smoke test `tests/test_app_smoke.py`: `streamlit.testing.v1.AppTest.from_file` ile 4 sayfanın her biri `run()` sonrası `exception` listesi boş olacak şekilde açılır (gerçek artifact'lar gerekli, yoksa `pytest.skip`).
- [ ] **Step 6: Elle doğrula:** `streamlit run app/Tahmin.py` → tarayıcıda 4 sayfa açılıyor. Türkiye/Buğday tahmini, senaryo eğrisi ve ekstrapolasyon uyarısı (sıcaklık 40 °C) görünüyor. Ekran görüntüleri `reports/figures/app_*.png` olarak kaydedilir.
- [ ] **Step 7: Commit** `feat: Streamlit uygulaması`.

### Task 8: Rapor, README ve çalışma notları

**Files:**
- Create: `reports/rapor.md` (+ PDF dışa aktarımı), `CALISMA_NOTLARI.md`
- Modify: `README.md`

- [ ] **Step 1: `reports/rapor.md`:** spec 6.7'deki 8 bölüm. Sayılar `metrics.json` dosyasından alınır, grafikler `reports/figures/` klasöründen gömülür. Kısıtlar bölümü: pestisit ülke toplamı, yağış sabitliği (Task 2 bulgusu), veri 2013'te bitiyor, ağaç modellerinin ekstrapolasyon sınırı.
- [ ] **Step 2: `README.md`:** proje özeti, Kaggle linki, kurulum (`python -m venv`, `pip install -r requirements.txt`), veriyi indirme, `python -m src.train`, `streamlit run app/Tahmin.py`, `pytest`, klasör yapısı, sonuç tablosu (kısa), ekran görüntüsü.
- [ ] **Step 3: `CALISMA_NOTLARI.md`:** her konu için "ne / neden / sınavda nasıl sorulur" formatı: lineer ve polinom regresyon, en küçük kareler, overfitting/underfitting, bias-variance, karar ağacı ve Gini, KNN ve k seçimi, ölçekleme, K-means ve silüet, train/test ayrımı ve sızıntı, çapraz doğrulama ve TimeSeriesSplit, GridSearch ve RandomizedSearch, R²/MAE/RMSE, one-hot encoding, log dönüşümü, Random Forest (bagging).
- [ ] **Step 4: Son doğrulama:** temiz bir klonda README talimatları baştan sona çalışıyor; `pytest -q` tamamen geçiyor.
- [ ] **Step 5 (isteğe bağlı, zaman kalırsa):** Streamlit Community Cloud'a yayınlama ve linki README'ye ekleme. Kullanıcının hesabıyla, kullanıcı onayıyla yapılır.
- [ ] **Step 6: Commit** `docs: rapor, README ve çalışma notları`. GitHub'a yükleme kullanıcı repoyu oluşturunca yapılır (kullanıcı onayıyla).
