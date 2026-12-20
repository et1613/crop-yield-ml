# Tarımsal Ürün Verimi Tahmini — Tasarım Dokümanı

> **Tarihsel belge:** Bu doküman projenin başlangıç planıdır ve sonradan değişen kararları içerir. Güncel yöntem ve sonuçlar için [reports/rapor.docx](../reports/rapor.docx) geçerlidir. Başlıca farklar: en iyi model test RMSE'si yerine çapraz doğrulama (CV) RMSE'siyle seçilir; Random Forest en fazla 100 ağaçla sınırlıdır ve repodadır; değerlendirmeye naif tahminler, bootstrap güven aralıkları, ülke bazlı CV ve permütasyon önemi eklendi; uygulamanın varsayılan modeli Random Forest'tır.

**Tarih:** 17 Aralık 2026
**Ders:** Introduction to Machine Learning (İÜC Bilgisayar Mühendisliği, 2026-2027 Güz)
**Teslim:** 25 Aralık 2026, 14:00 (GitHub repo linki e-posta ile)

---

## 1. Amaç ve gerekçe

Dönem projesi gereği Kaggle'dan seçilen bir veri setiyle en az üç ML algoritması geliştirmek, hiperparametre optimizasyonu yapmak, modelleri karşılaştırmak ve en iyi modeli çalışan bir web uygulamasına dönüştürmek.

Proje aynı zamanda final sınavına hazırlıktır: sınav soruları projede kullanılan yöntemlerden gelecek. Bu yüzden her yöntem seçimi gerekçesiyle belgelenir ve derste işlenen algoritmalar (W5 regresyon, W6 karar ağacı, W7 KNN, W8 kümeleme) önceliklidir.

**Problem:** Denetimli regresyon. Hedef `yield_t_ha = hg/ha_yield / 10000` (t/ha). Girdiler: `Area`, `Item`, `Year`, `average_rain_fall_mm_per_year`, `pesticides_tonnes`, `avg_temp`. Motivasyon: gıda güvenliği ve verimin iklime duyarlılığı ("sıcaklık 1–2 °C artarsa verim nasıl etkilenir?").

**Neden zamansal ayrım:** Uygulamanın kullanımı "geçmişle eğit, ileriyi tahmin et"tir. Verim zamanla arttığı için aynı ülke-ürünün komşu yılları birbirine çok benzer; rastgele ayrım bu komşuları eğitim ve teste dağıtıp skoru şişirir. Bu yüzden birincil değerlendirme 1990–2009 eğitim / 2010–2013 test ayrımıyla yapılır, rastgele ayrım sadece karşılaştırma için raporlanır.

## 2. Veri seti

- **Kaynak:** [Crop Yield Prediction Dataset — Kaggle (patelris)](https://www.kaggle.com/datasets/patelris/crop-yield-prediction-dataset). Orijinal kaynak FAO ve Dünya Bankası. Lisans: World Bank Dataset Terms of Use.
- **Kullanılacak dosya:** `yield_df.csv`. Diğer 4 ham dosya (`pesticides.csv`, `rainfall.csv`, `temp.csv`, `yield.csv`) sadece doğrulama ve gerekirse yeniden birleştirme için kullanılır.
- **Boyut:** 28.242 satır × 8 kolon, 1990–2013 (2003 yok), 101 ülke, 10 ürün.
- **Kolonlar:** `Unnamed: 0` (index, atılacak), `Area` (ülke), `Item` (ürün), `Year`, `hg/ha_yield` (**hedef**), `average_rain_fall_mm_per_year`, `pesticides_tonnes`, `avg_temp`.

**İndirme:** Kaggle indirmeleri hesap ister. Kullanıcı ZIP'i Kaggle sayfasından kendisi indirip `data/raw/` klasörüne açar. Kaggle API kullanılacaksa API token'ı kullanıcı kendisi kurar; token repoya konmaz.

**Doğrulama sonuçları** (17 Aralık'ta planlanan kontroller; `src/data.py::data_checks` gerçek veride ölçtü, değerler `tests/test_data.py::test_real_dataset_matches_documented_facts` ile sabitlendi):

| Kontrol | Sonuç |
|---|---|
| Kolonlar | Beklenen 7 kolon + `Unnamed: 0` indeks; eksik kolon yok (`load_raw` eksikte hata verir) |
| Eksik değer | 0 |
| Birebir kopya | 2.310 satır |
| Tekrar eden (Area, Item, Year) | 12.802 satır, bir anahtar en çok 19 satır (sıcaklık şehir/istasyon bazlı birleştirilmiş) |
| Temizlik sonrası | 13.130 satır (eğitim 10.775, test 2.355) |
| Yıllar | 1990–2013, 2003 yok |
| Yağış ülke başına sabit mi? | Evet (uzun dönem ortalaması) |
| Pestisit ülke-yıl başına bütün ürünlerde aynı mı? | Evet (ülke toplamı, ürüne özel değil) |
| Türkiye var mı? | Evet: 6 ürün, 125 satır (sorgum sadece 2004–2013) |
| Sadece testte görülen ülke | Sudan (2012–2013) |

Türkiye bulunduğu için B planı (Türkiye senaryosunu kaldırmak) gerekmedi. Uygulama yine de Türkiye yoksa alfabetik ilk ülkeye düşer ve bunu notla gösterir (`app/utils.py::default_country`, `country_fallback_note`).

**Yapısal kısıtlar:** pestisit ülke toplamıdır; yağış yıllık değil sabittir; büyük ülkelerde sıcaklık birden çok istasyonun ortalamasıdır; veri 2013'te biter.

## 3. Hedefler, kapsam dışı olanlar, başarısızlık sayılacak durumlar

**Hedefler**
- Değerlendirme tablosundaki 7 kriterin her birini karşılayan, kanıtı repoda olan bir proje.
- Dürüst bir değerlendirme: zamana göre ayrılmış test setinde raporlanan metrikler.
- Streamlit ile çalışan, dört sayfalı bir web uygulaması.
- Öğrencinin her adımı anlatabileceği açıklıkta kod ve notlar.

**Kapsam dışı**
- Derin öğrenme, zaman serisi modelleri (ARIMA, LSTM).
- Yeni veri toplamak veya veri setini dış kaynaklarla zenginleştirmek.
- Kullanıcı hesabı, veritabanı, kimlik doğrulama.

**Başarısızlık sayılacak durumlar** (teknik olarak çalışsa bile)
- Sadece rastgele ayrımla R²≈0,98 raporlayıp ezber riskini tartışmamak.
- Öğrencinin açıklayamayacağı kadar karmaşık, "kara kutu" bir kod tabanı.
- 25 Aralık 14:00'e yetişmemek. Kapsam, takvime göre kısılır; takvim kapsama göre uzatılmaz.

## 4. Kısıtlar

- **Süre:** 8 gün (17–25 Aralık). Final sınavı da aynı gün.
- **Araçlar:** Python 3.x, pandas, numpy, scikit-learn, matplotlib/seaborn, joblib, Streamlit. Windows 11 üzerinde çalışmalı.
- **Ham veri** repoya konmaz (lisans ve boyut nedeniyle). README'de indirme talimatı olur.
- **Türetilmiş temiz tablo** (`data/processed/yield_clean.csv`, ≈ 0,8 MB) repoya eklendi: Streamlit Cloud'da ham veri olmadan uygulamanın açılabilmesi için. `data/processed/` altındaki diğer her şey `.gitignore`'da.
- **Teslim:** Kaynak kod, Kaggle linki, rapor ve README.md GitHub reposunda olmalı. E-postaya dosya eklenmez.

## 5. Yaklaşımlar

**Web teknolojisi**
| Seçenek | Artı | Eksi |
|---|---|---|
| **Streamlit (seçilen)** | 1–2 günde çok sayfalı uygulama, Python ile yazılır, ücretsiz yayınlanabilir (Streamlit Community Cloud) | Arayüz özelleştirmesi sınırlı |
| Flask + HTML | Backend/frontend ayrımı, daha fazla teknik konuşma malzemesi | 8 günde fazladan 1–2 gün ister |

Karar: **Streamlit.** Kullanıcı seçti, süreye en uygun olan bu.

**Değerlendirme stratejisi**
| Seçenek | Not |
|---|---|
| Sadece rastgele %80/%20 ayrım | Literatürde yaygın ama ezberi ödüllendirir (aynı ülke ve ürünün komşu yılları iki tarafta da olur) |
| **Zamansal ayrım: eğitim 1990–2009, test 2010–2013 (birincil)** | "Geleceği tahmin" senaryosuna uygun, dürüst metrik |
| İkisi birden | **Seçilen:** birincil metrik zamansal ayrımdan raporlanır, rastgele ayrım sonucu karşılaştırma ve tartışma için verilir |

## 6. Tasarım

### 6.1 Ön işleme
1. `Unnamed: 0` kolonunu at.
2. Tekrarlı satırlar: Tam tekrarları sil. Aynı (Area, Item, Year) için farklı sıcaklık değerleri varsa `avg_temp` ortalaması alınarak tek satıra indir. Karar ve öncesi/sonrası satır sayısı rapora yazılır.
3. Eksik değer kontrolü (beklenen: yok; varsa raporlanıp ele alınır).
4. Hedef: `yield_t_ha = hg/ha_yield / 10000`. Model, `log1p(yield_t_ha)` üzerinde eğitilir, tahminler `expm1` ile geri çevrilir. Metrikler t/ha cinsinden raporlanır.
5. Uç değerler: Ürün bazında IQR analizi yapılır. Gerçek tarım verisi olduğu için **silinmez**, log dönüşümü etkilerini azaltır. Bu karar gerekçesiyle rapora yazılır.
6. Öznitelikler:
   - Kategorik: `Area`, `Item` → `OneHotEncoder(handle_unknown="ignore")`
   - Sayısal: `Year`, yağış, pestisit (`log1p` uygulanır, çok çarpık), `avg_temp` → `StandardScaler`
   - **Bonus (W8):** Ülkeleri ortalama yağış ve sıcaklığa göre K-means ile kümele (k, dirsek yöntemi ve silüet skoru ile seçilir). `iklim_kumesi` öznitelik olarak eklenir. Etkisi ablation ile ölçülür (eklemeli ve eklemesiz sonuç). K-means sadece eğitim dönemi (1990–2009) verisiyle fit edilir.
7. Tüm adımlar `Pipeline` + `ColumnTransformer` içinde. Ölçekleyici ve encoder sadece eğitim verisine fit edilir.

### 6.2 Modeller
| Model | Ders | Rolü |
|---|---|---|
| Lineer Regresyon | W5 | Temel model |
| Polinom Regresyon + Ridge | W5 | Overfitting ve bias-variance tartışması. Polinom terimler sadece sayısal özniteliklere uygulanır |
| KNN Regresyon | W7 | Ölçeklemenin etkisi (ölçeklemeli ve ölçeklemesiz karşılaştırma) |
| Karar Ağacı Regresyonu | W6 | Yorumlanabilirlik, sığ bir ağacın görselleştirilmesi |
| Random Forest Regresyonu | W6'nın uzantısı | Ensemble, beklenen en iyi model |

### 6.3 Hiperparametre optimizasyonu
- **Yöntem:** Eğitim seti (1990–2009) yıla göre sıralanır ve yıl sınırına uyan 5 katlı zaman serisi CV'si (`YearTimeSeriesSplit`; benzersiz yıllar üzerinde `TimeSeriesSplit`) ile çapraz doğrulama yapılır. Her katta model geçmiş yıllarla eğitilip sonraki yıllarda doğrulanır, böylece ayarlama aşamasında da ezber sızıntısı olmaz (uygulayıcı kararı). Skor: `neg_root_mean_squared_error`. Küçük ızgaralar için `GridSearchCV`, Random Forest için `RandomizedSearchCV` (yaklaşık 30 deneme).
- **Izgaralar:**
  - Polinom + Ridge: `degree ∈ {1,2,3}`, `alpha ∈ {0.01, 0.1, 1, 10, 100}`
  - KNN: `n_neighbors ∈ 1..30`, `weights ∈ {uniform, distance}`, `p ∈ {1,2}`
  - Karar ağacı: `max_depth ∈ {3,5,8,12,16,20,None}`, `min_samples_split ∈ {2,5,10,20}`, `min_samples_leaf ∈ {1,2,5,10}`
  - Random Forest: `n_estimators ∈ [100,500]`, `max_depth ∈ {10,20,30,None}`, `max_features ∈ {sqrt, 0.5, 1.0}`, `min_samples_leaf ∈ {1,2,4}`
- **Doğrulama eğrileri:** KNN için k'ye göre, karar ağacı için derinliğe göre eğitim ve doğrulama hatası grafiği (overfitting/underfitting görselleştirmesi).
- Varsayılan ve optimize edilmiş parametrelerle sonuçlar yan yana raporlanır.

### 6.4 Değerlendirme
- **Metrikler:** R², MAE, RMSE (t/ha), eğitim süresi.
- **Grafikler:** Model karşılaştırma bar grafiği, tahmin vs. gerçek dağılım grafiği, residual grafiği, Random Forest ve karar ağacı için öznitelik önemleri.
- **Analizler:**
  - Rastgele ve zamansal ayrım farkı (ezber riskinin sayısal kanıtı)
  - Ürün bazında hata (hangi üründe model zorlanıyor)
  - Ağaç modellerinin ekstrapolasyon sınırı (eğitimde görülmeyen sıcaklık aralığı)
- **En iyi model:** Zamansal test setinde en düşük RMSE. `models/best_model.joblib` olarak kaydedilir. Uygulamada model seçimi için tüm optimize modeller de kaydedilir.

### 6.5 Web uygulaması (Streamlit, çok sayfalı)
1. **Tahmin:** Ülke (varsayılan Türkiye; yoksa alfabetik ilk ülke ve açıklama notu), ürün (seçilen ülkede verisi olanlar), yıl, yağış, sıcaklık ve pestisit girişi. Seçilen ülkenin son yılındaki değerler forma otomatik dolar. Çıktı: tahmini verim (t/ha), o ülke ve ürünün geçmiş ortalamasıyla karşılaştırma. Kullanıcı tahmin modelini açılır menüden seçer (varsayılan: en iyi model).
2. **İklim senaryosu:** Seçilen ülke ve ürün için sıcaklık −1 ile +3 °C arası değiştirildiğinde tahmini verim eğrisi. Ekstrapolasyon uyarısı gösterilir.
3. **Model karşılaştırma:** Metrik tablosu, grafikler, en iyi hiperparametreler.
4. **Veri keşfi:** Seçilen ülkenin ürün bazında verim trendi, dünya karşılaştırması.

Uygulama, modelleri ve özet metrikleri diskten (`models/`, `reports/metrics.json`) okur. Uygulama içinde eğitim yapılmaz.

### 6.6 Repo yapısı
```
crop-yield-ml/
├─ data/raw/              # .gitignore'da; README'de indirme talimatı
├─ data/processed/        # yield_clean.csv repoda (uygulama için); diğerleri .gitignore'da
├─ notebooks/
│  ├─ 01_eda.ipynb
│  └─ 02_modelleme.ipynb
├─ src/
│  ├─ data.py             # yükleme, temizleme
│  ├─ features.py         # pipeline, K-means iklim kümesi
│  ├─ train.py            # model eğitimi ve hiperparametre arama
│  └─ evaluate.py         # metrikler, grafikler
├─ models/                # .joblib dosyaları
├─ app/
│  ├─ utils.py            # yardımcılar (artifact yükleme, tahmin, senaryo, yedek ülke)
│  ├─ common.py           # sayfaların ortak Streamlit parçaları
│  ├─ style.py            # tema, CSS ve grafik stili
│  ├─ Tahmin.py           # Streamlit giriş sayfası
│  └─ pages/
│     ├─ 2_İklim_Senaryosu.py
│     ├─ 3_Model_Karşılaştırma.py
│     └─ 4_Veri_Keşfi.py
├─ tests/                 # pytest
├─ reports/
│  ├─ figures/
│  ├─ metrics.json
│  └─ rapor.md (+ PDF)
├─ docs/tasarim-dokumani.md
├─ CALISMA_NOTLARI.md     # sınav hazırlığı: her yöntemin neden/nasıl açıklaması
├─ README.md
└─ requirements.txt
```

### 6.7 Rapor taslağı (değerlendirme kriterleriyle eşleşen bölümler)
1. Giriş ve problem tanımı → *Problem tanımı (10)*
2. Veri seti ve keşifsel analiz → *Veri seti seçimi (10)*
3. Veri ön işleme → *Ön işleme (10)*
4. Yöntemler ve modeller → *Model geliştirme (20)*
5. Hiperparametre optimizasyonu → *(10)*
6. Sonuçlar ve karşılaştırma → *(15)*
7. Web uygulaması (ekran görüntüleri) → *(20)*
8. Kısıtlar, sonuç ve gelecek çalışmalar

## 7. Takvim
| Gün | İş |
|---|---|
| 17 Ara | Repo ve ortam kurulumu, veriyi indirme, doğrulama kontrolleri, EDA'ya başlama |
| 18 Ara | EDA'yı tamamlama, ön işleme ve pipeline |
| 19 Ara | 5 modelin temel sonuçları, K-means iklim kümesi |
| 20 Ara | Hiperparametre optimizasyonu, değerlendirme ve grafikler |
| 21 Ara | Streamlit: Tahmin ve Model karşılaştırma sayfaları |
| 22 Ara | Streamlit: Senaryo ve Veri keşfi sayfaları, (isteğe bağlı) yayınlama |
| 23 Ara | Rapor, README, CALISMA_NOTLARI |
| 24 Ara | Yedek gün, GitHub'a yükleme ve **e-posta ile teslim (hedef: 24 Aralık akşamı)**, sınav tekrarı |
| 25 Ara | Sadece sınav. Teslim son sınırı 14:00, ama sınav da aynı saatte olduğu için o güne iş bırakılmaz |

**Zaman kutusu:** Random Forest araması önce `--quick` modla süresi ölçülerek çalıştırılır. Tam arama 20 dakikayı aşacaksa deneme sayısı düşürülür. Tam eğitim 19 Aralık akşamı arka planda başlatılır, böylece 20 Aralık değerlendirmeye kalır. Streamlit Cloud'a yayınlama baştan isteğe bağlıdır.

## 8. Uygulayıcıya bırakılanlar (kendi kararım olarak işaretli)
- K-means için k değeri: dirsek yöntemi ve silüet skoruyla veriye bakarak seçilecek.
- Grafik stili ve Streamlit sayfa düzeninin ayrıntıları.
- Random Forest araması çok yavaş olursa deneme sayısı azaltılabilir.
- Streamlit Community Cloud'a yayınlama isteğe bağlıdır. Yetişmezse README'de yerel çalıştırma talimatı yeterli.

## 9. Netleşen konular
- **Ekip:** Proje tek kişi tarafından yapılacak. İş bölümü gerekmiyor.
- **GitHub reposu:** Kullanıcı kendi hesabında repoyu oluşturup kodu teslimden önce yükleyecek (public veya hocanın erişebileceği şekilde). O zamana kadar yerel git deposunda çalışılır.
