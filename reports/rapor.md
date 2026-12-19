# Tarımsal Ürün Verimi Tahmini: Proje Raporu

**Ders:** Makine Öğrenmesine Giriş (2026-27 Güz)
**Veri seti:** [Crop Yield Prediction Dataset (Kaggle)](https://www.kaggle.com/datasets/patelris/crop-yield-prediction-dataset)
**Kod:** `src/` (veri, öznitelik, eğitim, değerlendirme), `notebooks/` (analiz), `app/` (Streamlit)

---

> **Bölümlerin değerlendirme kriterleriyle eşleşmesi:** 1 → Problem tanımı (10) · 2 → Veri seti seçimi (10) · 3 → Veri ön işleme (10) · 4 → Model geliştirme (20) · 5 → Hiperparametre optimizasyonu (10) · 6 → Değerlendirme ve karşılaştırma (15) · 7 → Web uygulaması (20) · 8 + tüm proje → Teknik hakimiyet (15)

## 1. Giriş ve problem tanımı

**Motivasyon:** Gıda güvenliği, hangi ülkede hangi üründen ne kadar verim alınacağını önceden kestirebilmeye bağlıdır. İklim değişikliğiyle sıcaklık ortalamaları yükseldikçe "sıcaklık 1–2 °C artarsa verim nasıl etkilenir?" sorusu da önem kazanıyor. Bu proje, geçmiş verilerden verim tahmini yapan ve böyle bir senaryoyu deneyebilen bir araç geliştirmeyi amaçlar. Sınırlarını da açıkça ortaya koyar: model korelasyon öğrenir, nedensel bir iklim modeli değildir.

Tarımsal verim; iklim, tarım girdileri ve ülkenin tarımsal gelişmişliğine bağlıdır.

**Problem tanımı (denetimli regresyon):** Bir ülkede belirli bir ürünün belirli bir yıldaki **hektar başına verimi** tahmin edilir. Hedef sürekli bir sayı olduğu için problem bir **regresyon** problemidir.

| Rol | Kolon | Açıklama |
|---|---|---|
| Hedef (y) | `yield_t_ha` | `hg/ha_yield / 10.000` (hektogram/hektar → ton/hektar) |
| Girdi | `Area` | ülke (kategorik, 101 değer) |
| Girdi | `Item` | ürün (kategorik, 10 değer) |
| Girdi | `Year` | yıl (1990–2013) |
| Girdi | `average_rain_fall_mm_per_year` | yıllık ortalama yağış (mm) |
| Girdi | `pesticides_tonnes` | ülkenin toplam pestisit kullanımı (ton) |
| Girdi | `avg_temp` | ortalama sıcaklık (°C) |

**Kullanım senaryosu ve değerlendirme:** Geçmiş yıllarla eğitilmiş bir model *gelecek* yılların verimini tahmin eder. Bu yüzden birincil değerlendirme **zamansal ayrımla** yapıldı: modeller 1990–2009 verisiyle eğitildi ve 2010–2013 yıllarında test edildi. Sadece rastgele ayrım kullanılmamasının iki nedeni var:
1. Verim zamanla artıyor ve aynı ülke-ürünün komşu yılları birbirine çok benziyor. Rastgele ayrımda test yılının bir önceki ve bir sonraki yılı eğitimde kalır; model geleceği tahmin etmek yerine komşu yıllardan "ezberler".
2. Rastgele ayrım, uygulamanın gerçek kullanımını (geçmişle eğit, ileriyi tahmin et) temsil etmez.

Rastgele ayrım sonucu yine de karşılaştırma için raporlandı (bölüm 6): aradaki fark ezber etkisinin sayısal kanıtıdır.

**Kapsam:**
- Sadece Kaggle'daki `yield_df.csv` kullanıldı; dış kaynaklarla veri zenginleştirme yapılmadı.
- Derin öğrenme ve zaman serisi modelleri (ARIMA, LSTM) kapsam dışı; derste işlenen klasik ML yöntemleri kullanıldı.
- Web uygulamasında kullanıcı hesabı, veritabanı veya kimlik doğrulama yok; uygulama eğitilmiş modelleri diskten okur.

**Türkiye odağı:** Veride Türkiye var: 6 ürün, temizlik sonrası 125 satır. Mısır, patates, pirinç, soya ve buğday 23 yıl (1990–2013, 2003 hariç), sorgum 10 yıl (2004–2013). Uygulama varsayılan olarak Türkiye ile açılır. Veri değişir de Türkiye bulunmazsa uygulama hata vermez: alfabetik ilk ülkeyi açar ve bunu bir notla belirtir. Ürün listesi her zaman seçilen ülkede verisi olan ürünlerle sınırlıdır.

**Hedefler:**
1. En az üç algoritmayı (projede beş) aynı ön işleme hattıyla karşılaştırmak.
2. Hiperparametreleri zaman serisine uygun çapraz doğrulamayla optimize etmek.
3. Sonuçları yorumlamak: hangi model neden iyi, nerede yanılıyor?
4. Modeli tahmin ve "iklim senaryosu" sunan bir web uygulamasına bağlamak.

## 2. Veri seti ve keşifsel analiz

**Kaynak:** [Crop Yield Prediction Dataset (Kaggle, patelris)](https://www.kaggle.com/datasets/patelris/crop-yield-prediction-dataset). Kullanılan dosya `yield_df.csv`. Veri, FAO (verim, pestisit) ve Dünya Bankası (yağış, sıcaklık) verilerinin birleştirilmiş hâlidir. Kaggle sayfasında lisans **World Bank Dataset Terms of Use** olarak belirtiliyor; kaynaklar bu raporda ve README'de anılıyor.

**Verinin elde edilmesi:** Kaggle indirmesi hesap gerektirir. ZIP sayfadan elle indirilip `data/raw/` klasörüne açılır. Ham veri ve Kaggle API anahtarı repoya konmaz (`data/raw/` `.gitignore`'da). Repoda sadece uygulamanın bulutta çalışması için türetilmiş temiz tablo (`data/processed/yield_clean.csv`) bulunur.

**Ölçülen veri özellikleri** (`src/data.py::data_checks`, gerçek `yield_df.csv` üzerinde; aynı değerler `tests/test_data.py` içinde testle sabitlendi):

| Kontrol | Değer |
|---|---|
| Ham boyut | 28.242 satır × 8 kolon (ilk kolon `Unnamed: 0` indeks) |
| Beklenen kolonlar | Hepsi mevcut |
| Eksik değer | 0 |
| Birebir kopya satır | 2.310 |
| Tekrar eden *(ülke, ürün, yıl)* anahtarı (kopyalar silindikten sonra) | 12.802 satır; bir anahtar en çok 19 satır |
| Temizlik sonrası | 13.130 satır (eğitim 10.775, test 2.355) |
| Yıllar | 1990–2013, **2003 yok** |
| Ülke / ürün | 101 / 10 |
| Yağış ülke başına yıllar boyu sabit mi? | Evet |
| Pestisit aynı ülke-yılda bütün ürünlerde aynı mı? | Evet |
| Türkiye var mı? | Evet: 6 ürün (mısır, patates, pirinç, sorgum, soya, buğday) |
| Sadece test yıllarında görülen ülke | Sudan (2012–2013) |
| Hedef aralığı | 0,005–50,14 t/ha |

**Önemli veri bulguları:**
- **Kopya satırlar:** 2.310 satır birebir kopya. Ayrıca 12.802 satır aynı *(ülke, ürün, yıl)* anahtarını tekrar ediyor. Bunlar aynı kayıt, sadece sıcaklık farklı: veri seti hazırlanırken sıcaklık istasyon/şehir bazında birleştirilmiş. 26 büyük ülkede (Hindistan, Brezilya, Meksika, Türkiye…) bir anahtar 19 satıra kadar çıkıyor; aynı anahtardaki sıcaklıklar arasındaki fark ortanca 4,5 °C, en fazla 10,6 °C.
- **Yağış ülke başına sabit:** Her ülkenin bütün yıllarında aynı değer var, yani yıllık bir ölçüm değil, uzun dönem ortalaması.
- **Pestisit ürüne özel değil:** Aynı ülke ve yıl için bütün ürünlerde aynı; ülkenin toplam kullanımı.
- **Sudan eğitimde yok:** Sadece 2012–2013'te bulunduğu için modeller bu ülkeyi eğitimde hiç görmedi. One-hot kodlayıcı bilinmeyen ülkeyi yok sayar (`handle_unknown="ignore"`); tahmin ürün, iklim kümesi ve sayısal girdilerden gelir.

**Keşifsel analiz (`notebooks/01_eda.ipynb`):**

| | |
|---|---|
| ![Hedef dağılımı](figures/eda_target_dist.png) | ![Ürün bazında verim](figures/eda_item_box.png) |

- **Hedefin dağılımı sağa çarpık** (çarpıklık 2,08). Log dönüşümünden sonra 0,36'ya iniyor, bu yüzden model log ölçekte eğitildi.
- **Ürünler arasında ölçek farkı çok büyük.** Patates, kasava ve tatlı patates gibi yumru ürünlerin verimi tahıllardan kat kat yüksek. IQR yöntemiyle 403 "aykırı" satır bulundu. Bunlar gerçek yüksek verimli ürünler olduğu için **silinmedi**.

| | |
|---|---|
| ![Korelasyon](figures/eda_corr.png) | ![Sıcaklık ve verim](figures/eda_temp_vs_yield.png) |

- **Tekil korelasyonlar zayıf:** sıcaklık ile verim −0,14, log-pestisit ile log-verim +0,22. Doğrusal tek değişkenli bir ilişki yok; verim, ülke ve ürün etkileşimiyle belirleniyor.

| | |
|---|---|
| ![Dünya trendi](figures/eda_trend_world.png) | ![Türkiye trendi](figures/eda_trend_turkey.png) |

- **Verim zamanla artıyor.** Dünya ortalaması 1990'da 6,19 t/ha, 2013'te 8,34 t/ha.
- **Türkiye'de artış daha belirgin:**
  - mısır: 4,08 → 8,95 t/ha
  - patates: 22,4 → 31,5 t/ha
  - pirinç: 4,96 → 8,14 t/ha

**İklim kümeleri (K-means):** Ülkeler ortalama yağış ve sıcaklıklarına göre kümelendi. k, dirsek yöntemi ve silüet skoruyla seçildi. Dirsek eğrisindeki büyük düşüş k = 2→3→4 arasında, sonrası yataylaşıyor. Silüet skorları k = 3, 4, 6 ve 7'de birbirine çok yakın (0,457–0,461; en yüksek k = 6). Farklar ihmal edilebilir olduğu için dirseğe uyan ve yorumlanabilir dört iklim tipi veren **k = 4** seçildi. Kümeler eğitim dönemindeki 100 ülkenin ortalamalarıyla oluşturuldu.

| Küme | Ortalama sıcaklık | Ortalama yağış | Ülke sayısı |
|---|---|---|---|
| K0: Ilıman (Türkiye dahil) | 9,5 °C | 778 mm | 35 |
| K1: Sıcak-nemli | 22,3 °C | 1.434 mm | 27 |
| K2: Tropikal-yağışlı | 25,7 °C | 2.497 mm | 12 |
| K3: Sıcak-kurak | 22,1 °C | 373 mm | 26 |

| | |
|---|---|
| ![k seçimi](figures/eda_kmeans_k.png) | ![İklim kümeleri](figures/eda_climate_clusters.png) |

## 3. Veri ön işleme

Bütün adımlar bir scikit-learn `Pipeline` içinde. Böylece **sadece eğitim verisiyle fit edilir** ve veri sızıntısı olmaz.

1. **Temizlik** (`src/data.py`):
   - `Unnamed: 0` indeks kolonu atıldı.
   - Birebir kopyalar silindi.
   - Aynı *(ülke, ürün, yıl)* anahtarına sahip satırlar tek satıra indirildi. Sıcaklığın ortalaması alındı; diğer kolonlar zaten aynıydı.
   - Hedef t/ha birimine çevrildi.
2. **Zamansal ayrım:**
   - Eğitim: ≤ 2009 (10.775 satır)
   - Test: 2010–2013 (2.355 satır)
3. **İklim kümesi özniteliği:**
   - `ClimateClusterer`, eğitim verisindeki ülke ortalamalarıyla K-means (k = 4) fit eder ve her satıra `iklim_kumesi` ekler.
   - Eğitimde görülmemiş bir ülkede küme, o ülkenin kendi yağış ve sıcaklık değerinden tahmin edilir.
4. **Kategorik kolonlar:** `Area`, `Item` ve `iklim_kumesi` one-hot kodlandı (`handle_unknown="ignore"`).
5. **Sayısal kolonlar:**
   - Pestisit ve yağışa `log1p` uygulandı (çarpıklığı azaltmak için).
   - Ardından `StandardScaler` uygulandı; KNN gibi mesafe tabanlı yöntemler için şart.
   - Polinom modelde bu adımlara `PolynomialFeatures` eklendi.
6. **Hedef dönüşümü:** `TransformedTargetRegressor` ile model `log1p(verim)` üzerinde eğitilir, tahmin `expm1` ile t/ha'ya geri çevrilir.

## 4. Yöntemler ve modeller

Beş model aynı ön işleme hattını kullanır (`src/train.py`):

| Model | Neden seçildi | Ders konusu |
|---|---|---|
| Lineer Regresyon | Temel model (baseline), yorumlanabilir | W5 |
| Polinom Regresyon + Ridge | Doğrusal olmayan ilişki, düzenlileştirme ile overfitting kontrolü | W5 |
| KNN Regresyon | Örnek tabanlı, "benzer ülke-ürün-yıl" mantığı | W7 |
| Karar Ağacı | Etkileşimleri yakalar, kurallarla okunabilir | W6 |
| Random Forest | Ağaçların topluluğu (bagging), variance'ı düşürür | W6 |

Ek olarak **K-means** (W8) iklim kümesi özniteliği üretmek için kullanıldı (Bölüm 3).

## 5. Hiperparametre optimizasyonu

- **Çapraz doğrulama:** `TimeSeriesSplit(n_splits=5)`. Veri yıla göre sıralı olduğu için her katta doğrulama satırları, eğitim satırlarından sonraki yıllardan gelir; bu, gelecek yılları tahmin etme senaryosunu taklit eder. Rastgele K-fold, geleceği geçmişe karıştırırdı. **Not:** `TimeSeriesSplit` satır sayısına göre böldüğü için kat sınırındaki bir yılın satırlarının bir kısmı eğitimde, bir kısmı doğrulamada kalabiliyor. Bu, CV skorlarını biraz iyimser yapar (KNN: CV 1,70 ve test 2,16), ama test sonuçlarını etkilemez.
- **Skor:** negatif RMSE.
- **Arama yöntemi:**
  - Küçük ızgaralarda `GridSearchCV` kullanıldı.
  - Random Forest'ta 324 kombinasyon olduğu için `RandomizedSearchCV` kullanıldı (30 deneme).

| Model | Arama uzayı | Seçilen | CV RMSE |
|---|---|---|---|
| Lineer | `fit_intercept` | True | 3,506 |
| Polinom + Ridge | derece {1, 2, 3} × α {0,01 … 100} | derece 2, α = 0,01 | 3,464 |
| KNN | k 1–30 × ağırlık {uniform, distance} × p {1, 2} (120 kombinasyon) | k = 2, distance, p = 1 (Manhattan) | **1,698** |
| Karar Ağacı | max_depth {3 … 20, None} × min_samples_split × min_samples_leaf (112 kombinasyon) | depth 20, split 2, leaf 1 | 2,301 |
| Random Forest | n_estimators 100–500 × max_depth × max_features × min_samples_leaf (324 kombinasyon, 30 deneme) | 350 ağaç, depth None, max_features 1,0, leaf 1 | 1,967 |

**Doğrulama eğrileri (bias-variance):**

| | |
|---|---|
| ![KNN k eğrisi](figures/val_knn_k.png) | ![Ağaç derinlik eğrisi](figures/val_tree_depth.png) |

- **KNN:**
  - k = 1'de eğitim hatası 0; model eğitim verisini ezberliyor (yüksek variance).
  - k büyüdükçe iki hata da artıyor; tahmin aşırı düzleşiyor (yüksek bias).
- **Karar ağacı:**
  - Sığ ağaçta iki hata da yüksek (underfitting).
  - Derinlik ≈ 16'dan sonra doğrulama hatası 2,3 civarında sabitleniyor, eğitim hatası sıfıra iniyor. İki hata arasındaki açılan boşluk overfitting'i gösteriyor.

**Optimizasyonun test etkisi (RMSE, t/ha):**

| Model | Varsayılan | Optimize | Değişim |
|---|---|---|---|
| KNN | 2,329 | 2,162 | **%7,1 daha iyi** |
| Random Forest | 2,341 | 2,335 | %0,3 daha iyi |
| Karar Ağacı | 2,490 | 2,585 | %3,8 daha kötü |
| Polinom + Ridge | 4,237 | 4,235 | ≈ 0 |
| Lineer | 4,267 | 4,267 | 0 |

**Karar ağacında optimize model neden testte daha kötü?** Çapraz doğrulama 1990–2009 içindeki doğrulama katlarında en iyi derinliği seçer. Test dönemi (2010–2013) ise farklı bir dönem. Hiperparametre araması beklenen hatayı düşürür, ama belirli bir test döneminde garanti vermez. Fark küçük ve iki sonuç da raporlandı.

## 6. Sonuçlar ve karşılaştırma

**Test seti (2010–2013, 2.355 satır), optimize modeller:**

| Model | R² | MAE (t/ha) | RMSE (t/ha) | Eğitim süresi (sn) |
|---|---|---|---|---|
| **KNN** | **0,939** | **1,030** | **2,162** | 0,1 |
| Random Forest | 0,929 | 1,184 | 2,335 | 5,8 |
| Karar Ağacı | 0,913 | 1,303 | 2,585 | 0,3 |
| Polinom + Ridge | 0,765 | 2,551 | 4,235 | 0,2 |
| Lineer | 0,762 | 2,554 | 4,267 | 0,2 |

![Model karşılaştırma](figures/model_comparison.png)

**Yorum:**
- **KNN, Random Forest ve Karar Ağacı** yerel yapıyı yakalıyor: "aynı ülke-ürünün benzer koşullardaki verimi". R² değerleri 0,91–0,94.
- **Doğrusal modeller** etkileri toplamsal varsaydığı için ülke × ürün etkileşimini yakalayamıyor (R² ≈ 0,76).

| | |
|---|---|
| ![Tahmin ve gerçek](figures/pred_vs_actual.png) | ![Hatalar](figures/residuals.png) |

**Hata analizi:**
- **Değişen varyans (huni şekli):** Hata verimle birlikte büyüyor; yüksek verimli yumru ürünlerde mutlak hata doğal olarak daha büyük.
- **Ürün bazında RMSE:**
  - en kötü: plantain 3,96, tatlı patates 3,27, patates 3,17
  - en iyi: buğday 0,52, soya 0,41
- **Göreli hatalar birbirine yakın:** RMSE / ortalama verim oranı patateste ve buğdayda ≈ %15.
- **Sistematik eksik tahmin:** Ortalama hata (gerçek − tahmin) yıl ilerledikçe büyüyor: 2010'da +0,03, 2011'de +0,26, 2012'de +0,27, 2013'te +0,47 t/ha. Verim her yıl artıyor ama KNN ve ağaçlar eğitimde görmedikleri seviyeye çıkamıyor.

**Rastgele ve zamansal ayrım:**

| Model | R² (rastgele) | R² (zamansal) | RMSE (rastgele) | RMSE (zamansal) |
|---|---|---|---|---|
| KNN | 0,975 | 0,939 | 1,268 | 2,162 |
| Random Forest | 0,968 | 0,929 | 1,429 | 2,335 |
| Karar Ağacı | 0,952 | 0,913 | 1,770 | 2,585 |
| Lineer | 0,812 | 0,762 | 3,489 | 4,267 |

Rastgele ayrımda bir ülke-ürünün komşu yılları hem eğitimde hem testte olabiliyor. Bu yüzden hata olduğundan düşük görünüyor: KNN ve Random Forest'ta ≈ %40, karar ağacında %32, lineer modelde %18. Bu projede bütün sonuçlar dürüst olan zamansal ayrımla raporlandı.

**Ablation çalışmaları:**
- **Ölçekleme:** KNN ölçeklemesiz çalıştırılınca RMSE 2,162'den 2,418'e çıkıyor (%12 kötüleşme).
- **İklim kümesi:** Kümeli ve kümesiz modeller neredeyse aynı (KNN 2,162 ve 2,155; Random Forest 2,335 ve 2,350). Model `Area` kolonu ile ülkeyi zaten tanıdığı için küme bilgisi gereksiz kalıyor. Küme, eğitimde görülmemiş bir ülke için anlamlı olurdu; bu yüzden zararsız bir yedek bilgi olarak modelde tutuldu.

**Yorumlanabilirlik:**

| | |
|---|---|
| ![Öznitelik önemi](figures/feature_importance.png) | ![Sığ ağaç](figures/tree_depth3.png) |

- **Random Forest öznitelik önemi:**
  - En belirleyici bilgi **ürün tipi**: patates tek başına ≈ %32.
  - Sonra **pestisit** (≈ %10). Büyük olasılıkla ülkenin tarımsal gelişmişliğini temsil eden bir vekil değişken.
  - Ardından **sıcaklık** ve **yağış**.
- **Derinlik 3'lük ağaç** aynı hikâyeyi kurallarla anlatıyor: "Patates mi?", "Tatlı patates mi?", "Kasava mı?", ardından pestisit, yağış ve sıcaklık eşikleri.

**Türkiye sonuçları (test, 24 satır):**

| Model | R² | RMSE (t/ha) |
|---|---|---|
| KNN | 0,974 | 1,56 |
| Karar Ağacı | 0,965 | 1,83 |
| Random Forest | 0,953 | 2,12 |
| Lineer | 0,850 | 3,77 |

- **Türkiye/Buğday 2013:** gerçek 2,85 t/ha; tahminler KNN 2,46, RF 2,26.
- **Türkiye/Mısır 2013:** gerçek 8,95 t/ha (bir önceki yıla göre +%21 sıçrama); tahminler KNN 7,19, RF 6,06.
- İki örnekte de trend hatası açıkça görülüyor.

**Ekstrapolasyon (iklim senaryosu):**

![Ekstrapolasyon](figures/extrapolation.png)

Türkiye/Buğday için sıcaklık 0–45 °C arasında değiştirildi, diğer girişler sabit tutuldu:
- **Lineer model:** düz bir eğim veriyor.
- **Polinom model:** eğitim aralığının dışında parabol gibi hızla düşüyor.
- **Ağaç modelleri:** aralık dışında **sabit** kalıyor.
- **KNN:** neredeyse tamamen **düz** (mesafe ağırlığı yüzünden 2,47'den 2,46'ya iniyor). En yakın 2 komşu her zaman Türkiye/Buğday'ın kendi geçmiş kayıtları; sıcaklık değişince bu kayıtların hepsine aynı mesafe eklendiği için komşular değişmiyor.

Yani KNN'in test başarısı büyük ölçüde "bu ülke-ürünün son yıllardaki verimi" bilgisinden geliyor; iklim girişlerini neredeyse yok sayıyor. Bu bulgu uygulamaya yansıtıldı: iklim senaryosu sayfası varsayılan olarak iklime duyarlı Random Forest modelini (dosyası yoksa Karar Ağacı'nı) kullanıyor.

## 7. Web uygulaması

Uygulama Streamlit ile yazıldı. Çalıştırmak için: `streamlit run app/Tahmin.py`.

- Uygulama içinde eğitim yapılmaz; kayıtlı modeller (`models/*.joblib`) ve `reports/metrics.json` yüklenir.
- Veri ve modeller önbelleğe alınır.
- Dosya eksikse sayfa çökmez, ne yapılması gerektiğini açıklayan bir hata mesajı gösterir.

| Sayfa | İçerik |
|---|---|
| **Tahmin** | Ülke ve ürün seçilince form verideki son yılın değerleriyle dolar. Kullanıcı model seçer (en iyi model ⭐ ile işaretli) ve tahmini, geçmiş ortalamayı, son gerçek değeri ve geçmiş verim grafiğini görür. Eğitim aralığı dışındaki girişlerde uyarı çıkar. |
| **İklim Senaryosu** | Sıcaklık −3 ile +5 °C arasında değiştirilir, tahmini verim eğrisi çizilir. Varsayılan model Random Forest (dosyası yoksa Karar Ağacı). |
| **Model Karşılaştırma** | Metrik tablosu, en iyi parametreler, rastgele ve zamansal ayrım karşılaştırması, ürün bazında hata ve analiz grafikleri. |
| **Veri Keşfi** | Ülke bazında ürün trendleri, dünya ortalamasıyla karşılaştırma, iklim ve pestisit grafikleri, ham veri. |

| | |
|---|---|
| ![Tahmin sayfası](figures/app_tahmin.png) | ![İklim senaryosu](figures/app_iklim_senaryosu.png) |
| ![Model karşılaştırma](figures/app_model_karsilastirma.png) | ![Veri keşfi](figures/app_veri_kesfi.png) |

İlk ekran görüntüsünde Türkiye/Buğday için 40 °C girildi. Sıcaklık eğitim aralığının (1,9–30,3 °C) dışında olduğu için uygulama uyarı veriyor.

**Yazılım kalitesi:**
- 46 otomatik test (`pytest`): veri temizliği, öznitelikler, modeller, değerlendirme, uygulama yardımcı fonksiyonları ve 4 sayfanın smoke testi.
- Kod, test önce yazılarak (TDD) geliştirildi.

## 8. Kısıtlar, sonuç ve gelecek çalışmalar

**Kısıtlar:**
- **Yağış ülke başına sabit.** Yıllık yağış değişimi modellenemiyor; yağış aslında "ülke" bilgisinin bir parçası.
- **Pestisit ülke toplamı.** Ürüne özel değil ve ülkenin büyüklüğüyle karışık.
- **Sıcaklık birleştirme etkisi.** Büyük ülkelerde birden çok istasyonun sıcaklığı ortalandı (aynı kayıtta fark ortanca 4,5 °C). Ülke ortalaması, ürünün gerçekten yetiştiği bölgenin iklimini temsil etmeyebilir.
- **Veri 2013'te bitiyor; 2003 yılı eksik.** 2013 sonrası her tahmin ekstrapolasyondur.
- **Eğitimde görülmeyen ülke:** Sudan sadece test yıllarında var; bu ülkedeki hata, modelin yeni bir ülkeye genelleme gücünü gösterir.
- **Kaynak ve lisans:** Veri FAO ve Dünya Bankası kaynaklı Kaggle derlemesidir (World Bank Dataset Terms of Use). Ham veri repoya konmadı.
- **Ekstrapolasyon sınırı:** Ağaç ve KNN modelleri eğitim aralığı dışında tahmin üretemiyor (sabit veya düz). Artan verim trendini geleceğe taşıyamıyor; tahmin ufku uzadıkça eksik tahmin büyüyor.
- **Korelasyon, nedensellik değil:** İklim senaryosu bir iklim modeli değil, veride öğrenilmiş ilişkilerin bir yansıması.
- **Model boyutu:** Random Forest model dosyası (≈ 92 MB) GitHub sınırları nedeniyle repoya eklenmedi; `python -m src.train` ile yeniden üretilir. Uygulama bu dosya olmadan da çalışır.

**Sonuç:**
- Zamansal testte en iyi model **optimize KNN** oldu (R² 0,939, RMSE 2,16 t/ha). En iyi model test RMSE'sine göre seçildi; çapraz doğrulama sıralaması da aynı sonucu veriyor (KNN CV RMSE 1,70, en düşük).
- Random Forest çok yakın (R² 0,929) ve iklim girişlerine tepki verdiği için senaryo analizinde daha kullanışlı.
- Doğrusal modeller, ülke × ürün etkileşimini yakalayamadığı için belirgin şekilde geride.
- Rastgele ayrımın skorları iyimser gösterdiği (KNN ve RF'de hata ≈ %40 daha düşük) ve KNN'in iklim girdilerine duyarsız olduğu, projenin en öğretici iki bulgusu.

**Gelecek çalışmalar:**
1. Yıllık yağış ve ürüne özel gübre/pestisit verisi eklemek.
2. Önceki yılın verimini (lag) öznitelik olarak kullanmak.
3. Trendi doğrusal bir modelle, kalan farkları (artıkları) ağaçlarla öğrenen hibrit bir model denemek.
4. Eğitimde görülmemiş ülkeler için ayrı bir test ("leave-country-out") yaparak iklim kümesi özniteliğinin katkısını ölçmek.
