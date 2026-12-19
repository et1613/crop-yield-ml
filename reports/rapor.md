# Tarımsal Ürün Verimi Tahmini: Proje Raporu

- **Ders:** Makine Öğrenmesine Giriş, İstanbul Üniversitesi-Cerrahpaşa Bilgisayar Mühendisliği (2026-27 Güz)
- **Öğretim üyesi:** Doç. Dr. M. Erdem İsenkul
- **Hazırlayan:** [Ad Soyad] ([Öğrenci No])
- **Tarih:** Aralık 2026
- **Veri seti:** [Crop Yield Prediction Dataset (Kaggle)](https://www.kaggle.com/datasets/patelris/crop-yield-prediction-dataset)
- **Kod:** `src/` (veri, öznitelik, eğitim, değerlendirme), `notebooks/` (analiz), `app/` (Streamlit), `tests/` (pytest)

**Özet:** 101 ülke ve 10 ürünün 1990–2013 verimi (FAO ve Dünya Bankası kaynaklı Kaggle verisi), ülke, ürün, yıl, yağış, pestisit ve sıcaklıktan tahmin edildi. Sızıntısız bir scikit-learn hattıyla beş model (Lineer, Polinom + Ridge, KNN, Karar Ağacı, Random Forest) yıl sınırına uyan zaman serisi çapraz doğrulamasıyla optimize edildi ve hiç görmedikleri 2010–2013 yıllarında test edildi. Çapraz doğrulamaya göre seçilen KNN testte R² 0,939, RMSE 2,16 t/ha verdi. Ancak her ülke-ürünün son verimini aynen tekrarlayan naif bir tahmin de aynı düzeyde (RMSE 2,05; fark istatistiksel olarak anlamlı değil): bilinen ülkelerde kısa vadeli verimi büyük ölçüde geçmiş verim açıklıyor. Hiç görülmemiş ülkelerde ise Random Forest en iyi model (R² 0,63), KNN naif ürün ortalamasından da kötü (0,40). Random Forest girdilere de tepki verdiği için Streamlit uygulamasının tahmin ve iklim senaryosu sayfalarında varsayılan modeldir.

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
5. Sonuçları naif bir tahminle, güven aralıklarıyla ve hiç görülmemiş ülkelerle sınamak (Bölüm 6).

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

Temizlik `src/data.py` içinde, öznitelik dönüşümleri bir scikit-learn `Pipeline` içinde yapılır. Pipeline her seferinde **sadece eğitim verisine (çapraz doğrulamada sadece eğitim katına) fit edilir**; böylece test yıllarının bilgisi hiçbir dönüşüme sızmaz.

**1. Temizlik** (`clean`, sayılar `cleaning_summary` ile ölçüldü):

| Adım | Kalan satır |
|---|---|
| Ham veri | 28.242 |
| Eksik değerli satırlar çıkarıldı | 28.242 (eksik değer yok) |
| Birebir kopyalar silindi | 25.932 (−2.310) |
| Aynı *(ülke, ürün, yıl)* satırları birleştirildi | **13.130** (−12.802; 3.690 anahtar birleşti) |

- `Unnamed: 0` indeks kolonu varsa atılır; yoksa hata vermez.
- Beklenen kolonlarda eksik değeri olan satır açıkça çıkarılır. Gerçek veride hiç yok, ama bu kural eksik bir hedefin sessizce eğitime girmesini engeller (önceki sürümde `groupby(...).first()` böyle bir satırı NaN hedefle tutuyordu).
- Birleştirmede `avg_temp` ortalaması alınır. Verim, yağış ve pestisitin grup içinde aynı olduğu doğrulandı (gerçek veride 0 tutarsızlık). Farklı olsaydı kod sessizce birini seçmek yerine hata verir.
- **Kopyaları önce silmenin etkisi:** Birebir kopyalar silinmeden ortalama alınsaydı 1.109 anahtarın sıcaklığı farklı çıkardı (ortalama fark 0,03 °C, en fazla 0,81 °C). Birebir aynı satırın aynı ölçüm olduğu varsayıldı; etki ihmal edilebilir.
- Hedef: `yield_t_ha = hg/ha_yield / 10.000`.

**2. Ayrım:**
- **Zamansal (birincil):** eğitim `Year ≤ 2009` (10.775 satır), test `Year ≥ 2010` (2.355 satır). Aynı *(ülke, ürün, yıl)* iki tarafta birden bulunmaz (testle doğrulandı).
- **Rastgele (karşılaştırma):** %80/%20, `random_state = 42`.

**3. İklim kümesi özniteliği (`ClimateClusterer`):**
- Fit edildiği veride (eğitim) her ülkenin ortalama yağış ve sıcaklığını alır, bunları `StandardScaler` ile ölçekler ve K-means (k = 4) ile kümeler. Ölçekleyici ve küme merkezleri sadece eğitim ülkelerinden öğrenilir. k seçimi (dirsek + silüet) Bölüm 2'de.
- Eğitimde görülmemiş bir ülke (testte Sudan) için küme, **o satırın kendi** yağış ve sıcaklık değerine en yakın merkezden atanır. Hedefe ve diğer test satırlarına bakılmaz (testle doğrulandı).

**4. Kategorik kolonlar:** `Area`, `Item` ve `iklim_kumesi` one-hot kodlandı. `handle_unknown="ignore"` sayesinde eğitimde olmayan bir ülke tüm sıfırlarla kodlanır, hata vermez.

**5. Sayısal kolonlar:**
- Pestisite ve yağışa `log1p` uygulandı. Bu dönüşüm durumsuzdur (veriden bir şey öğrenmez), bu yüzden sızıntı riski yoktur. Yağış ülke başına sabit olduğu için aslında ülkenin bir özelliğidir; log dönüşümü yine de ülkeler arası çok geniş aralığı (51–3.240 mm) sıkıştırarak KNN mesafesinde tek bir kolonun baskın olmasını önler.
- Ardından `StandardScaler` uygulandı; KNN gibi mesafe tabanlı yöntemler için şart. Ölçeklemesiz KNN (`scale=False`) sadece karşılaştırma için eğitildi (ablation, Bölüm 6).
- Polinom modelde bu adımlara `PolynomialFeatures(degree=2)` eklendi. Genişleme **sadece 4 sayısal kolona** uygulanır (4 → 14 kolon); one-hot kolonlar çarpılmaz.

**6. Hedef dönüşümü:** `TransformedTargetRegressor` ile model `log1p(verim)` üzerinde eğitilir, tahmin `expm1` ile t/ha'ya geri çevrilir. Metrikler t/ha cinsinden. `expm1` sonucu teorik olarak −1 ile 0 arasında çıkabileceği için uygulama tahmini 0'da kırpar (test setinde hiçbir model negatif tahmin üretmedi).

**7. Uç değerler:** Ürün bazında IQR yöntemiyle 403 satır uç değer çıktı (Bölüm 2). Bunlar ölçüm hatası değil, gerçek yüksek verimler olduğu için silinmedi; log hedef dönüşümü etkilerini azaltıyor.

## 4. Yöntemler ve modeller

Beş model aynı ön işleme hattını ve aynı hedef dönüşümünü kullanır (`src/train.py::make_pipeline`). Derin öğrenme ve zaman serisi modelleri (ARIMA, LSTM) kapsam dışıdır; sadece scikit-learn kullanıldı.

| Kod adı | Model | Ne öğrenir | Projedeki rolü | Ders |
|---|---|---|---|---|
| `linear` | Lineer Regresyon | Öznitelikler için toplamsal katsayılar | Temel model (baseline), yorumlanabilir | W5 |
| `poly_ridge` | Polinom + Ridge | Sayısal özniteliklerin kare ve çarpım terimleri, L2 cezası | Bias-variance ve düzenlileştirme tartışması | W5 |
| `knn` | KNN Regresyon | Model öğrenmez; en yakın k kaydın ortalaması | Örnek tabanlı öğrenme, ölçeklemenin etkisi | W7 |
| `tree` | Karar Ağacı | Eşik kurallarından oluşan ağaç | Etkileşimleri yakalar, kurallarla okunabilir | W6 |
| `random_forest` | Random Forest | Bootstrap örneklerle eğitilmiş ağaçların ortalaması | Topluluk (bagging), variance'ı düşürür | W6 uzantısı |

**Ortak yapı:** `TransformedTargetRegressor( Pipeline[ prep → model ] )`
- `prep`: iklim kümesi (`ClimateClusterer`) + `ColumnTransformer` (one-hot; `log1p` → `StandardScaler`). Pipeline'ın içinde olduğu için her fit'te, çapraz doğrulama katları dahil, sadece eğitim verisiyle öğrenir.
- Hedef `log1p(verim)` ile eğitilir, tahmin `expm1` ile t/ha'ya geri çevrilir. Uygulama tahmini ayrıca 0'da kırpar; test setinde hiçbir model negatif tahmin üretmedi.
- Rastgelelik içeren her parça `random_state = 42` ile sabit: karar ağacı, Random Forest ve K-means.

**Modele özgü ayrıntılar:**
- **Polinom + Ridge:** `PolynomialFeatures` sadece 4 sayısal kolona uygulanır (derece 2'de 14 kolon). One-hot kolonlara uygulansaydı ülke × ürün çarpımlarından yüzlerce seyrek kolon çıkardı. Bu yüzden model ülke-ürün etkileşimini yakalayamaz; sonuçlardaki zayıflığın nedeni budur (Bölüm 6).
- **KNN:** Mesafe tabanlı olduğu için ölçeklemeye duyarlı. Aynı model ölçeklemesiz (`scale=False`) de eğitildi: test RMSE 2,162'den 2,418'e çıktı (%12 kötü).
- **Karar ağacı:** Ayrıca derinliği 3 ile sınırlı bir ağaç çizildi (Bölüm 6, öznitelik önemi). Amaç tahmin değil, modelin kurallarını göstermek.
- **Random Forest:** Ağaç sayısı en fazla 100 ile sınırlandı (dağıtım bütçesi, Bölüm 5). Seçilen model 100 ağaçlı; dosyası ≈ 27 MB ve repoda.

**Varsayılan ve optimize sürümler:** Her model iki kez eğitildi. Varsayılan sürüm scikit-learn'ün varsayılan ayarlarını kullanır (polinom modelde derece 2 ve α = 1). Optimize sürüm Bölüm 5'teki aramanın seçtiği ayarlarla eğitilir. İkisi de raporlandı (Bölüm 5 ve 6).

**Kayıtlı dosyalar:** `python -m src.train` optimize modelleri `models/<kod adı>.joblib` olarak, CV RMSE'si en düşük olanı ayrıca `models/best_model.joblib` olarak kaydeder. Uygulama ve değerlendirme kodu bu dosyaları okur. Testler, kayıtlı dosyaların koddaki tanımla aynı yapıda olduğunu ve diske yazıp geri okumanın tahminleri değiştirmediğini doğrular.

Ek olarak **K-means** (W8) iklim kümesi özniteliği üretmek için kullanıldı (Bölüm 3).

## 5. Hiperparametre optimizasyonu

- **Çapraz doğrulama:** yıl sınırına uyan 5 katlı zaman serisi CV'si (`YearTimeSeriesSplit`). Eğitimdeki 19 yıl sıraya konur ve `TimeSeriesSplit` mantığıyla bölünür: her katta model geçmiş yıllarla eğitilir, sonraki 3 yılda doğrulanır. Rastgele K-fold geleceği geçmişe karıştırırdı. **Düzeltme:** İlk sürümde sklearn'ün `TimeSeriesSplit`'i doğrudan satırlara uygulanmıştı. Satır sayısına göre böldüğü için her kat sınırında bir yıl (1993, 1996, 1999, 2002, 2006) yarı eğitimde yarı doğrulamada kalıyordu. Yeni bölücüde doğrulama yılları her zaman eğitim yıllarının hepsinden sonradır (testle doğrulandı). Bu değişiklik dört modelin seçilen parametrelerini değiştirmedi; sadece karar ağacında seçim değişti (aşağıdaki tablo).
- **Skor:** `neg_root_mean_squared_error` (sklearn skoru maksimize ettiği için RMSE'nin negatifi).
- **Test setine bakılmaz:** Arama sadece 1990–2009 eğitim verisiyle yapılır; doğrulama katları da bu yıllardan gelir. Test yılları (2010–2013) sadece arama bittikten sonra, son değerlendirmede kullanılır. En iyi modelin seçimi de CV skoruna göre yapılır (Bölüm 6).
- **Arama yöntemi:**
  - Küçük ızgaralarda `GridSearchCV`: bütün kombinasyonlar denenir.
  - Random Forest'ta ızgara 72 kombinasyon. Her biri 5 katta 50–100 ağaç eğitmek demek, bu yüzden `RandomizedSearchCV` ile 30 rastgele kombinasyon (ızgaranın ≈ %42'si) denendi. Rastgele seçim `random_state = 42` ile sabit, sonuç tekrarlanabilir.
  - **Süre bütçesi:** Tam eğitim (5 model, varsayılan ve optimize, Bölüm 6'daki ek değerlendirmeler dahil) ≈ 2,5 dakika sürdü. Hızlı deneme ve testler için `python -m src.train --quick` küçük ızgaralar kullanır (≈ 30 sn). `--n-iter` ile Random Forest deneme sayısı değiştirilebilir.
- **Dağıtım bütçesi (Random Forest ağaç sayısı):** İlk aramada ağaç sayısı 100–500 arasındaydı ve 350 ağaç seçildi. Ölçüm (aynı tohum, diğer ayarlar sabit):

  | Ağaç sayısı | min_samples_leaf | Dosya | Eğitim süresi | CV RMSE | Test RMSE |
  |---|---|---|---|---|---|
  | 350 | 1 | 96,0 MB | 4,7 sn | 1,924 | 2,335 |
  | 100 | 1 | 27,4 MB | 1,5 sn | 1,931 | 2,341 |
  | 100 | 2 | 14,8 MB | — | 2,019 | 2,393 |

  350 ağaç CV hatasını yalnızca %0,4 azaltıyor ama dosyayı 3,5 katına çıkarıyor. GitHub 50 MB üstündeki dosyalarda uyarır, 100 MB'ta reddeder; 96 MB'lık dosya repoya konamıyordu, bu yüzden temiz bir klonda ve bulut uygulamasında Random Forest yoktu. Bagging'de ağaç sayısı bir kapasite ayarı değildir: arttıkça variance düşer, ama kazanç hızla doyuma ulaşır. Bu yüzden ağaç sayısı {50, 100} ile sınırlandı; yaprak büyüklüğü gibi gerçek kapasite ayarları aranmaya devam etti. Seçilen model 100 ağaçlı (CV 1,931, test 2,338, ≈ 27 MB).
- **Varsayılan ve optimize yan yana:** Her model ayrıca varsayılan ayarlarıyla, aynı CV katlarında puanlandı. Böylece aramanın CV'de ne kazandırdığı da görülüyor (`reports/metrics.json`, uygulamadaki karşılaştırma tablosu).

| Model | Arama uzayı | Varsayılan (CV RMSE) | Seçilen (CV RMSE) |
|---|---|---|---|
| Lineer | `fit_intercept` | True (3,510) | True (3,510) |
| Polinom + Ridge | derece {1, 2, 3} × α {0,01 … 100} (15 kombinasyon) | derece 2, α = 1 (3,490) | derece 2, α = 0,01 (3,469) |
| KNN | k 1–30 × ağırlık {uniform, distance} × p {1, 2} (120 kombinasyon) | k = 5, uniform, p = 2 (4,527) | k = 2, distance, p = 1 (**1,687**) |
| Karar Ağacı | max_depth {3 … 20, None} × min_samples_split × min_samples_leaf (112 kombinasyon) | sınırsız, split 2, leaf 1 (2,308) | sınırsız, split 5, leaf 1 (2,209) |
| Random Forest | n_estimators {50, 100} × max_depth {10, 20, 30, sınırsız} × max_features {sqrt, 0,5, 1,0} × min_samples_leaf {1, 2, 4} (72 kombinasyon, 30 deneme) | 100 ağaç, sınırsız derinlik (1,931) | 100 ağaç, max_depth 30 (1,931) |

**KNN'de aramanın büyük etkisi:** Varsayılan KNN'in CV hatası (4,53) testteki hatasının (2,33) neredeyse iki katı. İlk CV katlarında eğitim sadece 4 yıl; her ülke-ürünün en fazla 4 kaydı var. k = 5 komşu isteyince beşinci komşu mecburen başka bir ülke-üründen geliyor ve tahmini bozuyor. Arama k = 2 ve mesafe ağırlığını seçerek tahmini aynı ülke-ürünün en yakın yıllarına bağlıyor.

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
| Random Forest | 2,341 | 2,338 | %0,1 daha iyi |
| Karar Ağacı | 2,490 | 2,547 | %2,3 daha kötü |
| Polinom + Ridge | 4,237 | 4,235 | ≈ 0 |
| Lineer | 4,267 | 4,267 | 0 |

**Karar ağacında optimize model neden testte daha kötü?** Çapraz doğrulama 1990–2009 içindeki doğrulama katlarında en iyi derinliği seçer. Test dönemi (2010–2013) ise farklı bir dönem. Hiperparametre araması beklenen hatayı düşürür, ama belirli bir test döneminde garanti vermez. Fark küçük ve iki sonuç da raporlandı. (Satır bazlı eski CV'de seçim `max_depth = 20` idi ve fark %3,8'di; yıl sınırına uyan CV ile seçim sınırsız derinlik + `min_samples_split = 5` oldu.)

## 6. Sonuçlar ve karşılaştırma

**Değerlendirme protokolü:**
- Bütün başlık metrikleri (R², MAE, RMSE; t/ha) **zamansal test setinde** hesaplandı: modeller 1990–2009 ile eğitildi, 2010–2013 ile test edildi. Test seti eğitimde ve hiperparametre aramasında hiç kullanılmadı.
- **En iyi model kuralı:** optimize modeller arasında **CV RMSE'si en düşük** olan (`src/evaluate.py::select_best_model`): KNN (1,687; ikinci Random Forest, 1,931). Seçilen model `models/best_model.joblib` olarak kaydedilir. Test seti seçimde kullanılmaz; bu yüzden aşağıdaki test skorları seçimden etkilenmemiş, tarafsız ölçümlerdir. İlk sürümde seçim test RMSE'sine göre yapılıyordu; denetimde düzeltildi ve testle sabitlendi (bu veride iki kural da KNN'i seçiyor).
- **Ek değerlendirmeler** (hepsi `python -m src.train` sırasında hesaplanıp `metrics.json`'a yazılır): naif tahminler, eşleştirilmiş blok bootstrap ile güven aralıkları, yıllara göre hata, hiç görülmemiş ülkeler için ülkeye göre gruplanmış CV ve permütasyon önemi.
- **Eğitim süresi:** seçilen ayarlarla tüm eğitim verisine son fit süresi (arama süresi hariç). Makineye ve çalıştırmaya göre değişir; sadece büyüklük sırası anlamlı.
- `reports/metrics.json` bu sayıların kaynağıdır. Testler, dosyadaki her metriğin kayıtlı modellerden yeniden hesaplanınca aynı çıktığını doğrular.

**Test seti (2010–2013, 2.355 satır), optimize modeller:**

| Model | R² | MAE (t/ha) | RMSE (t/ha) | Eğitim süresi (sn) |
|---|---|---|---|---|
| **KNN** | **0,939** | **1,030** | **2,162** | 0,1 |
| Random Forest | 0,928 | 1,186 | 2,338 | 1,7 |
| Karar Ağacı | 0,915 | 1,280 | 2,547 | 0,3 |
| Polinom + Ridge | 0,765 | 2,551 | 4,235 | 0,1 |
| Lineer | 0,762 | 2,554 | 4,267 | 0,2 |

![Model karşılaştırma](figures/model_comparison.png)

**Yorum:**
- **KNN, Random Forest ve Karar Ağacı** yerel yapıyı yakalıyor: "aynı ülke-ürünün benzer koşullardaki verimi". R² değerleri 0,91–0,94.
- **Doğrusal modeller** etkileri toplamsal varsaydığı için ülke × ürün etkileşimini yakalayamıyor (R² ≈ 0,76).

**Naif karşılaştırma tahminleri** (makine öğrenmesi yok; yalnızca eğitim yıllarının verimleri kullanılır, `src/evaluate.py::naive_predictions`):

| Yöntem | R² | MAE (t/ha) | RMSE (t/ha) |
|---|---|---|---|
| Naif: son yılın verimi (her ülke-ürünün 2009 verimi) | **0,945** | **0,998** | **2,052** |
| KNN (karşılaştırma için) | 0,939 | 1,030 | 2,162 |
| Naif: ülke-ürün ortalaması (1990–2009) | 0,868 | 1,726 | 3,170 |
| Naif: ürün ortalaması | 0,534 | 3,636 | 5,967 |

Geçmişi olmayan 26 test satırı (Avusturya, Bahamalar, Danimarka, Sudan) için ürün ortalamasına düşülür. **En iyi sonuç bir ML modelinden değil, "son yılın verimi" tahmininden geliyor.** Verim yıllar arasında çok süreklidir; geçmişi bilinen bir seriyi 1–4 yıl ileri tahmin ederken ülke düzeyindeki iklim ve pestisit bilgisi son verimin üzerine pek bir şey eklemiyor. KNN de aslında bunu yapıyor: tahminleri, aynı serinin son iki eğitim yılının ortalamasıyla 0,9998 korelasyonlu (geçmişi olan 2.329 satırda ikisinin RMSE'si de ≈ 1,98).

**Farklar anlamlı mı? (eşleştirilmiş blok bootstrap):** Aynı ülke-ürünün dört test yılı birbirinden bağımsız olmadığı için satırlar değil, 593 ülke-ürün serisi yerine konarak 2.000 kez yeniden örneklendi (`random_state = 42`). İki yöntem her örnekte aynı satırlarla ölçüldü ve RMSE farkının %95 güven aralığı hesaplandı (`src/evaluate.py::bootstrap_rmse_diff`).

| Yöntem | RMSE farkı (yöntem − KNN) | %95 güven aralığı | Sonuç |
|---|---|---|---|
| Lineer | +2,104 | [1,575; 2,654] | KNN anlamlı biçimde daha iyi |
| Polinom + Ridge | +2,072 | [1,546; 2,617] | KNN anlamlı biçimde daha iyi |
| Karar Ağacı | +0,385 | [0,130; 0,644] | KNN anlamlı biçimde daha iyi |
| Random Forest | +0,176 | [−0,068; 0,431] | ayırt edilemez |
| Naif: son yılın verimi | −0,110 | [−0,313; 0,058] | ayırt edilemez |

KNN'in seçimi CV'ye göre doğru bir karar; ama testte KNN, Random Forest ve naif tahmin istatistiksel olarak aynı grupta.

**Yıllara göre hata (RMSE, t/ha):**

| Yöntem | 2010 | 2011 | 2012 | 2013 |
|---|---|---|---|---|
| Naif: son yılın verimi | 1,481 | 1,939 | 2,207 | 2,447 |
| KNN | 1,552 | 2,046 | 2,344 | 2,565 |
| Random Forest | 1,792 | 2,177 | 2,533 | 2,732 |
| Karar Ağacı | 2,045 | 2,325 | 2,666 | 3,035 |
| Polinom + Ridge | 4,050 | 4,046 | 4,360 | 4,462 |
| Lineer | 4,060 | 4,095 | 4,396 | 4,495 |

Bütün yöntemlerin hatası ufuk uzadıkça büyüyor ve sıralama her yıl aynı; sonuç tek bir yıla bağlı değil. CV RMSE'nin test RMSE'sinden düşük olmasının bir nedeni de bu: CV'de doğrulama yılları eğitimin hemen ardından gelir, test yılları ise eğitimin bittiği yıldan 1–4 yıl uzaktadır.

**Hiç görülmemiş ülkeler (ülkeye göre gruplanmış CV):** Zamansal testte her ülke-ürünün geçmişi eğitimde var. Modelin bir ülkenin hiçbir kaydını görmeden genelleyip genelleyemediğini ölçmek için bütün yıllar kullanıldı ve ülkeler 5 gruba ayrıldı (`GroupKFold`, `src/evaluate.py::unseen_country_error`); her katta bir grup ülke eğitimden tamamen çıkarılıp tahmin edildi. Hiperparametreler aynı. Geçmiş olmadığı için "son yılın verimi" burada tanımsız; çıta ürün ortalaması.

| Model | R² | MAE (t/ha) | RMSE (t/ha) |
|---|---|---|---|
| **Random Forest** | **0,627** | **2,891** | **4,834** |
| Polinom + Ridge | 0,594 | 2,968 | 5,039 |
| Lineer | 0,564 | 3,083 | 5,227 |
| Karar Ağacı | 0,537 | 3,311 | 5,385 |
| Naif: ürün ortalaması | 0,522 | 3,434 | 5,469 |
| KNN | 0,400 | 3,525 | 6,130 |

- **Sıralama tersine dönüyor.** Random Forest en iyi; KNN en kötü ve naif ürün ortalamasından bile kötü. Seri geçmişi olmayınca KNN'in "aynı ülke-ürünün son yılları" yolu kapanıyor; komşular sayısal kolonları benzeyen başka ülkelerden geliyor. Basit doğrusal modeller burada KNN'in ve karar ağacının önünde.
- **Hatalar büyük:** en iyi model bile ürün ortalamasından yalnızca ≈ %12 daha düşük RMSE veriyor, ve hata bilinen ülkelerdekinin iki katından fazla. Ülkeler arası farkların çoğu bu veride olmayan bilgilerden (sulama, tohum, makineleşme) geliyor olmalı.
- **Uygulamaya yansıması:** KNN ile Random Forest arasındaki zamansal test farkı anlamlı olmadığı, Random Forest girdilere tepki verdiği ve yeni ülkelerde en iyi genellediği için uygulamanın varsayılan modeli Random Forest'tır.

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

Her model optimize ayarlarıyla iki ayrımda yeniden eğitildi: rastgele %80/20 (`random_state = 42`) ve zamansal.

| Model | R² (rastgele) | R² (zamansal) | MAE (rastgele) | MAE (zamansal) | RMSE (rastgele) | RMSE (zamansal) |
|---|---|---|---|---|---|---|
| KNN | 0,975 | 0,939 | 0,613 | 1,030 | 1,268 | 2,162 |
| Random Forest | 0,968 | 0,928 | 0,704 | 1,186 | 1,450 | 2,338 |
| Karar Ağacı | 0,951 | 0,915 | 0,850 | 1,280 | 1,787 | 2,547 |
| Polinom + Ridge | 0,812 | 0,765 | 2,091 | 2,551 | 3,494 | 4,235 |
| Lineer | 0,812 | 0,762 | 2,086 | 2,554 | 3,489 | 4,267 |

Rastgele ayrımda bir ülke-ürünün komşu yılları hem eğitimde hem testte olabiliyor. Bu yüzden hata olduğundan düşük görünüyor: KNN'de %41, Random Forest'ta %38, karar ağacında %30, lineer modelde %18. Bu projede bütün sonuçlar dürüst olan zamansal ayrımla raporlandı.

**Ablation çalışmaları** (aynı zamansal ayrım, aynı optimize ayarlar ve aynı tohum; sadece bir bileşen değişiyor):
- **Ölçekleme:** KNN ölçeklemesiz çalıştırılınca RMSE 2,162'den 2,418'e çıkıyor (%12 kötüleşme).
- **İklim kümesi:** Kümeli ve kümesiz modeller neredeyse aynı (KNN 2,162 ve 2,155; Random Forest 2,338 ve 2,353). Model `Area` kolonu ile ülkeyi zaten tanıdığı için küme bilgisi gereksiz kalıyor. Küme, eğitimde görülmemiş bir ülkede işe yarayabilirdi; bu hipotez ülkeye göre gruplanmış CV ile test edildi ve **doğrulanmadı**: Random Forest'ta kümeli ve kümesiz RMSE 4,834 ve 4,831, KNN'de küme sonucu kötüleştiriyor (6,130 ve 6,010; `notebooks/02_modelleme.ipynb`, Bölüm 9.4). Nedeni: küme, ülkenin ortalama yağış ve sıcaklığının kaba bir özeti ve modeller bu iki sayıyı zaten doğrudan görüyor. Küme, Random Forest'a zararı olmadığı ve K-means'in (W8) bir uygulaması olduğu için modelde tutuldu; katkısının olmadığı açıkça raporlandı.

**Yorumlanabilirlik:**

| | |
|---|---|
| ![Öznitelik önemi](figures/feature_importance.png) | ![Sığ ağaç](figures/tree_depth3.png) |

- **Random Forest öznitelik önemi** (impurity tabanlı, eğitim verisinden). Grafiğin sol tarafı one-hot kolonları ham özniteliğe göre toplar, çünkü tek tek bakınca ülke bilgisi 100 küçük kolona bölünüp önemsiz görünür:
  - **Ürün tipi** toplam ≈ %65; patates tek başına ≈ %32.
  - **Pestisit** ≈ %10. Büyük olasılıkla ülkenin tarımsal gelişmişliğini temsil eden bir vekil değişken.
  - **Ülke** ≈ %10, **sıcaklık** ≈ %7, **yağış** ≈ %6, **yıl** ≈ %2.
  - **İklim kümesi** < %1. Ablation sonucuyla tutarlı: ülke zaten bilindiği için küme yeni bilgi taşımıyor.
  - Not: Impurity tabanlı önem çok değerli (sürekli) özniteliklere yatkındır; sayılar sıralama için okunmalı, kesin katkı olarak değil.
- **Derinlik 3'lük ağaç** aynı hikâyeyi kurallarla anlatıyor: "Patates mi?", "Tatlı patates mi?", "Kasava mı?", ardından pestisit, yağış ve sıcaklık eşikleri.

![Permütasyon önemi](figures/permutation_importance.png)

- **Permütasyon önemi** (test seti, `src/evaluate.py::permutation_table`): bir ham kolon test setinde karıştırılınca RMSE'nin ne kadar arttığı (10 tekrar). Impurity öneminden farkı: her modele (KNN dahil) uygulanır, test verisinden ve ham kolon bazında hesaplanır.
  - **KNN'de tahmini neredeyse yalnızca ürün (8,27) ve ülke (3,78) belirliyor.** Sıcaklığın önemi sıfır (−0,05), yağış ve pestisit küçük (0,33 ve 0,41).
  - **Random Forest koşullara da tepki veriyor:** ürün 8,41, sıcaklık 2,79, yağış 2,54, pestisit 2,25, ülke 2,03.
  - **Dikkat:** yağış ülke başına sabit, sıcaklık ve pestisit de ülke düzeyinde. Ağaçlardaki "iklim önemi"nin bir kısmı aslında "hangi ülke" bilgisi; permütasyon önemi nedensel etkiyi değil, modelin hangi girdiye dayandığını gösterir.
  - **Yılın önemi ağaçlarda sıfır:** test yıllarının hepsi eğitimden sonra olduğu için bütün yıl eşiklerinin aynı tarafına düşüyor (ekstrapolasyon sınırının bir başka görünümü).

**Türkiye sonuçları (test, 24 satır):**

| Model | R² | RMSE (t/ha) |
|---|---|---|
| KNN | 0,974 | 1,56 |
| Karar Ağacı | 0,961 | 1,92 |
| Random Forest | 0,953 | 2,11 |
| Lineer | 0,850 | 3,77 |

- **Türkiye/Buğday 2013:** gerçek 2,85 t/ha; tahminler KNN 2,46, RF 2,30.
- **Türkiye/Mısır 2013:** gerçek 8,95 t/ha (bir önceki yıla göre +%21 sıçrama); tahminler KNN 7,19, RF 6,17.
- İki örnekte de trend hatası açıkça görülüyor.

**Ekstrapolasyon (eğitim aralığı dışı):**

![Ekstrapolasyon](figures/extrapolation.png)

Türkiye/Buğday'ın 2013 satırı alındı; her seferinde tek bir giriş (sıcaklık −5…45 °C, yıl 1985–2030, pestisit 0,01–10⁶ ton) değiştirildi, diğerleri sabit tutuldu (`src/evaluate.py::extrapolation_curves`). Yeşil bant eğitim aralığı, kesikli çizgi gerçek değer. Eğitim aralığının iki yanında tahminin kaç farklı değer aldığı (1 = tamamen düz):

| Model | Sıcaklık | Yıl | Pestisit |
|---|---|---|---|
| Lineer | 30 | 21 | 5 |
| Polinom + Ridge | 30 | 21 | 7 |
| KNN | 2 | 11 | 2 |
| Karar Ağacı | 1 | 1 | 1 |
| Random Forest | 1 | 1 | 1 |

- **Lineer model:** çizgiyi sınırsız uzatıyor; 2030 için ≈ 5,4 t/ha (eğitimdeki trendin devamı).
- **Polinom model:** aralık dışında hızla sapıyor (sıcaklıkta düşüyor, 2030'da ≈ 6,8 t/ha'ya çıkıyor). Polinom modeller aralık dışında güvenilmez.
- **Ağaç modelleri:** aralık dışında **sabit** kalıyor; 2009'dan sonraki her yıl için aynı tahmin. Bu, Bölüm 6'daki "verim artışının gerisinde kalma" hatasının sebebi.
- **KNN:** neredeyse tamamen **düz** (mesafe ağırlığı yüzünden 2,47'den 2,46'ya iniyor). En yakın 2 komşu her zaman Türkiye/Buğday'ın kendi geçmiş kayıtları; sıcaklık değişince bu kayıtların hepsine aynı mesafe eklendiği için komşular değişmiyor.

Yani KNN'in test başarısı büyük ölçüde "bu ülke-ürünün son yıllardaki verimi" bilgisinden geliyor; iklim girişlerini neredeyse yok sayıyor. Bu bulgu uygulamaya yansıtıldı: Tahmin ve iklim senaryosu sayfaları varsayılan olarak girdilere tepki veren Random Forest modelini (dosyası yoksa Karar Ağacı'nı) kullanıyor.

## 7. Web uygulaması

Uygulama Streamlit ile yazıldı. Çalıştırmak için: `streamlit run app/Tahmin.py`.

- Uygulama içinde eğitim yapılmaz; kayıtlı modeller (`models/*.joblib`) ve `reports/metrics.json` yüklenir.
- Veri ve modeller önbelleğe alınır.
- Dosya eksikse sayfa çökmez, ne yapılması gerektiğini açıklayan bir hata mesajı gösterir. Bozuk `metrics.json`, eksik anahtar ve okunamayan (ör. farklı sklearn sürümüyle kaydedilmiş) model dosyası da aynı mesajı verir. En iyi model dışındaki bozuk bir model dosyası atlanır.
- **Önbellek:** Veri `st.cache_data` ile (her sayfaya kopya verilir, sayfa tabloyu değiştirse de önbellek bozulmaz), modeller `st.cache_resource` ile (tek kopya, sayfalar sadece okur) tutulur. Önbellek anahtarında model dosyalarının boyutu ve değişme zamanı var: model yeniden eğitilince uygulama eski modeli göstermez. (İlk sürümde anahtar yoktu; eksik dosyayla açılan bir oturumdaki "model yok" sonucu, dosyalar gelse bile önbellekte kalıyordu. Test eklenerek düzeltildi.)
- **Girdi güvenliği:** Ürün listesi seçilen ülkenin verisiyle sınırlı; tahmin 0'da kırpılır; eğitimde görülmemiş ülke one-hot kodlamada sıfır vektöre düşer (`handle_unknown="ignore"`), uygulama çökmez.
- **Arayüz tasarımı:** Uygulama teknik bilgisi olmayan bir kullanıcı için tasarlandı. Her sayfa önce sade bir sonuç gösterir: beyaz kartlar, büyük tahmin değeri, geçmiş ortalamaya göre yeşil (artış) veya kil rengi (düşüş) etiket ve tek cümlelik Türkçe özet. Kehribar renk yalnızca uyarılarda kullanılır. Model seçimi "Gelişmiş: Model seçimi" bölümünde; varsayılanı girdilere tepki veren Random Forest'tır (gerekçe Bölüm 6). Hiperparametreler, varsayılan/optimize karşılaştırması, CV ve ayrım tabloları ve analiz grafikleri her sayfanın en altındaki kapalı **Teknik detaylar** bölümündedir. Ürün adları Türkçe gösterilir (veri değişmez); bir test, ana görünümde ham parametre adı, dosya yolu veya RMSE gibi terimler olmadığını denetler.

| Sayfa | İçerik |
|---|---|
| **Tahmin** | Ülke ve ürün seçilince form verideki son yılın değerleriyle dolar. Sonuç kartında tahmini verim, geçmiş ortalamaya göre yüzde fark ve son gerçek değer; grafikte geçmiş verim, ortalama çizgisi ve tahmin noktası görünür. Geçmiş verinin dışındaki girişlerde uyarı çıkar; 2013 sonrası yıllarda modelin yıl etkisini nasıl ele aldığı açıklanır. Varsayılan model Random Forest; bir test, sıcaklık değişince ekrandaki tahminin modelin yeni girdiyle tahminine eşit olduğunu doğrular. |
| **İklim Senaryosu** | Sıcaklık varsayılan olarak −1 ile +3 °C arasında (en fazla −3 / +5 °C) değiştirilir. Üstte tek cümlelik özet (ör. Türkiye / Buğday için "sıcaklık +3 °C değişirse tahmini verim %18 artıyor"), bugünkü, senaryo ve en yüksek tahmin kutuları; grafikte bugünkü sıcaklık kesikli çizgiyle, geçmiş veride görülmemiş sıcaklıklar soluk kehribar alanla işaretlenir. Varsayılan model Random Forest (dosyası yoksa Karar Ağacı); KNN seçilirse eğrinin neden düz olduğu açıklanır. |
| **Model Karşılaştırma** | Önce özet: bilinen ülkelerde ve hiç görülmemiş ülkelerde (iki sekme) her yöntemin t/ha cinsinden ortalama sapması, naif tahmin çubuğuyla birlikte; sade tablo ve ürün bazında sapma. Teknik detaylarda: değerlendirme yöntemi, tüm metrikler (R², MAE, RMSE, CV RMSE, süre), naif tahminler, bootstrap güven aralıkları, yıllara göre hata, yeni ülke sonuçları, varsayılan/optimize grafiği, okunur hiperparametreler, rastgele ve zamansal ayrım ve analiz grafikleri (tahmin-gerçek, hatalar, permütasyon önemi, öznitelik önemi, doğrulama eğrileri, derinlik 3'lük ağaç, aralık dışı davranış). |
| **Veri Keşfi** | Ülke ve ürün seçimi; son yıl verimi, dünya ortalaması ve fark kutuları; seçilen ürün için ülke ile dünya ortalaması, ülkedeki tüm ürünler, sıcaklık ve pestisit grafikleri. Veri sınırları kısa bir dipnotta (veri 2013'te biter, pestisit ülke toplamı, yağış uzun dönem ortalaması); ayrıntılı liste ve Türkçe kolon adlı ham veri Teknik detaylarda. |

| | |
|---|---|
| ![Tahmin sayfası](figures/app_tahmin.png) | ![İklim senaryosu](figures/app_iklim_senaryosu.png) |
| ![Model karşılaştırma](figures/app_model_karsilastirma.png) | ![Veri keşfi](figures/app_veri_kesfi.png) |

Ekran görüntüleri varsayılan açılışı (Türkiye / Buğday) gösterir. Tahmin sayfasında örneğin 40 °C girilirse, sıcaklık geçmiş verinin (1,9–30,3 °C) dışında kaldığı için uygulama uyarı verir.

**Yazılım kalitesi:**
- 165 otomatik test (`pytest`): veri temizliği, öznitelikler, modeller, değerlendirme, uygulama yardımcı fonksiyonları, 4 sayfanın smoke testi, eksik dosya / aralık dışı giriş senaryoları ve ana görünümde teknik terim olmaması. Denetimde eklenenler: en iyi modelin test değil CV skoruyla seçilmesi, naif tahminlerin test hedeflerine bakmaması, bootstrap aralığının aynı modelde 0 ve kötü modelde pozitif çıkması, ülke katlarının ortak ülke içermemesi, kullanılmayan bir girdinin permütasyon öneminin tam 0 olması, Random Forest'ın 100 ağaç bütçesi ve bütün model dosyalarının 50 MB altında kalması, Tahmin sayfasında ekrandaki değerin modelin yeni girdiyle tahminine eşit olması, eski biçimli metrics.json ve eksik Random Forest dosyasıyla sayfaların çökmeden Karar Ağacı'na düşmesi, bütün kaynak dosyaların derlenmesi.
- Kod, test önce yazılarak (TDD) geliştirildi.

## 8. Kısıtlar, sonuç ve gelecek çalışmalar

**Kısıtlar:**
- **Yağış ülke başına sabit.** Yıllık yağış değişimi modellenemiyor; yağış aslında "ülke" bilgisinin bir parçası.
- **Pestisit ülke toplamı.** Ürüne özel değil ve ülkenin büyüklüğüyle karışık.
- **Sıcaklık birleştirme etkisi.** Büyük ülkelerde birden çok istasyonun sıcaklığı ortalandı (aynı kayıtta fark ortanca 4,5 °C). Ülke ortalaması, ürünün gerçekten yetiştiği bölgenin iklimini temsil etmeyebilir.
- **Veri 2013'te bitiyor; 2003 yılı eksik.** 2013 sonrası her tahmin ekstrapolasyondur.
- **Eğitimde görülmeyen ülkeler:** Sudan sadece test yıllarında var. Yeni ülkelere genelleme ülkeye göre gruplanmış CV ile ayrıca ölçüldü (Bölüm 6): en iyi modelde bile hata, bilinen ülkelerdekinin iki katından fazla.
- **Naif tahmin çıtası:** Bilinen ülkelerde 1–4 yıl ileri tahminde modeller, her ülke-ürünün son verimini tekrarlayan naif tahmini anlamlı biçimde geçemiyor (Bölüm 6).
- **Kaynak ve lisans:** Veri FAO ve Dünya Bankası kaynaklı Kaggle derlemesidir (World Bank Dataset Terms of Use). Ham veri repoya konmadı.
- **Ekstrapolasyon sınırı:** Ağaç ve KNN modelleri eğitim aralığı dışında tahmin üretemiyor (sabit veya düz). Artan verim trendini geleceğe taşıyamıyor; tahmin ufku uzadıkça eksik tahmin büyüyor.
- **Korelasyon, nedensellik değil:** İklim senaryosu bir iklim modeli değil, veride öğrenilmiş ilişkilerin bir yansıması.
- **Model boyutu:** Random Forest 100 ağaçla sınırlandı (≈ 27 MB, repoda). 350 ağaç CV'de %0,4 daha iyiydi ama dosya 96 MB oluyordu ve GitHub'a konamıyordu (Bölüm 5).

**Verinin güncelliği:** Veri 2013'te bitiyor, yani bugün için eski. Bu durum projenin sonuçlarını geçersiz kılmaz, ama neyi iddia edebileceğini sınırlar:
- **Geçerli olan:** Raporlanan başarı (R² 0,939, RMSE 2,16 t/ha), modelin *eğitimde görmediği yılları* ne kadar iyi tahmin ettiğinin ölçüsüdür. Zamansal ayrım bu durumu verinin kendi içinde taklit eder (1990–2009 → 2010–2013). Projenin asıl katkısı olan yöntem (sızıntısız ön işleme, yıl bazlı çapraz doğrulama, karşılaştırma) verinin yaşından bağımsızdır.
- **Sınırlı olan:** 2013 sonrası için yapılan her tahmin, eğitim döneminin 4 yıldan fazla dışına çıkar. Test döneminde bile ortalama hata 2010'da +0,03 t/ha'dan 2013'te +0,47 t/ha'ya çıkıyor: modeller verim artışını geleceğe taşıyamıyor ve ufuk uzadıkça verimi olduğundan düşük tahmin ediyor. Bugünkü verimlerin de büyük olasılıkla düşük tahmin edileceği beklenir. İklim de 2013'ten beri değişti; iklim senaryosu bu yüzden "bugünün iklimi" değil, 1990–2009 ilişkilerinin bir yansımasıdır.
- **Uygulamaya yansıması:** Tahmin sayfası, eğitim dönemi sonrasındaki yıllarda modele özgü bir bilgi notu, eğitim aralığı dışındaki girişlerde uyarı gösterir.
- **Güncel veriyle kullanım:** Hat, aynı şemadaki daha yeni bir veriyle değişiklik yapmadan yeniden eğitilebilir (`python -m src.train`); `TEST_START_YEAR` değiştirilerek test dönemi kaydırılır.

**Sonuç:**
- En iyi model çapraz doğrulamayla seçildi: **optimize KNN** (CV RMSE 1,69; test R² 0,939, RMSE 2,16 t/ha). Test seti seçimde kullanılmadığı için bu skor tarafsız bir ölçümdür.
- Ancak **naif "son yılın verimi" tahmini de aynı düzeyde** (RMSE 2,05; fark anlamlı değil) ve KNN'in tahmini aynı serinin son iki yılının ortalamasıyla neredeyse aynı (korelasyon 0,9998). Bilinen ülkelerde kısa vadeli verimi büyük ölçüde geçmiş verim açıklıyor.
- KNN ile Random Forest arasındaki test farkı da anlamlı değil (RMSE farkı 0,18; %95 güven aralığı [−0,07; 0,43]). **Hiç görülmemiş ülkelerde Random Forest en iyi** (R² 0,63), KNN naif ürün ortalamasından da kötü (0,40). Random Forest ayrıca girdilere tepki verdiği için uygulamanın varsayılan modeli.
- Doğrusal modeller, ülke × ürün etkileşimini yakalayamadığı için bilinen ülkelerde belirgin şekilde geride (R² ≈ 0,76), yeni ülkelerde ise KNN'in ve karar ağacının önünde.
- Projenin en öğretici bulguları: rastgele ayrımın skorları iyimser göstermesi (hata %38–41 daha düşük görünüyor), basit bir naif tahminin gücü ve "en iyi test skoru" ile "en kullanışlı model"in aynı şey olmaması.

**Gelecek çalışmalar:**
1. Yıllık yağış ve ürüne özel gübre/pestisit verisi eklemek.
2. Önceki yılların verimini (lag) öznitelik olarak eklemek ve modelin naif tahmini geçip geçmediğini aynı bootstrap testiyle ölçmek. Naif tahminin gücü göz önüne alınınca en umut verici adım bu.
3. Trendi doğrusal bir modelle, kalan farkları (artıkları) ağaçlarla öğrenen hibrit bir model denemek.
4. Yeni ülkelerdeki büyük hatayı azaltmak için sulama, gübre ve makineleşme gibi ülke düzeyinde tarımsal gelişmişlik göstergeleri eklemek.
