# 📚 Çalışma Notları — Final Sınavı Hazırlığı

Bu notlar, projede kullanılan her yöntemi **ne / neden / sınavda nasıl sorulabilir** formatında özetler. Örnekler doğrudan bu projeden.

---

## 1. Makine öğrenmesi süreci (KDD)
**Ne:** Veri toplama → temizleme → keşif (EDA) → ön işleme → modelleme → değerlendirme → kullanıma alma.
**Projede:** Kaggle verisi → `clean()` → `01_eda.ipynb` → `ColumnTransformer` → 5 model → `metrics.json` → Streamlit.
**Sınav:** *"Bir ML projesinin aşamalarını sıralayınız."* En çok zaman genelde veri temizlemeye gider; bu projede satırların %53'ü tekrardı.

## 2. Problem tipi: regresyon mu, sınıflandırma mı?
- **Regresyon:** sürekli sayı tahmini (verim = 4,7 t/ha).
- **Sınıflandırma:** sınıf etiketi tahmini (hastalık var/yok).
- **Kümeleme:** etiketsiz veride grup bulma (denetimsiz). Projede iklim kümeleri.
**Sınav:** *"Verim tahmini hangi problem tipidir, neden?"* → Hedef sürekli sayı olduğu için regresyon.

## 3. Veri ön işleme
| Adım | Ne | Projede neden |
|---|---|---|
| Tekrar silme | Aynı gözlemin birden fazla kopyası | Sıcaklık şehir bazlı birleştirildiği için 28.242 → 13.130 satır. Silinmezse büyük ülkeler fazla ağırlık alır ve çapraz doğrulamada sızıntı olur |
| Eksik değer | NaN doldurma veya silme | Bu veride yoktu (kontrol edildi) |
| One-hot encoding | Kategorik → 0/1 kolonları | Ülke ve ürün sayı değil. "Wheat=3" gibi etiket kodlama sahte bir sıralama yaratır |
| Ölçekleme (StandardScaler) | (x − ortalama) / std | KNN mesafe kullanır; büyük ölçekli kolon (pestisit: 0–367.000) diğerlerini ezer |
| Log dönüşümü | log(1+x) | Çarpık dağılımı (hedef çarpıklığı 2,1 → 0,36) normale yaklaştırır |
| Uç değer analizi (IQR) | Q1 − 1,5·IQR altı, Q3 + 1,5·IQR üstü | 403 uç değer bulundu ama gerçek gözlem oldukları için silinmedi |

**Sınav:**
- *"KNN'de neden ölçekleme gerekir?"* → Öklid mesafesinde büyük değerli öznitelik baskın olur.
- *"Ölçekleyici neden sadece eğitim verisine fit edilir?"* → Test verisinin bilgisi (ortalama, std) modele sızmasın diye. Projede `Pipeline` bunu otomatik yapıyor.

## 4. Train/test ayrımı ve veri sızıntısı (data leakage)
- **Rastgele ayrım:** satırlar karıştırılıp %80/%20 bölünür.
- **Zamansal ayrım:** geçmişle eğitilir, gelecekle test edilir (≤2009 / ≥2010).
- **Projedeki kanıt:** Rastgele ayrımda aynı ülke-ürünün 2008 ve 2010 yılları eğitimde, 2009 testte olabiliyor. Model komşu yılları "ezberleyerek" tahmin yapıyor ve skor şişiyor (R² rastgele ayrımda daha yüksek, sayılar raporda).
**Sınav:** *"Veri sızıntısı nedir, örnek veriniz."* → Eğitim sırasında modelin, gerçek kullanımda erişemeyeceği bilgiyi görmesi.

## 5. Çapraz doğrulama (cross-validation)
- **k-katlı (k-fold):** Veri k parçaya bölünür; her seferinde biri doğrulama, kalanı eğitim. Sonuç k skorun ortalaması.
- **TimeSeriesSplit:** Katlar zaman sırasını korur; her katta model sadece geçmiş yıllarla eğitilip sonraki yıllarda doğrulanır. Projede yıl bazında uygulanıyor (`YearTimeSeriesSplit`): sklearn'ün sürümü satır sayısına göre böldüğü için kat sınırındaki bir yılı ikiye bölüyordu (aynı yıl hem eğitimde hem doğrulamada = sızıntı).
- **Neden:** Tek bir ayrıma göre değil, birden fazla ayrıma göre daha güvenilir performans tahmini. Hiperparametre seçerken test setine dokunmamak için kullanılır.
**Sınav:** *"Test seti ile doğrulama seti farkı?"* → Doğrulama seti model ve parametre seçmek için, test seti en sonda bir kez, tarafsız performans ölçümü için kullanılır.

## 6. Lineer regresyon (W5)
- **Model:** ŷ = b₀ + b₁x₁ + … + bₙxₙ
- **En küçük kareler:** Σ(yᵢ − ŷᵢ)² toplamını minimize eden katsayılar.
- **Projede:** Temel model. Ürün × iklim gibi etkileşimleri yakalayamadığı için en zayıf modellerden biri çıktı.
**Sınav:** *"Lineer regresyonda hata nasıl minimize edilir?"* → Kareli hataların toplamı (en küçük kareler yöntemi).

## 7. Polinom regresyon ve Ridge
- **Polinom:** Öznitelikleri x, x², x·z gibi terimlerle genişletip doğrusal model kurmak. Eğri ilişkileri yakalar.
- **Derece arttıkça:** eğitim hatası düşer, ama overfitting riski artar.
- **Ridge (L2 düzenlileştirme):** Kayıp + α·Σbᵢ². Büyük katsayıları cezalandırır, overfitting'i azaltır. α büyüdükçe model sadeleşir.
**Sınav:** *"Ridge'de α parametresinin etkisi nedir?"*

## 8. Overfitting, underfitting, bias-variance (W5)
| | Eğitim hatası | Test hatası | Örnek |
|---|---|---|---|
| Underfitting (yüksek bias) | Yüksek | Yüksek | Lineer model, derinliği 2 olan ağaç |
| İyi uyum | Düşük | Düşük | |
| Overfitting (yüksek variance) | Çok düşük | Yüksek | Derinliği sınırsız ağaç, k=1 KNN |

**Projede:** Doğrulama eğrileri (`val_knn_k.png`, `val_tree_depth.png`). Karmaşıklık arttıkça eğitim hatası sürekli düşüyor; doğrulama hatası önce düşüp sonra sabitleniyor veya artıyor.
**Sınav:** *"Overfitting'i nasıl anlarsınız ve nasıl önlersiniz?"* → Eğitim-doğrulama hata farkına bakılır. Önlemler: daha basit model, düzenlileştirme, daha fazla veri, çapraz doğrulama, ağaçta budama (`max_depth`, `min_samples_leaf`).

## 9. Karar ağacı (W6)
- **Fikir:** Veriyi en iyi ayıran soruyla böl ("sıcaklık < 18 °C?"), her alt kümede tekrar et.
- **Sınıflandırmada bölme kriteri:** Gini = 1 − Σpᵢ² veya entropi.
- **Regresyonda bölme kriteri:** Varyans (MSE) azalması. Yaprak tahmini, yapraktaki değerlerin ortalaması.
- **Hiperparametreler:** `max_depth`, `min_samples_split`, `min_samples_leaf`. Ağacı sınırlamak overfitting'i önler.
- **Artı:** Yorumlanabilir, ölçekleme istemez.
- **Eksi:** Kararsız (veri değişince ağaç değişir), kolay overfit olur.
- **Ekstrapolasyon sınırı:** Eğitimde görülmeyen aralıkta (ör. 40 °C) sabit bir değer verir. Uygulamadaki iklim senaryosunda eğri bu yüzden basamaklı ve uçlarda düz.
**Sınav:** *"Gini indeksini hesaplayınız."* Örnek: 6 Evet, 4 Hayır → 1 − (0,6² + 0,4²) = 0,48

## 10. Random Forest
- **Fikir:** Çok sayıda karar ağacı. Her ağaç verinin bootstrap örneğiyle (bagging) ve her bölmede rastgele bir öznitelik alt kümesiyle eğitilir. Tahmin, ağaçların ortalaması.
- **Neden iyi:** Ağaçların hataları birbirini götürür, variance düşer.
- **Hiperparametreler:** `n_estimators`, `max_depth`, `max_features`, `min_samples_leaf`.
- **Öznitelik önemi:** Her özniteliğin bölmelerde sağladığı ortalama hata azalması (`feature_importance.png`).
**Sınav:** *"Bagging nedir? Random Forest tek ağaca göre neden daha iyidir?"*

## 11. KNN, k-en yakın komşu (W7)
- **Fikir:** Yeni nokta için eğitimdeki en yakın k noktayı bul. Regresyonda tahmin bunların (ağırlıklı) ortalaması.
- **Tembel öğrenici (lazy learner):** Eğitim aşaması yok, tüm hesap tahmin anında yapılıyor.
- **Mesafe:** Öklid (p=2) √Σ(xᵢ − yᵢ)², Manhattan (p=1) Σ|xᵢ − yᵢ|
- **k seçimi:** Küçük k → gürültüye duyarlı (overfitting). Büyük k → aşırı düzleşme (underfitting). Projede çapraz doğrulamayla seçildi.
- **weights="distance":** Yakın komşular daha çok ağırlık alır.
- **Ölçekleme şart:** Projede ölçeklemesiz KNN'in belirgin şekilde kötüleştiği gösterildi.
**Sınav:** *"(8,4) noktasını k=3 ile sınıflandırınız."* Mesafeleri hesapla, sırala, en yakın 3'ün çoğunluk sınıfı (regresyonda ortalaması).

## 12. K-means kümeleme (W8)
1. k merkez rastgele seçilir.
2. Her nokta en yakın merkeze atanır.
3. Merkezler, kümedeki noktaların ortalamasına taşınır.
4. Merkezler değişmeyene kadar 2–3 tekrarlanır.

- **k seçimi:**
  - **Dirsek yöntemi:** inertia (küme içi kareler toplamı) eğrisinin kırıldığı nokta.
  - **Silüet skoru:** −1 ile 1 arası; yüksek değer, kümelerin iyi ayrıldığını gösterir.
- **Projede:** Ülkeler sıcaklık ve yağışa göre 4 iklim kümesine ayrıldı (k=4). Küme, modele yeni öznitelik olarak verildi. Silüet en yüksek k=6'da (0,461) ama k=4 ile farkı çok küçük (0,457); dirseğe uyduğu ve 4 iklim tipi yorumlanabilir olduğu için k=4 seçildi. K-means sadece eğitim yıllarının (≤ 2009) ülke ortalamalarıyla fit edilir (sızıntı yok).
- **Dezavantaj:** k önceden verilmeli, başlangıca duyarlı (`n_init=10` ile birkaç kez çalıştırıldı), küresel kümeler varsayar, ölçeğe duyarlı.
- **DBSCAN farkı:** Yoğunluk tabanlı, k istemez, gürültüyü ayırır, düzensiz şekilli kümeleri bulur.
**Sınav:** *"K-means'in adımlarını yazınız. Dirsek yöntemi nedir?"*

## 13. Hiperparametre optimizasyonu
- **Parametre ve hiperparametre farkı:** Parametre modelin eğitimde öğrendiği değerdir (lineer regresyon katsayıları). Hiperparametre eğitimden önce bizim seçtiğimiz değerdir (k, `max_depth`, α).
- **Grid Search:** Izgaradaki tüm kombinasyonları dener. Kesin sonuç verir ama yavaştır (KNN: 30×2×2 = 120 kombinasyon × 5 kat).
- **Randomized Search:** Izgaradan rastgele n kombinasyon dener. Büyük ızgaralarda çok daha hızlıdır (Random Forest'ta 72 kombinasyonun 30'u, ≈ %42). En iyi kombinasyonu kaçırabilir, ama önemli parametrelerin iyi bölgesini genelde az denemeyle bulur. `random_state=42` ile tekrarlanabilir.
- **Ne zaman hangisi:** Izgara küçükse (KNN 120, ağaç 112) Grid; büyük ve her deneme pahalıysa (Random Forest) Randomized. Projede tam eğitim (ek değerlendirmeler dahil) ≈ 2,5 dk.
- **Ağaç sayısı neden en fazla 100?** Bagging'de ağaç sayısı kapasite değil variance ayarıdır; kazanç hızla doyar. 350 ağaç CV'yi yalnızca %0,4 iyileştiriyordu (1,924 / 1,931) ama dosya 96 MB oluyordu (GitHub 50 MB'ta uyarır, 100 MB'ta reddeder). 100 ağaçla dosya ≈ 27 MB ve repoda; temiz klonda ve bulutta Random Forest çalışıyor.
- **Neden zaman serisi CV:** Rastgele K-fold gelecek yılları eğitime koyar, model "geleceği görüp" geçmişi tahmin eder; skor iyimser olur. Zaman serisi CV her katta sadece geçmişle eğitir. Projede bölme yıl bazında (`YearTimeSeriesSplit`, `TimeSeriesSplit`'in alt sınıfı), böylece bir yıl hiçbir zaman iki tarafa bölünmez.
- **Test setine dokunulmaz:** Arama ve en iyi modelin seçimi sadece 1990–2009 içindeki CV skoruyla yapılır. Test (2010–2013) en son, bütün modeller için bir kez kullanılır. (İlk sürümde en iyi model test RMSE'sine göre seçiliyordu; bu, test setini seçimde kullanmak demek, skoru iyimser yapar. Denetimde CV RMSE'ye çevrildi.)
- **Varsayılan ve optimize CV:** KNN varsayılan (k=5) CV RMSE 4,53, optimize (k=2, distance, Manhattan) 1,69. İlk katlarda her ülke-ürünün en fazla 4 kaydı olduğu için k=5'in beşinci komşusu başka ülke-üründen geliyor.
**Sınav:** *"Grid Search ile Random Search'ü karşılaştırınız."* · *"Zaman serisi verisinde neden rastgele K-fold kullanılmaz?"*

## 14. Değerlendirme metrikleri (regresyon)
| Metrik | Formül | Yorum |
|---|---|---|
| MAE | (1/n)·Σ\|y − ŷ\| | Ortalama mutlak hata, birimi t/ha, uç değere az duyarlı |
| RMSE | √((1/n)·Σ(y − ŷ)²) | Büyük hataları daha çok cezalandırır, birimi t/ha |
| R² | 1 − SS_res / SS_tot | Açıklanan varyans oranı. 1 mükemmel, 0 ortalamayı tahmin etmek kadar |

**Sınav:** *"RMSE neden her zaman MAE'den büyük veya eşittir?"* → Kare alma büyük hataları büyütür.

**Projede değerlendirme nasıl yapıldı (savunma için):**
- **Ana ölçüm:** zamansal test (1990–2009 eğitim → 2010–2013 test, 2.355 satır). En iyi model = optimize modeller arasında en düşük **CV** RMSE'si → KNN (CV 1,69; test RMSE 2,16, R² 0,939). `best_model.joblib` bu model.
- **Naif karşılaştırma:** "son yılın verimi" (her ülke-ürünün 2009 verimi) test RMSE 2,05, R² 0,945: KNN'den biraz iyi ama fark anlamlı değil. KNN tahmini, aynı serinin son iki yılının ortalamasıyla 0,9998 korelasyonlu.
- **Bootstrap güven aralığı:** 593 ülke-ürün serisi yerine konarak 2.000 kez yeniden örnekleme. KNN − RF farkı 0,18 [−0,07; 0,43] → ayırt edilemez; ağaç, lineer, polinom KNN'den anlamlı biçimde kötü.
- **Hiç görülmemiş ülkeler (GroupKFold, ülkeye göre 5 kat):** Random Forest en iyi (R² 0,63, RMSE 4,83); KNN en kötü (0,40), ürün ortalamasından (0,52) bile kötü. Bu yüzden uygulamanın varsayılanı Random Forest.
- **Rastgele ayrım (%80/20, `random_state=42`) neden ayrıca var:** Ezber riskini ölçmek için. Rastgele ayrımda KNN RMSE 1,27; zamansalda 2,16. Aynı ülke-ürünün komşu yılı iki tarafta da olunca model "yanındaki yılı kopyalıyor", hata %38–41 düşük görünüyor.
- **Ürün bazında hata:** RMSE en büyük plantain (3,96), en küçük soya (0,41). Mutlak hata yüksek verimli ürünlerde büyük, göreli hata (RMSE / ortalama) benzer (≈ %15).
- **Ablation:** Aynı ayrım ve tohumla tek bir parça değiştirilir. İklim kümesi çıkarılınca KNN 2,162 → 2,155 (fark yok); ölçekleme çıkarılınca 2,162 → 2,418 (%12 kötü). Küme yeni ülkelerde de katkı yapmıyor (RF 4,834 / 4,831).
- **Öznitelik önemi (Random Forest):** Ürün ≈ %65, pestisit ≈ %10, ülke ≈ %10, sıcaklık ≈ %7, yağış ≈ %6, yıl ≈ %2, iklim kümesi < %1. One-hot kolonlar toplanarak okunmalı.
- **Permütasyon önemi (test, RMSE artışı):** KNN'de ürün 8,27, ülke 3,78, sıcaklık ≈ 0. RF'de ürün 8,41, sıcaklık 2,79, yağış 2,54, pestisit 2,25, ülke 2,03. Impurity önemi eğitim verisinden ve sürekli değişkenlere yatkın; permütasyon önemi modelden bağımsız ve test verisinden.
- **Aralık dışı (extrapolation):** Ağaç ve orman eğitim aralığının dışında tek bir sabit değer verir (2009 sonrası her yıl aynı tahmin). Lineer model trendi uzatır, polinom hızla sapar.
**Sınav:** *"Rastgele ayrımda R² neden daha yüksek çıktı?"* · *"Modeliniz 2030 yılı için ne tahmin eder, neden güvenilmez?"*
**Sınıflandırma hatırlatma** (sınavda çıkabilir): Doğruluk = (TP+TN)/Toplam, Precision = TP/(TP+FP), Recall = TP/(TP+FN), F1 = 2PR/(P+R), karışıklık matrisi (confusion matrix).

## 15. Hedef dönüşümü (TransformedTargetRegressor)
- Model log(1+y) üzerinde eğitilir, tahmin exp(ŷ) − 1 ile geri çevrilir.
- **Neden:** Çarpık hedefte model, yüksek değerli az sayıdaki örneğe (patates) aşırı odaklanmaz.

## 16. Pipeline ve ColumnTransformer
- **Pipeline:** Ön işleme ve model tek bir nesne. `fit` sadece eğitim verisinde çalıştığı için sızıntıyı önler; kaydedilip uygulamada aynen kullanılır (`joblib`).
- **ColumnTransformer:** Farklı kolonlara farklı işlem: kategoriklere one-hot, sayısallara log + ölçekleme.

## 17. Web uygulaması (Streamlit)
- **Akış:** Kullanıcı girişi → `DataFrame` → kayıtlı pipeline (`.joblib`) → `predict` → ekranda gösterim.
- **Uygulama içinde eğitim yapılmaz.** Model önceden `python -m src.train` ile eğitilip kaydediliyor.
- **Güvenlik kontrolleri:**
  - Eğitim aralığı dışındaki girişte ekstrapolasyon uyarısı
  - Negatif tahmin 0'a kırpılıyor
  - Ürün listesi ülkeye göre süzülüyor
  - Model dosyası yoksa anlaşılır bir mesaj gösteriliyor

---

### Hızlı tekrar soruları
1. Bu projede neden zamansal ayrım kullandınız?
2. KNN'i ölçeklemeden çalıştırırsak ne olur?
3. Karar ağacının derinliği arttıkça eğitim ve test hatası nasıl değişir?
4. Random Forest, tek bir karar ağacından neden daha iyi genelleme yapar?
5. K-means'te k'yı nasıl seçtiniz?
6. GridSearchCV hangi skoru maksimize ediyor? (neg_RMSE: RMSE'nin negatifi, çünkü sklearn skoru maksimize eder)
7. R² = 0,94 ne anlama gelir?
8. Tekrarlı satırları silmeseydik ne olurdu?

---

## 18. Projenin sonuçları (bilinmesi gereken sayılar)

| Konu | Değer |
|---|---|
| Veri | 28.242 ham satır → 13.130 temiz satır, 101 ülke, 10 ürün, 1990–2013 |
| Ayrım | Eğitim ≤ 2009 (10.775), test 2010–2013 (2.355) |
| En iyi model (CV ile seçildi) | KNN (k = 2, Manhattan, mesafe ağırlıklı): CV RMSE 1,69; test R² 0,939, MAE 1,03, RMSE 2,16 t/ha |
| Naif "son yılın verimi" | Test R² 0,945, RMSE 2,05: KNN'den farkı anlamlı değil |
| Random Forest (100 ağaç, uygulamanın varsayılanı) | Test R² 0,928, RMSE 2,34; yeni ülkelerde en iyi (R² 0,63) |
| Doğrusal modeller | R² ≈ 0,76, RMSE ≈ 4,2 |
| Rastgele ve zamansal ayrım | KNN R² 0,975 ve 0,939: rastgele ayrım iyimser |
| Ölçeklemesiz KNN | RMSE 2,16 → 2,42 (%12 kötü) |
| İklim kümesi (k = 4) | Katkı yok (bilinen ülkelerde `Area`, yeni ülkelerde ham yağış/sıcaklık aynı bilgiyi taşıyor) |
| En önemli öznitelik | Ürün tipi (patates ≈ %32), sonra pestisit (≈ %10) |

**Sınavda sorulabilecek "neden" soruları:**
- **"Optimize karar ağacı neden testte varsayılandan kötü?"** CV, 1990–2009 içindeki doğrulama katlarında optimize eder; test dönemi farklı. Ayrıca fark küçük (2,49 ve 2,55).
- **"KNN neden iklim senaryosunda düz çizgi veriyor?"** Ülke ve ürün one-hot farkı büyük bir mesafe cezası getiriyor. En yakın 2 komşu hep aynı ülke-ürünün geçmiş yılları; sıcaklık değişince bu kayıtların hepsine aynı mesafe ekleniyor ve komşular değişmiyor.
- **"Ağaç neden aralık dışında sabit tahmin verir?"** Yaprak değeri, o bölgedeki eğitim örneklerinin ortalamasıdır. 40 °C, en uçtaki bölgeye (> 30 °C) düşer ve tahmin değişmez.
- **"Veri 2013'te bitiyor, bu proje ne işe yarar?"** Amaç bugünün verimini söylemek değil, doğru yöntemi kurmaktı. Zamansal ayrımla (1990–2009 → 2010–2013) "geleceği tahmin etmeyi" verinin içinde taklit ettim, bu yüzden raporladığım skor görülmemiş yıllardaki başarıdır. Tahmin ufku uzadıkça hatanın büyüdüğünü de ölçtüm (2010'da +0,03, 2013'te +0,47 t/ha eksik tahmin); bugünkü verimleri muhtemelen düşük tahmin eder. Güncel veri gelirse aynı hat yeniden eğitilir.
- **"CV RMSE (1,69) neden test RMSE'sinden (2,16) düşük?"** Doğrulama katları eğitim yıllarına daha yakın. Test yılları 1–4 yıl uzakta ve verim trendi arttıkça modeller eksik tahmin yapıyor.

### Savunmada zor sorular (hazır cevaplar)
- **"En iyi modeli neden test setiyle seçmedin?"** Test setiyle seçmek, test skorunu seçimin bir parçası yapar; raporlanan skor iyimser olur (seçim yanlılığı). Seçimi eğitim yılları içindeki CV skoruyla yaptım; test her model için bir kez, en sonda kullanıldı. Bu veride iki kural da KNN'i seçiyor.
- **"Naif tahmin modelinden iyi; o zaman makine öğrenmesinin faydası ne?"** Bilinen bir ülke-ürünü 1–4 yıl ileri tahmin ederken en güçlü bilgi son verim; bu veri setindeki iklim ve pestisit ülke düzeyinde ve kaba. Modellerin faydası iki yerde: (1) girdilere tepki verip "sıcaklık artarsa ne olur?" sorusuna cevap vermek, (2) geçmişi olmayan ülkelere genellemek (RF R² 0,63, naif ürün ortalaması 0,52). Bunu ölçüp açıkça yazmak, sonucu süslemekten daha doğru.
- **"Uygulamada neden en iyi model KNN değil de Random Forest?"** KNN ile RF arasındaki test farkı bootstrap'ta anlamlı değil. KNN girdilere tepki vermiyor (sıcaklığın permütasyon önemi ≈ 0) ve yeni ülkelerde en kötü model. RF hem girdilere tepki veriyor hem yeni ülkelerde en iyi.
- **"Bootstrap'ı neden satırlar yerine serilerle yaptın?"** Aynı ülke-ürünün dört test yılı birbirine çok benziyor (bağımlı). Satırları bağımsız sayıp örneklemek güven aralığını yapay olarak daraltır. Seriyi bir blok olarak örnekledim; iki model aynı örnekte ölçüldüğü için (eşleştirilmiş) fark daha hassas ölçülüyor.
- **"GroupKFold neden?"** Normal K-fold'da aynı ülkenin yılları hem eğitimde hem doğrulamada olur; model ülkeyi tanır. GroupKFold bir ülkenin bütün satırlarını aynı kata koyar, böylece doğrulama ülkeleri eğitimde hiç görülmez.
- **"Permütasyon önemi ile impurity önemi farkı?"** Impurity önemi ağacın eğitimdeki bölmelerinden hesaplanır, sadece ağaçlarda var ve çok değerli (sürekli) değişkenleri kayırır. Permütasyon önemi bir kolonu karıştırıp hatadaki artışı ölçer; her modele uygulanır ve test verisiyle hesaplanabilir. Bağımlı kolonlarda (yağış ↔ ülke) dikkatli okunmalı.
- **"İklim kümesi hiç işe yaramadıysa neden modelde?"** İki ayrı testle (zamansal ve yeni ülkeler) katkısının olmadığını gösterdim ve raporladım. Random Forest'a zararı yok; K-means'i (W8) bir öznitelik mühendisliği denemesi olarak gösteriyor. Negatif sonuç da bir sonuçtur.


## 19. Projede geçen ek kavramlar (ne / neden / nasıl sorulur)

| Kavram | Ne? | Projede neden? | Sınavda nasıl sorulur? |
|---|---|---|---|
| Ablation | Bir bileşeni çıkarıp performans farkını ölçmek | İklim kümesi ve ölçeklemenin katkısını ölçmek için (küme: katkı yok, ölçekleme: %12) | "Bir özniteliğin işe yarayıp yaramadığını nasıl test edersiniz?" |
| Heteroskedastisite | Hatanın varyansının tahmin büyüdükçe değişmesi | Residual grafiğinde huni şekli: yüksek verimli yumru ürünlerde hata büyük | "Residual grafiğinde huni şekli neyi gösterir?" |
| Ekstrapolasyon | Eğitim aralığı dışında tahmin | Ağaç ve KNN aralık dışında sabit/düz kalır, polinom patlar; uygulamada uyarı verilir | "Karar ağacı 40 °C'de ne tahmin eder, neden?" |
| Log dönüşümü (`log1p`) | log(1 + x); sağa çarpık dağılımı sıkıştırır | Hedef (çarpıklık 2,08 → 0,36), pestisit ve yağış | "Neden log(x) değil log(1+x)?" (0 değerinde tanımsız olmasın) |
| One-hot encoding | Her kategori için 0/1 kolonu | `Area`, `Item`, iklim kümesi; `handle_unknown="ignore"` ile yeni ülke çökmez | "Label encoding yerine neden one-hot?" (sıralama ilişkisi uydurmamak için) |
| Rastgele ve zamansal ayrım | Rastgele: satırlar karışık; zamansal: geçmiş → gelecek | Rastgele ayrım komşu yılları sızdırır, KNN hatası %41 düşük görünür | "Zaman serisinde neden rastgele ayrım yapılmaz?" |
| CV ile test farkı | CV eğitim içi tahmindir, test bağımsız dönemdir | Optimize ağaç testte %2,3 kötü çıktı. Eski CV kat sınırında aynı yılı iki tarafa bölüyordu; yıl bazlı CV ile düzeltildi | "Hiperparametre araması test başarısını garanti eder mi?" |
| Bagging | Bootstrap örneklerle çok model eğitip ortalama almak | Random Forest variance'ı düşürür; tek ağaçtan daha kararlı | "Random Forest tek ağaçtan neden daha iyi genelleyebilir?" |
