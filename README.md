# Tarımsal Ürün Verimi Tahmini (Crop Yield Prediction)

- **Ders:** Makine Öğrenmesine Giriş, İstanbul Üniversitesi-Cerrahpaşa Bilgisayar Mühendisliği (2026-27 Güz)
- **Öğretim üyesi:** Doç. Dr. M. Erdem İsenkul
- **Hazırlayanlar:** Emir Taç (1306220058), Yasin Şen (1306220031)
- **Veri seti:** [Crop Yield Prediction Dataset (Kaggle)](https://www.kaggle.com/datasets/patelris/crop-yield-prediction-dataset). FAO ve Dünya Bankası kaynaklı; Kaggle'da lisansı World Bank Dataset Terms of Use.
- **Canlı uygulama:** [https://crop-yield-ml-ut9zxsyq4dqcxekvbec3dp.streamlit.app/](https://crop-yield-ml-ut9zxsyq4dqcxekvbec3dp.streamlit.app/) (kurulum gerektirmez; bir süre kullanılmayan uygulama uyku moduna geçer, açılan sayfada "Yes, get this app back up!" düğmesine basınca bir dakika içinde açılır)
- **Rapor:** [reports/rapor.docx](reports/rapor.docx) (Word)

Bu proje bir **denetimli regresyon** problemidir: ülke (`Area`), ürün (`Item`), yıl (`Year`), yıllık yağış (`average_rain_fall_mm_per_year`), pestisit (`pesticides_tonnes`) ve ortalama sıcaklıktan (`avg_temp`) hektar başına ürün verimini tahmin eder. Hedef `hg/ha_yield / 10.000` ile **t/ha** birimine çevrilir. Motivasyon gıda güvenliği ve verimin iklime duyarlılığı. Beş makine öğrenmesi modeli karşılaştırıldı ve sonuçlar bir Streamlit web uygulamasıyla sunuldu. Türkiye verisine odaklanılıyor (veride 6 ürünle var).

![Uygulama](reports/figures/app_tahmin.png)

## Sonuçlar (kısa)

Modeller 1990–2009 verisiyle eğitildi ve 2010–2013 yıllarında test edildi (zamansal ayrım). Hiperparametreler yıl sınırına uyan 5 katlı zaman serisi çapraz doğrulamasıyla (`YearTimeSeriesSplit`) seçildi. **En iyi model de CV RMSE'ye göre seçildi; test yılları seçimde kullanılmadı**, bütün modeller için yalnızca son ölçümde kullanıldı.

| Model | CV RMSE | Test R² | Test MAE (t/ha) | Test RMSE (t/ha) | Seçilen hiperparametreler |
|---|---|---|---|---|---|
| **KNN** (CV ile seçilen) | **1,687** | **0,939** | **1,030** | **2,162** | k = 2, Manhattan, mesafe ağırlıklı |
| Random Forest (uygulamanın varsayılanı) | 1,931 | 0,928 | 1,186 | 2,338 | 100 ağaç, max_depth = 30, max_features = 1,0 |
| Karar Ağacı | 2,209 | 0,915 | 1,280 | 2,547 | sınırsız derinlik, min_samples_split = 5 |
| Polinom + Ridge | 3,469 | 0,765 | 2,551 | 4,235 | derece 2, α = 0,01 |
| Lineer Regresyon | 3,510 | 0,762 | 2,554 | 4,267 | — |
| *Naif: son yılın verimi* | — | *0,945* | *0,998* | *2,052* | ML yok: her ülke-ürünün 2009 verimi |

**Öne çıkan bulgular:**
- **Basit bir naif tahmin de aynı düzeyde.** Her ülke-ürünün son verimini tekrarlamak (RMSE 2,05) ile KNN (2,16) arasındaki fark, ülke-ürün serileri üzerinden yapılan bootstrap'ta anlamlı değil (%95 güven aralığı 0'ı içeriyor). KNN'in tahmini aslında aynı serinin son iki yılının ortalaması (korelasyon 0,9998). Bilinen ülkelerde kısa vadede verimi en iyi geçmiş verim açıklıyor.
- **Hiç görülmemiş ülkelerde tablo değişiyor.** Ülkeye göre gruplanmış CV'de en düşük hata Random Forest'ta (R² 0,63), KNN naif ürün ortalamasından bile kötü (R² 0,40 ve 0,52). Bu analiz bütün yılları kullanıyor; yalnızca eğitim yıllarıyla (1990–2009) tekrarlandığında Random Forest yine ilk, KNN yine son sırada, ama karar ağacı naif ürün ortalamasının gerisine düşüyor. Random Forest'ın Polinom + Ridge ve Lineer modele üstünlüğü yeni ülkelerde anlamlı değil. Bilinen ülkelerde ise KNN ile arasındaki fark anlamlı değil. İki durumda birden en iyi gruptan ayrılmayan tek model o olduğu için uygulamanın Tahmin ve İklim Senaryosu sayfaları, girdilere tepki veren **Random Forest** ile açılır.
- **Rastgele ayrım skorları olduğundan iyi gösteriyor.** Rastgele ayrımla KNN'in R² değeri 0,975; zamansal ayrımda 0,939.
- Ayrıntılar için [rapora](reports/rapor.docx) bakın.

## Kullanılan teknolojiler

| Alan | Araç |
|---|---|
| Dil | Python 3.12+ |
| Veri işleme | pandas, NumPy |
| Makine öğrenmesi | scikit-learn 1.10 (`Pipeline`, `ColumnTransformer`, `TransformedTargetRegressor`, `GridSearchCV`, `RandomizedSearchCV`, `KMeans`) |
| Model kaydı | joblib |
| Grafikler | Matplotlib (rapor grafikleri), seaborn (EDA notebook'u), Altair (uygulama grafikleri) |
| Web uygulaması | Streamlit 1.68, Streamlit Community Cloud |
| Analiz ve test | Jupyter notebook'ları, pytest |

Sürümlerin tamamı `requirements.txt` dosyasında sabitlenmiştir.

## Kurulum

**Python 3.12 veya üstü gerekir** (sabitlenen numpy 2.5 ve scikit-learn 1.10 daha eski Python'a kurulmaz). Proje Python 3.15 ile geliştirildi ve test edildi; sürümler `requirements.txt` içinde sabitlendi.

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

macOS/Linux'ta ortamı etkinleştirme komutu: `source .venv/bin/activate`.

## Veriyi indirme

Ham veri boyutu ve lisansı nedeniyle repoda yok (`data/raw/` `.gitignore`'da). Kaggle API anahtarı da repoya konmaz.

1. [Kaggle sayfasından](https://www.kaggle.com/datasets/patelris/crop-yield-prediction-dataset) ZIP'i indirin (Kaggle hesabı gerekir).
2. İçeriği `data/raw/` klasörüne açın. `data/raw/yield_df.csv` dosyası bulunmalı.
3. Doğrulayın: aşağıdaki komut 28.242 satır, 2.310 birebir kopya ve 2003'ün eksik olduğunu göstermeli. Kolonlar eksikse `load_raw` açık bir hata verir.

```powershell
python -c "from src.data import load_raw, data_checks; print(data_checks(load_raw()))"
```

Ham veri sadece **eğitim ve notebook'lar** için gerekir. Web uygulaması ham veri yoksa repodaki temizlenmiş veriyi (`data/processed/yield_clean.csv`, 13.130 satır, ≈ 0,8 MB) okur. Bu dosyayı `python -m src.train` her çalıştığında yeniden yazar.

## Kullanım

```powershell
python -m src.train                # 5 modeli eğitir, optimize eder ve değerlendirir (~3 dk); models/ ve reports/metrics.json'u yazar
python -m src.train --quick        # küçük ızgaralarla hızlı deneme (~30 sn)
streamlit run app/Tahmin.py        # web uygulaması → http://localhost:8501
pytest                             # 255 test
```

Bütün eğitilmiş modeller repoda; temiz bir klonda uygulama ve testler eğitim yapmadan çalışır. En büyük dosya Random Forest (≈ 27 MB). Ağaç sayısı bu yüzden en fazla 100 ile sınırlandı: 350 ağaç CV hatasını yalnızca %0,4 azaltıyor ama dosyayı 96 MB'a çıkarıyordu (GitHub 50 MB'ta uyarır, 100 MB'ta reddeder).

Notebook'lar (`notebooks/01_eda.ipynb`, `notebooks/02_modelleme.ipynb`) çıktılarıyla birlikte kayıtlı. Yeniden çalıştırmak için (ham veri gerekir):

```powershell
jupyter nbconvert --to notebook --execute --inplace notebooks/02_modelleme.ipynb
```

## Web uygulaması

| Sayfa | İçerik |
|---|---|
| Tahmin | Ülke, ürün ve koşulları girip verim tahmini (varsayılan model Random Forest); geçmiş ortalamaya göre fark, geçmiş verim grafiği, aralık dışı girişlerde uyarı |
| İklim Senaryosu | Sıcaklık değişince (varsayılan −1 / +3 °C, en fazla −3 / +5 °C) verim eğrisi ve tek cümlelik özet; geçmiş veri dışı bölge işaretli |
| Model Karşılaştırma | Bilinen ülkelerde ve hiç görülmemiş ülkelerde t/ha cinsinden sapmalar, naif tahminle karşılaştırma, ürün bazında sapma; Teknik detaylarda tüm metrikler, bootstrap güven aralıkları, yıllara göre hata, hiperparametreler, ayrım karşılaştırması, analiz grafikleri (permütasyon önemi dahil) |
| Veri Keşfi | Ülke ve dünya ortalaması karşılaştırması, ürün trendleri, iklim ve pestisit grafikleri, kısa veri sınırı notu |

Uygulama içinde model eğitilmez; kayıtlı modeller ve `reports/metrics.json` okunur. Dosyalar eksik, bozuk veya eski biçimdeyse sayfa çökmez, `python -m src.train` komutunu söyleyen bir hata gösterir. Model dosyaları değişince (yeniden eğitim) önbellek kendiliğinden yenilenir.

## Yayınlama (Streamlit Community Cloud)

1. [share.streamlit.io](https://share.streamlit.io) adresine GitHub hesabıyla giriş yapın.
2. **Create app** → repo `crop-yield-ml`, dal `main`, ana dosya `app/Tahmin.py`.
3. **Advanced settings** bölümünde Python sürümü olarak listedeki en yeni sürümü seçin (modeller scikit-learn 1.10 ile kaydedildi; `requirements.txt` aynı sürümleri kurar).
4. **Deploy**. Kurulum birkaç dakika sürer, ardından `….streamlit.app` adresli bir link oluşur. Bu projenin yayındaki adresi: <https://crop-yield-ml-ut9zxsyq4dqcxekvbec3dp.streamlit.app/>

Bütün model dosyaları repoda olduğu için bulut uygulaması yereldekiyle aynıdır.

## Yöntem özeti

- **Ön işleme:**
  - Birebir kopyalar silindi ve tekrar eden *(ülke, ürün, yıl)* satırları tek satıra indirildi (28.242 → 13.130 satır).
  - Pestisit ve yağışa `log1p` uygulandı, ardından `StandardScaler`.
  - `Area`, `Item` ve iklim kümesi one-hot kodlandı.
  - Hedef log ölçekte eğitildi (`TransformedTargetRegressor`).
- **İklim kümesi:** Ülkeler ortalama yağış ve sıcaklığa göre K-means (k = 4) ile kümelendi.
- **Modeller:** Lineer, Polinom + Ridge, KNN, Karar Ağacı, Random Forest. Hepsi aynı `Pipeline` içinde, böylece veri sızıntısı olmuyor.
- **Optimizasyon:** `GridSearchCV`; Random Forest için `RandomizedSearchCV` (30 deneme). Skor RMSE. En iyi model CV RMSE ile seçilir.
- **Ek değerlendirme:** naif tahminler (son yılın verimi, seri ve ürün ortalaması), ülke-ürün serileri üzerinden eşleştirilmiş bootstrap güven aralıkları, yıllara göre hata, ülkeye göre gruplanmış CV (hiç görülmemiş ülkeler), permütasyon önemi.
- **Deney (ana hatta bağlı değil):** gecikmeli verim öznitelikleri ve melez model ayrı `deney/lag-ozellikleri` dalında (`experiments/`). Sonuç: naif tahmini aynı bootstrap testinde geçmedi.

## Klasör yapısı

```
crop-yield-ml/
├── app/                 # Streamlit uygulaması (Tahmin.py + pages/)
├── data/raw/            # Kaggle verisi (repoda yok)
├── data/processed/      # temizlenmiş veri (uygulama için, repoda)
├── docs/                # başlangıçtaki tasarım dokümanı ve uygulama planı (tarihsel)
├── models/              # eğitilmiş modeller (.joblib)
├── notebooks/           # 01_eda, 02_modelleme
├── reports/             # rapor.docx, metrics.json, figures/
├── src/                 # config, data, features, train, evaluate, figures
├── tests/               # pytest testleri
└── requirements.txt
```

## Kapsam ve kısıtlar

**Kapsam dışı:** dış kaynaklarla veri zenginleştirme, derin öğrenme ve zaman serisi modelleri (ARIMA, LSTM), kullanıcı hesabı/veritabanı.

**Değerlendirme:** Birincil metrikler zamansal ayrımdan (eğitim 1990–2009, test 2010–2013). Rastgele ayrım, komşu yılları iki tarafa da koyup skoru şişirdiği için sadece karşılaştırma amacıyla raporlandı.

**Veri kısıtları:**
- Yağış ülke başına sabit (uzun dönem ortalaması).
- Pestisit ülke toplamı, ürüne özel değil.
- Sıcaklık büyük ülkelerde birden çok istasyonun ortalaması; bölgesel farkları gizler.
- Veri 2013'te bitiyor ve 2003 yılı yok. Sudan sadece 2012–2013'te var (eğitimde görülmedi).
- Ağaç ve KNN modelleri eğitim aralığı dışına ekstrapolasyon yapamıyor.
- Bilinen ülkelerde 1–4 yıl ileri tahminde modeller naif "son yılın verimi" tahminini anlamlı biçimde geçemiyor.
- Model ilişkileri korelasyonel; nedensel bir iklim modeli değil.
