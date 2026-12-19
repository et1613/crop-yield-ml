# 🌾 Tarımsal Ürün Verimi Tahmini (Crop Yield Prediction)

Bu proje bir **denetimli regresyon** problemidir: ülke (`Area`), ürün (`Item`), yıl (`Year`), yıllık yağış (`average_rain_fall_mm_per_year`), pestisit (`pesticides_tonnes`) ve ortalama sıcaklıktan (`avg_temp`) hektar başına ürün verimini tahmin eder. Hedef `hg/ha_yield / 10.000` ile **t/ha** birimine çevrilir. Motivasyon gıda güvenliği ve verimin iklime duyarlılığı. Beş makine öğrenmesi modeli karşılaştırıldı ve sonuçlar bir Streamlit web uygulamasıyla sunuldu. Türkiye verisine odaklanılıyor (veride 6 ürünle var).

**Veri seti:** [Crop Yield Prediction Dataset (Kaggle)](https://www.kaggle.com/datasets/patelris/crop-yield-prediction-dataset). FAO ve Dünya Bankası kaynaklı; Kaggle'da lisansı World Bank Dataset Terms of Use.
**Rapor:** [reports/rapor.md](reports/rapor.md)

![Uygulama](reports/figures/app_tahmin.png)

## Sonuçlar (kısa)

Modeller 1990–2009 verisiyle eğitildi ve 2010–2013 yıllarında test edildi (zamansal ayrım). Hiperparametreler yıl sınırına uyan 5 katlı zaman serisi çapraz doğrulamasıyla (`YearTimeSeriesSplit`) seçildi; doğrulama yılları her katta eğitim yıllarından sonradır.

| Model | R² | MAE (t/ha) | RMSE (t/ha) | En iyi hiperparametreler |
|---|---|---|---|---|
| **KNN** ⭐ | **0,939** | **1,030** | **2,162** | k = 2, Manhattan, mesafe ağırlıklı |
| Random Forest | 0,929 | 1,184 | 2,335 | 350 ağaç, max_features = 1,0 |
| Karar Ağacı | 0,915 | 1,280 | 2,547 | sınırsız derinlik, min_samples_split = 5 |
| Polinom + Ridge | 0,765 | 2,551 | 4,235 | derece 2, α = 0,01 |
| Lineer Regresyon | 0,762 | 2,554 | 4,267 | — |

**Öne çıkan bulgular:**
- **Rastgele ayrım skorları olduğundan iyi gösteriyor.** Rastgele ayrımla KNN'in R² değeri 0,975 çıkıyor; zamansal ayrımda bu değer 0,939.
- **KNN iklim girişlerine neredeyse duyarsız.** Bu yüzden iklim senaryosu sayfası Random Forest (dosyası yoksa Karar Ağacı) ile çalışıyor.
- Ayrıntılar için [rapora](reports/rapor.md) bakın.

## Kurulum

Proje Python 3.15 ile geliştirildi ve test edildi; sürümler `requirements.txt` içinde sabitlendi.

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
python -m src.train                # 5 modeli eğitir ve optimize eder (~5 dk); models/ ve reports/metrics.json'u yazar
python -m src.train --quick        # küçük ızgaralarla hızlı deneme (~30 sn)
streamlit run app/Tahmin.py        # web uygulaması → http://localhost:8501
pytest                             # 152 test
```

> **Not:** `models/random_forest.joblib` dosyası yaklaşık 96 MB olduğu için repoya eklenmedi (GitHub 50 MB üstünde uyarır, 100 MB'ta reddeder; her yeniden eğitim repoyu da büyütürdü). Uygulama bu dosya olmadan da çalışır; diğer 4 model ve en iyi model (KNN) repoda var. Random Forest'ı da kullanmak için bir kez `python -m src.train` çalıştırın.

Notebook'lar (`notebooks/01_eda.ipynb`, `notebooks/02_modelleme.ipynb`) çıktılarıyla birlikte kayıtlı. Yeniden çalıştırmak için (Random Forest grafikleri için önce `python -m src.train`):

```powershell
jupyter nbconvert --to notebook --execute --inplace notebooks/02_modelleme.ipynb
```

## Web uygulaması

| Sayfa | İçerik |
|---|---|
| Tahmin | Ülke, ürün ve koşulları girip verim tahmini; geçmiş ortalamaya göre fark, geçmiş verim grafiği, aralık dışı girişlerde uyarı |
| İklim Senaryosu | Sıcaklık değişince (varsayılan −1 / +3 °C, en fazla −3 / +5 °C) verim eğrisi ve tek cümlelik özet; geçmiş veri dışı bölge işaretli |
| Model Karşılaştırma | En isabetli model ve t/ha cinsinden sapmalar, ürün bazında sapma; Teknik detaylarda tüm metrikler, hiperparametreler, ayrım karşılaştırması, analiz grafikleri |
| Veri Keşfi | Ülke ve dünya ortalaması karşılaştırması, ürün trendleri, iklim ve pestisit grafikleri, kısa veri sınırı notu |

Uygulama içinde model eğitilmez; kayıtlı modeller ve `reports/metrics.json` okunur. Dosyalar eksik, bozuk veya eski biçimdeyse sayfa çökmez, `python -m src.train` komutunu söyleyen bir hata gösterir. Model dosyaları değişince (yeniden eğitim) önbellek kendiliğinden yenilenir.

## Yayınlama (Streamlit Community Cloud)

1. [share.streamlit.io](https://share.streamlit.io) adresine GitHub hesabıyla giriş yapın.
2. **Create app** → repo `crop-yield-ml`, dal `main`, ana dosya `app/Tahmin.py`.
3. **Advanced settings** bölümünde Python sürümü olarak listedeki en yeni sürümü seçin (modeller scikit-learn 1.10 ile kaydedildi; `requirements.txt` aynı sürümleri kurar).
4. **Deploy**. Kurulum birkaç dakika sürer, ardından `….streamlit.app` adresli bir link oluşur.

Bulutta Random Forest dosyası olmadığı için iklim senaryosu Karar Ağacı ile açılır; diğer her şey yereldekiyle aynıdır.

## Yöntem özeti

- **Ön işleme:**
  - Birebir kopyalar silindi ve tekrar eden *(ülke, ürün, yıl)* satırları tek satıra indirildi (28.242 → 13.130 satır).
  - Pestisit ve yağışa `log1p` uygulandı, ardından `StandardScaler`.
  - `Area`, `Item` ve iklim kümesi one-hot kodlandı.
  - Hedef log ölçekte eğitildi (`TransformedTargetRegressor`).
- **İklim kümesi:** Ülkeler ortalama yağış ve sıcaklığa göre K-means (k = 4) ile kümelendi.
- **Modeller:** Lineer, Polinom + Ridge, KNN, Karar Ağacı, Random Forest. Hepsi aynı `Pipeline` içinde, böylece veri sızıntısı olmuyor.
- **Optimizasyon:** `GridSearchCV`; Random Forest için `RandomizedSearchCV` (30 deneme). Skor RMSE.

## Klasör yapısı

```
crop-yield-ml/
├── app/                 # Streamlit uygulaması (Tahmin.py + pages/)
├── data/raw/            # Kaggle verisi (repoda yok)
├── data/processed/      # temizlenmiş veri (uygulama için, repoda)
├── docs/                # tasarım dokümanı ve uygulama planı
├── models/              # eğitilmiş modeller (.joblib)
├── notebooks/           # 01_eda, 02_modelleme
├── reports/             # rapor.md, metrics.json, figures/
├── src/                 # config, data, features, train, evaluate
├── tests/               # pytest testleri
├── CALISMA_NOTLARI.md   # sınav çalışma notları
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
- Model ilişkileri korelasyonel; nedensel bir iklim modeli değil.
