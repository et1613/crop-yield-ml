# Deneyler (ana hatta bağlı değil)

Bu klasördeki betikler **isteğe bağlıdır**: uygulama (`app/`), eğitim hattı (`src/`) ve testler (`tests/`) onları içe aktarmaz. `pytest` yalnızca `tests/` klasörünü toplar (`pytest.ini`), varsayılan sonuçlar ve `models/` değişmez. Ana dalda değil, ayrı bir dalda tutulur.

## 1. Gecikmeli verim öznitelikleri ve melez model: `lag_ozellikleri.py`

**Soru.** Projenin dürüst bulgusu, bilinen ülkelerde naif "son yılın verimi" tahmininin modellerle aynı düzeyde olması. Geçmiş verimi (gecikme, *lag*) açıkça öznitelik yapan bir model bu çıtayı geçer mi?

**Kurulum.** İki ayrı soru, her biri kendi naif karşılığıyla **aynı satırlarda** ve projedeki eşleştirilmiş blok bootstrap ile (`src/evaluate.py::bootstrap_rmse_diff`) ölçülür:

| Kurulum | Ne zaman tahmin ediliyor? | Gecikme | Naif karşılık |
|---|---|---|---|
| Bir adım ileri | Her yılın başında, önceki yılın gerçek verimi biliniyor | t − 1 yılının gerçek verimi | Önceki yılın verimi |
| Sabit başlangıç (2009) | 2010–2013'ün hepsi 2009 sonunda (projenin ana kurulumu) | Son eğitim gözleminde donuk; ufuk öznitelik | Eğitimdeki son verim |

- Model Random Forest (ders kapsamı), iki biçimde: **gecikme** (hedef log(1 + verim)) ve **melez** (hedef, son verime göre log değişim: log(1 + yₜ) − log(1 + gecikme)).
- Sızıntı yok: bir test yılının hedefi hiçbir girdide kullanılmaz. Sabit başlangıçta eğitim çiftleri (başlangıç, hedef) yalnızca ≤ 2009 içinden, ufuk 1–4 yıl.
- İklim girdileri ana modellerdeki gibi hedef yılın değerleridir (senaryoya koşullu tahmin).

**Çalıştırma** (proje kökünden, ≈ 2–3 dk):

```powershell
python experiments/lag_ozellikleri.py
```

`--quick` 30 ağaç ve 200 bootstrap örneğiyle hızlı kontrol yapar.

**Sonuç** (100 ağaç, 2.000 bootstrap örneği; fark = yöntem − naif, RMSE t/ha):

| Kurulum | Yöntem | Satır | R² | MAE | RMSE | Fark [%95 güven aralığı] |
|---|---|---|---|---|---|---|
| Bir adım ileri | Naif: önceki yılın verimi | 2.345 | 0,964 | 0,771 | 1,666 | — |
| Bir adım ileri | RF + gecikme | 2.345 | 0,965 | 0,777 | 1,636 | −0,030 [−0,106; 0,053] |
| Bir adım ileri | RF melez (değişim) | 2.345 | 0,963 | 0,786 | 1,677 | +0,011 [−0,061; 0,094] |
| Sabit başlangıç (2009) | Naif: son eğitim verimi | 2.329 | 0,948 | 0,971 | 2,005 | — |
| Sabit başlangıç (2009) | RF + gecikme | 2.329 | 0,947 | 0,997 | 2,009 | +0,004 [−0,121; 0,134] |
| Sabit başlangıç (2009) | RF melez (değişim) | 2.329 | 0,939 | 1,033 | 2,157 | +0,152 [0,022; 0,312] |
| Sabit başlangıç (2009) | KNN (projenin modeli) | 2.329 | 0,949 | 0,970 | 1,988 | −0,017 [−0,122; 0,084] |

**Yorum.** Gecikme öznitelikleri naif çıtayı geçmiyor. Bir adım ileri kurulumda RF + gecikme RMSE'yi 0,03 düşürüyor ama güven aralığı 0'ı içeriyor; sabit başlangıçta fark yok (+0,004). Melez model sabit başlangıçta anlamlı biçimde daha kötü (+0,15). Bu, projenin ana bulgusunu destekliyor: bilinen bir seriyi kısa vadede en iyi son verim açıklıyor; bu veri setindeki iklim ve pestisit girdileri (ülke düzeyinde, yağış her yıl aynı) ek sinyal taşımıyor. Bu yüzden deney ana hatta alınmadı. Sabit başlangıç satırları, eğitimde geçmişi olan 583 serinin 2.329 test satırıdır (geçmişi olmayan 26 satır dışarıda); naif RMSE bu yüzden `metrics.json`'daki 2,052'den biraz düşük.

## 2. Taslak: 2013 sonrası veriyle gerçek ileri test (uygulanmadı)

Veri seti 2013'te bitiyor. En güçlü ek kanıt, 2009'a kadar eğitilmiş modeli hiç dokunulmamış yeni yıllarda sınamak olur. Adımlar:

1. FAOSTAT'tan 2014 sonrası verim ve pestisit, Dünya Bankası / CRU'dan sıcaklık ve yağış indirilir (lisans ve kaynak README'de belirtilir; ham veri yine `data/raw/` altında, repoya girmez).
2. Ülke ve ürün adları bu veri setindeki adlarla eşleştirilir; birimler kontrol edilir (verim hg/ha → t/ha).
3. Yeni satırlar `src/data.py::clean` ile aynı temizlikten geçer; `data_checks` şemayı doğrular.
4. Önce **mevcut** modeller (yeniden eğitmeden) 2014+ yıllarda ölçülür: gerçek, sızıntısız bir zaman dışı test.
5. Ardından `TEST_START_YEAR` ileri alınıp hat yeniden eğitilir; uygulama ancak bu adımdan sonra güncellenir.

Bu adımlar ağ erişimi ve yeni veri lisansı gerektirdiği için burada yalnızca plan olarak duruyor.
