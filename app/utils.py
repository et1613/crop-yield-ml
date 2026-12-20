"""Streamlit sayfalarının ortak kullandığı yardımcılar (arayüzden bağımsız, test edilebilir)."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import COLUMN_LABELS, ITEM_LABELS, MODEL_LABELS, NAIVE_LABELS, NUM_COLS  # noqa: F401 (sayfalar buradan içe aktarır)
from src.config import TEST_START_YEAR
from src.train import FEATURES, MODEL_NAMES

DEFAULT_COUNTRY = "Turkey"
# Sayfaların okuduğu metrics.json anahtarları; biri eksikse rapor eski/bozuk sayılır
REPORT_KEYS = ("best_model", "test_years", "models", "split_comparison", "per_item", "train_ranges")


def artifacts_signature(models_dir: Path, report_path: Path) -> tuple:
    """Model dosyaları ve metrics.json'un (ad, boyut, değişme zamanı) listesi.

    Önbellek anahtarına eklenir: model yeniden eğitilince uygulama eski modelleri göstermeye devam etmez.
    """
    files = sorted(Path(models_dir).glob("*.joblib")) + [Path(report_path)]
    return tuple((f.name, f.stat().st_size, f.stat().st_mtime_ns) for f in files if f.exists())


def _load_model(path: Path):
    """Model dosyasını yükler; bozuk veya uyumsuz (ör. farklı sklearn sürümü) dosyada None döner."""
    try:
        return joblib.load(path)
    except Exception:  # noqa: BLE001 - kullanıcıya çökme yerine anlaşılır mesaj göstermek için
        return None


def load_artifacts(models_dir: Path, report_path: Path) -> tuple[dict, dict] | None:
    """Eğitilmiş modelleri ve metrics.json'u yükler.

    metrics.json yoksa, okunamıyorsa, gerekli anahtarlardan biri eksikse veya en iyi modelin dosyası
    yoksa/okunamıyorsa None döner (sayfa uyarı gösterir).
    Diğer model dosyalarından eksik veya bozuk olan atlanır: biri silinse ya da bozulsa da uygulama kalan
    modellerle açılır (bütün model dosyaları repoda; en büyüğü Random Forest, ≈ 27 MB).
    """
    models_dir, report_path = Path(models_dir), Path(report_path)
    if not report_path.exists():
        return None
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not isinstance(report, dict) or any(k not in report for k in REPORT_KEYS):
        return None
    paths = {name: models_dir / f"{name}.joblib" for name in MODEL_NAMES}
    best = report.get("best_model")
    if best in paths and not paths[best].exists():
        # En iyi modelin kendi dosyası yoksa (ör. git'e konmayan random_forest) kopyası kullanılır
        paths[best] = models_dir / "best_model.joblib"
    if not paths.get(best, models_dir / "_").exists():
        return None
    loaded = {name: _load_model(p) for name, p in paths.items() if p.exists()}
    models = {name: m for name, m in loaded.items() if m is not None}
    if best not in models:
        return None
    return models, report


def default_country(df: pd.DataFrame) -> str:
    """Veride Türkiye varsa onu, yoksa alfabetik ilk ülkeyi döndürür."""
    countries = sorted(df["Area"].unique())
    return DEFAULT_COUNTRY if DEFAULT_COUNTRY in countries else countries[0]


def country_fallback_note(df: pd.DataFrame) -> str | None:
    """Türkiye veride yoksa kullanıcıya gösterilecek açıklama; varsa None."""
    if DEFAULT_COUNTRY in set(df["Area"]):
        return None
    return (f"Veride {DEFAULT_COUNTRY} bulunmadığı için varsayılan olarak alfabetik ilk ülke "
            f"({default_country(df)}) gösteriliyor.")


def items_for_country(df: pd.DataFrame, country: str) -> list[str]:
    """Seçilen ülkede verisi olan ürünler (ülkede yetiştirilmeyen ürün seçilemesin diye)."""
    return sorted(df.loc[df["Area"] == country, "Item"].unique())


def default_inputs(df: pd.DataFrame, country: str, item: str) -> dict:
    """Formu doldurmak için o ülke ve ürünün verideki son yılına ait değerler."""
    row = df[(df["Area"] == country) & (df["Item"] == item)].sort_values("Year").iloc[-1]
    return {col: (row[col].item() if hasattr(row[col], "item") else row[col]) for col in FEATURES}


def predict_yield(model, inputs: dict) -> float:
    """Tek bir giriş için tahmini verim (t/ha). Verim negatif olamayacağı için 0'da kırpılır."""
    pred = float(model.predict(pd.DataFrame([inputs])[FEATURES])[0])
    return max(0.0, pred)


def extrapolation_flags(inputs: dict, train_ranges: dict) -> list[str]:
    """Eğitim verisinin aralığı dışında kalan sayısal girişlerin kolon adları."""
    return [c for c in NUM_COLS if c in train_ranges
            and not (train_ranges[c][0] <= inputs[c] <= train_ranges[c][1])]


def interactive_model_name(models: dict) -> str:
    """Etkileşimli sayfaların (Tahmin, İklim senaryosu) varsayılan modeli.

    KNN zamansal testte en düşük hatayı verse de tahmini aynı ülke-ürünün son yıllarının ortalamasıdır
    (korelasyon 0,9998): sıcaklık, yağış ve pestisit kutularına tepki vermez ve hiç görülmemiş ülkelerde naif
    ürün ortalamasından bile kötüdür. KNN ile Random Forest arasındaki test farkı bootstrap güven aralığında
    0'ı içerir (ayırt edilemez). Bu yüzden varsayılan, girdilere tepki veren ve yeni ülkelerde en iyi
    genelleyen Random Forest'tır; yoksa Karar Ağacı, o da yoksa yüklü ilk model (raporlar/metrics.json).
    """
    for name in ("random_forest", "tree"):
        if name in models:
            return name
    return next(iter(models))


def scenario_curve(model, base_inputs: dict, deltas=np.arange(-1, 3.25, 0.25)) -> pd.DataFrame:
    """Sıcaklık değişimine (°C) göre tahmini verim eğrisi; diğer girişler sabit."""
    rows = pd.DataFrame([base_inputs] * len(deltas))
    rows["avg_temp"] = base_inputs["avg_temp"] + np.asarray(deltas)
    preds = np.clip(model.predict(rows[FEATURES]), 0, None)
    return pd.DataFrame({"delta_temp": np.asarray(deltas, dtype=float), "yield_t_ha": preds})


# Uyarı metinleri için: (etiket, birim, ondalık basamak)
_INPUT_FORMAT = {
    "Year": ("Yıl", "", 0),
    "average_rain_fall_mm_per_year": ("Yıllık yağış", "mm", 0),
    "pesticides_tonnes": ("Pestisit", "ton", 0),
    "avg_temp": ("Ortalama sıcaklık", "°C", 1),
}


def format_tr(value: float, decimals: int = 1, grouping: bool = True) -> str:
    """Sayıyı Türkçe biçimde yazar: ondalık virgül, binlik nokta (ör. 335.742 ve 40,0)."""
    text = f"{value:,.{decimals}f}" if grouping else f"{value:.{decimals}f}"
    return text.replace(",", "_").replace(".", ",").replace("_", ".")


def extrapolation_details(inputs: dict, train_ranges: dict, flags: list[str]) -> list[str]:
    """Aralık dışı her giriş için 'Etiket: değer birim (eğitim aralığı a–b birim)' satırları."""
    lines = []
    for col in flags:
        label, unit, dec = _INPUT_FORMAT[col]
        group = col != "Year"
        lo, hi = train_ranges[col]
        u = f" {unit}" if unit else ""
        lo_dec = 2 if 0 < abs(lo) < 1 else dec  # 0,04 gibi küçük sınırlar 0'a yuvarlanmasın
        lines.append(f"{label}: {format_tr(inputs[col], dec, group)}{u} "
                     f"(geçmiş veride {format_tr(lo, lo_dec, group)}–{format_tr(hi, dec, group)}{u})")
    return lines


def scenario_summary(curve: pd.DataFrame, now: float) -> dict:
    """Senaryo eğrisindeki en yüksek ve en düşük tahmini, bugüne (değişim = 0) göre yüzdesiyle döndürür."""
    best = curve.loc[curve["yield_t_ha"].idxmax()]
    worst = curve.loc[curve["yield_t_ha"].idxmin()]

    def pct(y):
        return (y - now) / now * 100 if now > 0 else None

    return {"best_delta": float(best["delta_temp"]), "best_yield": float(best["yield_t_ha"]),
            "best_pct": pct(float(best["yield_t_ha"])),
            "worst_delta": float(worst["delta_temp"]), "worst_yield": float(worst["yield_t_ha"]),
            "worst_pct": pct(float(worst["yield_t_ha"]))}


# Sayının okunuşundaki son kelime; ek bu kelimeye göre seçilir (2012 → "iki" → 2012'den, 2010 → "on" → 2010'dan)
_ONES = {1: "bir", 2: "iki", 3: "üç", 4: "dört", 5: "beş", 6: "altı", 7: "yedi", 8: "sekiz", 9: "dokuz"}
_TENS = {1: "on", 2: "yirmi", 3: "otuz", 4: "kırk", 5: "elli", 6: "altmış", 7: "yetmiş", 8: "seksen", 9: "doksan"}
_VOWELS = "aeıioöuü"


def temp_delta_label(x: float) -> str:
    """Sıcaklık değişimi etiketi: +3 °C, −0,25 °C, 0 °C (gerçek eksi işareti, gereksiz sıfırlar olmadan)."""
    if abs(x) < 1e-9:
        return "0 °C"
    number = format_tr(abs(x), 2).rstrip("0").rstrip(",")
    return f"{'−' if x < 0 else '+'}{number} °C"


def tr_suffix(n: int, case: str) -> str:
    """Sayıya ses uyumuna uygun Türkçe ek.

    case: "ablative" (1990'dan, 2012'den, 2013'ten), "dative" (2009'a, 2012'ye), "locative" (2013'te, 2010'da).
    """
    value = abs(int(n))
    if value % 10:
        word = _ONES[value % 10]
    elif value % 100:
        word = _TENS[value // 10 % 10]
    else:
        word = "yüz" if value % 1000 else ("bin" if value else "sıfır")
    a = "a" if [ch for ch in word if ch in _VOWELS][-1] in "aıou" else "e"
    d = "t" if word[-1] in "çfhkpsşt" else "d"
    suffix = {"ablative": d + a + "n", "locative": d + a,
              "dative": ("y" if word[-1] in _VOWELS else "") + a}[case]
    return f"{int(n)}'{suffix}"


HISTORY_SHORT_YEARS = 5  # eğitimde bundan az yılı olan ülke-ürün serisi "kısa geçmiş" sayılır


def _span(years: list[int]) -> str:
    return f"{years[0]}–{years[-1]}" if len(years) > 1 else str(years[0])


def history_status(df: pd.DataFrame, country: str, item: str, train_end: int = TEST_START_YEAR - 1) -> dict:
    """Seçilen ülke-ürün serisinin modelin eğitim yıllarında (≤ train_end) ne kadar görüldüğü.

    level: "new_country" (ülke eğitimde hiç yok, ör. Sudan), "no_history" (ülke var, bu ürün eğitimde yok,
    ör. Austria / Sorghum), "short" (eğitimde HISTORY_SHORT_YEARS'tan az yıl, ör. Montenegro), "normal".
    """
    years = sorted(int(y) for y in df.loc[(df["Area"] == country) & (df["Item"] == item), "Year"].unique())
    train_years = [y for y in years if y <= train_end]
    if not ((df["Area"] == country) & (df["Year"] <= train_end)).any():
        level = "new_country"
    elif not train_years:
        level = "no_history"
    elif len(train_years) < HISTORY_SHORT_YEARS:
        level = "short"
    else:
        level = "normal"
    return {"level": level, "years": years, "train_years": train_years, "n_years": len(years),
            "n_train_years": len(train_years), "train_end": train_end}


def history_note(status: dict, country: str, crop: str, report: dict | None = None,
                 model_name: str | None = None) -> str | None:
    """Geçmişi kısa ya da hiç olmayan seri için kullanıcıya gösterilecek belirsizlik notu; normal seride None.

    report ve model_name verilirse yeni ülke notu, modelin hiç görülmemiş ve bilinen ülkelerdeki ortalama sapmasını
    metrics.json'dan ekler.
    """
    level, years = status["level"], status["years"]
    span = _span(years) if years else "—"
    if level == "new_country":
        note = (f"{country} eğitim verisinde hiç yok; veride yalnızca {span} yılları var. Model bu ülkeyi hiç "
                "görmedi: tahmin ürün ve iklim bilgisinden genellenir.")
        unseen = {u["model"]: u for u in (report or {}).get("unseen_country", [])}
        known = {m["model"]: m for m in (report or {}).get("models", []) if m["variant"] == "tuned"}
        if model_name in unseen and model_name in known:
            note += (f" Hiç görülmemiş ülkelerde bu modelin tahminleri ortalama "
                     f"{format_tr(unseen[model_name]['mae'], 2)} t/ha sapıyor (bilinen ülkelerde "
                     f"{format_tr(known[model_name]['mae'], 2)} t/ha); sonucu kaba bir yaklaşım olarak okuyun.")
        return note
    if level == "no_history":
        return (f"{country} / {crop} serisi eğitim yıllarında hiç yok; veride yalnızca {span} var. Model bu ülkeyi "
                "tanıyor ama bu ürünü burada hiç görmedi: tahmin diğer ülke ve ürünlerden genellenir, belirsizliği "
                "yüksektir.")
    if level == "short":
        return (f"{country} / {crop} için eğitimde yalnızca {status['n_train_years']} yıl var "
                f"({_span(status['train_years'])}). Kısa geçmiş: tahmin, uzun serilere göre daha belirsiz.")
    return None


def item_label(item: str) -> str:
    """Ürünün Türkçe adı; sözlükte yoksa ham ad."""
    return ITEM_LABELS.get(item, item)


# Hiperparametrelerin okunur adları ve değerleri (Teknik detaylar tablosu için)
_PARAM_NAMES = {
    "n_neighbors": "komşu sayısı", "p": "uzaklık", "weights": "ağırlık", "n_estimators": "ağaç sayısı",
    "max_depth": "en fazla derinlik", "min_samples_leaf": "yapraktaki en az örnek",
    "min_samples_split": "bölme için en az örnek", "max_features": "denenen öznitelik oranı",
    "alpha": "Ridge cezası (α)", "degree": "polinom derecesi", "fit_intercept": "sabit terim",
}
_PARAM_VALUES = {("p", 1): "Manhattan", ("p", 2): "Öklid", ("weights", "distance"): "uzaklığa göre",
                 ("weights", "uniform"): "eşit", ("fit_intercept", True): "var", ("fit_intercept", False): "yok"}


def format_params(params: dict) -> str:
    """{'n_neighbors': 2, 'p': 1} → 'komşu sayısı 2 · uzaklık Manhattan'. Pipeline önekleri atılır."""
    parts = []
    for key, value in params.items():
        key = key.rsplit("__", 1)[-1]
        if value is None:
            shown = "sınırsız"
        elif (key, value) in _PARAM_VALUES and not isinstance(value, float):
            shown = _PARAM_VALUES[(key, value)]
        elif isinstance(value, float):
            shown = format_tr(value, 2, grouping=False).rstrip("0").rstrip(",")
        else:
            shown = str(value)
        parts.append(f"{_PARAM_NAMES.get(key, key)} {shown}")
    return " · ".join(parts) or "—"


_TR_ORDER = str.maketrans({"Ç": "C\x7f", "ç": "c\x7f", "Ğ": "G\x7f", "ğ": "g\x7f", "İ": "I\x7f", "ı": "h\x7f",
                           "Ö": "O\x7f", "ö": "o\x7f", "Ş": "S\x7f", "ş": "s\x7f", "Ü": "U\x7f", "ü": "u\x7f"})


def items_by_turkish_name(items) -> list[str]:
    """Ürünleri Türkçe adlarının alfabetik sırasına dizer (Ç, C'den sonra; Ş, S'den sonra gelir)."""
    return sorted(items, key=lambda i: item_label(i).lower().translate(_TR_ORDER))
