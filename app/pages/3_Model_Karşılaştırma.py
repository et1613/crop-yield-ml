"""Model karşılaştırma: hangi model, hangi durumda ne kadar isabetli; teknik ayrıntılar en altta."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import altair as alt
import pandas as pd
import streamlit as st

from app.common import require_artifacts, require_data, test_predictions
from app.style import ACCENT, INK, MUTED, NEUTRAL, SECONDARY, SERIES, card, footnote, setup_page, sidebar_scope, stat, \
    stats, takeaway, tech_label, tr_axis
from app.utils import MODEL_LABELS, NAIVE_LABELS, format_params, format_tr, interactive_model_name, item_label
from src.config import FIGURES_DIR

setup_page("Model Karşılaştırma", "Model karşılaştırma",
           "Beş yöntemin hiç görmedikleri yıllarda ve hiç görmedikleri ülkelerde ne kadar isabetli olduğunu, "
           "basit bir naif tahminle birlikte karşılaştırır.")

models, report = require_artifacts()
y0, y1 = report["test_years"]
best = report["best_model"]
app_model = interactive_model_name(models)
sidebar_scope(require_data(), MODEL_LABELS[app_model])

table = pd.DataFrame(report["models"])
table["Model"] = table["model"].map(MODEL_LABELS)
tuned = table[table["variant"] == "tuned"].set_index("model").sort_values("mae")
naive = {b["baseline"]: b for b in report.get("baselines", [])}
unseen = {r["model"]: r for r in report.get("unseen_country", [])}
unseen_models = {m: r for m, r in unseen.items() if m in MODEL_LABELS}
KNOWN, NEW = "Bilinen ülkeler, gelecek yıllar", "Hiç görülmemiş ülkeler"

# --- Özet ---------------------------------------------------------------------------------------
known_best = tuned["mae"].idxmin()
parts = [f"Bilinen ülke ve ürünlerde {y0}–{y1} yıllarını tahmin ederken en düşük sapma "
         f"<b>{MODEL_LABELS[known_best]}</b> modelinde (ortalama {format_tr(tuned.loc[known_best, 'mae'], 2)} t/ha)."]
if "persistence" in naive:
    p_mae = naive["persistence"]["mae"]
    gap = p_mae - tuned.loc[known_best, "mae"]
    relation = "aynı düzeyde" if abs(gap) < 0.1 else ("daha da iyi" if gap < 0 else "daha kötü")
    parts.append(f"Her ülke-ürünün son verimini aynen tekrarlayan naif tahmin ({format_tr(p_mae, 2)} t/ha) de "
                 f"{relation}: geçmişi bilinen bir seriyi kısa vadede tahmin ederken bu basit yöntemi geçmek zor.")
if unseen_models:
    u_best = min(unseen_models, key=lambda m: unseen_models[m]["mae"])
    text = (f"Hiç görülmemiş ülkelerde ise en iyisi <b>{MODEL_LABELS[u_best]}</b> "
            f"({format_tr(unseen_models[u_best]['mae'], 2)} t/ha")
    if "item_mean" in unseen:
        text += f"; naif ürün ortalaması {format_tr(unseen['item_mean']['mae'], 2)} t/ha"
    parts.append(text + ").")
    if u_best == app_model:
        parts.append(f"Uygulama bu yüzden {MODEL_LABELS[app_model]} kullanır; koşullara tepki veren en isabetli "
                     "model de odur.")
takeaway(" ".join(parts))

def note(text: str) -> str:
    return f'<div class="k" style="margin-top:0.35rem">{text}</div>'


# İki ayrı rol: genel en iyi model eğitim yıllarındaki çapraz doğrulamayla seçilir; uygulama ise koşullara tepki veren
# modeli kullanır. İkisi farklıysa ikisi de gösterilir.
boxes = []
if best != app_model:
    boxes.append(stat("Çapraz doğrulamada en iyi", MODEL_LABELS[best], "",
                      note("Eğitim yıllarındaki doğrulamayla seçildi; koşullara neredeyse tepki vermez.")
                      if best == "knn" else note("Eğitim yıllarındaki doğrulamayla seçildi.")))
boxes.append(stat("Uygulamanın modeli", MODEL_LABELS[app_model], "",
                  note("Tahmin ve senaryo sayfalarında; sıcaklık, yağış ve pestisite tepki verir.")))
if app_model in tuned.index:
    new_text = (f" Hiç görülmemiş ülkelerde {format_tr(unseen[app_model]['mae'], 2)} t/ha." if app_model in unseen else "")
    boxes.append(stat(f"{MODEL_LABELS[app_model]} · ortalama sapma", format_tr(tuned.loc[app_model, "mae"], 2), "t/ha",
                      note(f"Bilinen ülkeler, {y0}–{y1}.{new_text}")))
stats(*boxes)

scenario = st.segmented_control("Durum", [KNOWN, NEW] if unseen_models else [KNOWN], default=KNOWN,
                                key="cmp_scenario", label_visibility="collapsed") or KNOWN
if scenario == KNOWN:
    rows = [{"Ad": MODEL_LABELS[m], "mae": r["mae"], "naif": False} for m, r in tuned.iterrows()]
    if "persistence" in naive:
        rows.append({"Ad": NAIVE_LABELS["persistence"], "mae": naive["persistence"]["mae"], "naif": True})
    hint = f"Bilinen ülkeler, {y0}–{y1}: modeller bu yılları hiç görmeden tahmin etti."
else:
    rows = [{"Ad": MODEL_LABELS[m], "mae": r["mae"], "naif": False} for m, r in unseen_models.items()]
    if "item_mean" in unseen:
        rows.append({"Ad": NAIVE_LABELS["item_mean"], "mae": unseen["item_mean"]["mae"], "naif": True})
    hint = "Yeni ülkeler: her seferinde ülkelerin beşte biri eğitimden tamamen çıkarılıp tahmin edildi."
bars = pd.DataFrame(rows).sort_values("mae").reset_index(drop=True)
winner = bars.loc[~bars["naif"], "mae"].idxmin()
bars["Durum"] = ["Naif tahmin" if is_naive else ("En iyi model" if i == winner else "Diğer modeller")
                 for i, is_naive in zip(bars.index, bars["naif"])]
bars["Etiket"] = bars["mae"].map(lambda v: format_tr(v, 2))

left, right = st.columns([1, 1.2], gap="large")
with left:
    with card("sapma", "Ortalama sapma (t/ha)", hint + " Kısa çubuk daha iyi; turuncu en iyi model, açık gri naif tahmin."):
        base = alt.Chart(bars).encode(
            y=alt.Y("Ad:N", title=None, sort=list(bars["Ad"]), axis=alt.Axis(labelLimit=230)),
            x=alt.X("mae:Q", title=None, axis=None,  # değerler çubuk uçlarında yazılı; sağda etiket payı
                    scale=alt.Scale(domain=[0, bars["mae"].max() * 1.45])))
        chart = base.mark_bar(height=20).encode(
            color=alt.Color("Durum:N", legend=None,
                            scale=alt.Scale(domain=["En iyi model", "Diğer modeller", "Naif tahmin"],
                                            range=[ACCENT, SECONDARY, NEUTRAL])),
            tooltip=[alt.Tooltip("Ad:N", title="Yöntem"), alt.Tooltip("mae:Q", title="Ortalama sapma (t/ha)", format=".2f")],
        ) + base.mark_text(align="left", dx=6, fontSize=12, color=INK).encode(text="Etiket:N")
        st.altair_chart(chart.properties(height=250), width="stretch")
with right:
    with card("tablo", "Özet tablo", "Ortalama sapma (t/ha), bilinen ve hiç görülmemiş ülkelerde. Naif satır, "
                                    "modellerin geçmesi gereken çıtadır: bilinen ülkede son yılın verimi, yeni "
                                    "ülkede ürün ortalaması."):
        simple = pd.DataFrame({
            # Dar ekranda sığması için tabloda kısa ad (README ile aynı)
            "Model": [{"poly_ridge": "Polinom + Ridge"}.get(m, MODEL_LABELS[m]) for m in tuned.index],
            "Bilinen ülke": [tuned.loc[m, "mae"] for m in tuned.index],
            "Yeni ülke": [unseen[m]["mae"] if m in unseen else None for m in tuned.index],
        })
        if "persistence" in naive:
            simple.loc[len(simple)] = ["Naif tahmin", naive["persistence"]["mae"],
                                       unseen["item_mean"]["mae"] if "item_mean" in unseen else None]
        for col in ["Bilinen ülke", "Yeni ülke"]:
            simple[col] = simple[col].map(lambda v: "—" if v is None or pd.isna(v) else format_tr(v, 2))
        # Sayılar Türkçe ondalıkla metin olarak biçimlenir; sayı sütunu olduğu için sağa hizalanır.
        # Sütun genişlikleri 390 px telefonda da üç sütunun yan kaydırmadan sığacağı biçimde sabit.
        st.dataframe(simple, hide_index=True, width="stretch", column_config={
            "Model": st.column_config.TextColumn(width=150),
            "Bilinen ülke": st.column_config.TextColumn(
                "Bilinen", width=75, alignment="right",
                help=f"Bilinen ülkeler: {y0}–{y1} test yıllarında ortalama mutlak sapma (MAE). Naif: son yılın verimi."),
            "Yeni ülke": st.column_config.TextColumn(
                width=85, alignment="right",
                help="Hiç görülmemiş ülkeler: ülkeye göre gruplanmış 5 katlı çapraz doğrulamada ortalama mutlak "
                     "sapma (MAE). Naif: ürün ortalaması."),
        })

# --- Değerlendirme ayrıntısı: üç ölçüt, aşırı öğrenme kontrolü, tahmin–gerçek --------------------
SHORT = {"poly_ridge": "Polinom + Ridge"}  # dar ekranda tablo ve eksen etiketleri için


def cv_text(row) -> str:
    if row.get("cv_rmse") is None or pd.isna(row.get("cv_rmse")):
        return "—"
    std = row.get("cv_rmse_std")
    spread = f" ± {format_tr(std, 2)}" if std is not None and not pd.isna(std) else ""
    return format_tr(row["cv_rmse"], 2) + spread


with card("olcut", f"Üç ölçüt birlikte (test, {y0}–{y1})",
          "R² modelin verimdeki değişimin ne kadarını açıkladığıdır; 1'e yaklaştıkça iyi. MAE ortalama sapma, "
          "RMSE ise büyük hataları daha çok cezalandıran sapmadır (ikisi de t/ha, küçük olan iyi). CV RMSE, eğitim "
          "yıllarındaki 5 katlı çapraz doğrulamanın ortalaması ve katlar arası yayılımıdır (±); en iyi model bu "
          "ölçüte göre seçildi."):
    by_rmse = tuned.sort_values("rmse")
    metrics_df = pd.DataFrame({
        "Model": [SHORT.get(m, MODEL_LABELS[m]) for m in by_rmse.index],
        "R²": [format_tr(r["r2"], 3) for _, r in by_rmse.iterrows()],
        "MAE (t/ha)": [format_tr(r["mae"], 2) for _, r in by_rmse.iterrows()],
        "RMSE (t/ha)": [format_tr(r["rmse"], 2) for _, r in by_rmse.iterrows()],
        "CV RMSE": [cv_text(r) for _, r in by_rmse.iterrows()],
    })
    if "persistence" in naive:
        p = naive["persistence"]
        metrics_df.loc[len(metrics_df)] = ["Naif tahmin", format_tr(p["r2"], 3), format_tr(p["mae"], 2),
                                           format_tr(p["rmse"], 2), "—"]
    # Katlar eşleştirilmiş (aynı yıllar): ortalamalar yakın olsa da kat kat karşılaştırma farkın tutarlı olup olmadığını söyler
    if best != app_model and all(len(tuned.loc[m].get("cv_fold_rmse") or []) == 5 for m in (best, app_model)):
        wins = sum(a < b for a, b in zip(tuned.loc[best, "cv_fold_rmse"], tuned.loc[app_model, "cv_fold_rmse"]))
        st.markdown(f'<p class="card-hint">Katlar aynı yılları kullandığı için kat kat karşılaştırılabilir: '
                    f'{MODEL_LABELS[best]} beş katın {wins} tanesinde {MODEL_LABELS[app_model]} modelinden düşük '
                    'hata verdi.</p>', unsafe_allow_html=True)
    # Dar sütunlar: telefonda ilk dört sütun görünür, CV sütunu yana kaydırılarak okunur
    right_cols = {c: st.column_config.TextColumn(alignment="right", width=w)
                  for c, w in [("R²", 55), ("MAE (t/ha)", 80), ("RMSE (t/ha)", 85)]}
    st.dataframe(metrics_df, hide_index=True, width="stretch", column_config={
        "Model": st.column_config.TextColumn(width=125), **right_cols,
        "CV RMSE": st.column_config.TextColumn(alignment="right", width=95,
                                               help="Eğitim yılları içinde 5 kat: ortalama ± standart sapma")})

has_train = "train_rmse" in tuned.columns and tuned["train_rmse"].notna().all()
if has_train:
    fit = tuned.sort_values("rmse")
    memorize = [m for m, r in fit.iterrows() if r["train_rmse"] < 0.25 * r["rmse"]]
    close = [m for m, r in fit.iterrows() if r["train_rmse"] > 0.75 * r["rmse"]]
    names = lambda ms: ", ".join(MODEL_LABELS[m] for m in ms)
    sentences = []
    if memorize:
        top = max(fit.loc[memorize, "train_rmse"])
        sentences.append(f"{names(memorize)} eğitim verisini neredeyse ezberliyor (eğitimde RMSE en fazla "
                         f"{format_tr(top, 2)} t/ha); testteki hata bunun çok üstünde. Yine de bu modeller testte "
                         "en iyiler arasında: test yıllarındaki kayıtlar aynı ülke-ürünün eğitimdeki yıllarına çok "
                         "benzediği için ezber burada işe yarıyor. Hiç görülmemiş ülkelerde bu avantaj kalkar.")
    if close:
        sentences.append(f"{names(close)} için iki hata birbirine yakın: ezber yok, ama ikisi de yüksek. Bu, "
                         "modelin veriyi yeterince açıklayamadığını (yetersiz öğrenme) gösterir.")
    with card("ezber", "Aşırı öğrenme kontrolü: eğitim ve test hatası",
              "Aynı modelin eğitim yıllarındaki ve hiç görmediği test yıllarındaki RMSE'si (t/ha). Aradaki boşluk "
              "ne kadar büyükse model eğitim verisine o kadar özgü öğrenmiş, yani ezberlemiştir."):
        gap = pd.concat([
            pd.DataFrame({"Model": [SHORT.get(m, MODEL_LABELS[m]) for m in fit.index], "Veri": "Eğitim",
                          "rmse": fit["train_rmse"].to_numpy()}),
            pd.DataFrame({"Model": [SHORT.get(m, MODEL_LABELS[m]) for m in fit.index], "Veri": "Test",
                          "rmse": fit["rmse"].to_numpy()}),
        ])
        gap["Etiket"] = gap["rmse"].map(lambda v: format_tr(v, 2))
        order = [SHORT.get(m, MODEL_LABELS[m]) for m in fit.index]
        # Her model için iki çubuk yan yana (yOffset): üstte eğitim, altta test
        enc = dict(y=alt.Y("Model:N", title=None, sort=order, axis=alt.Axis(labelLimit=200, labelFontSize=12,
                                                                             labelColor=INK)),
                   yOffset=alt.YOffset("Veri:N", sort=["Eğitim", "Test"]),
                   x=alt.X("rmse:Q", title="RMSE (t/ha)", axis=tr_axis(tickCount=5),
                           scale=alt.Scale(domain=[0, gap["rmse"].max() * 1.2])))
        bars_gap = alt.Chart(gap).mark_bar(height=12).encode(
            **enc, color=alt.Color("Veri:N", title=None, sort=["Eğitim", "Test"],
                                   scale=alt.Scale(domain=["Eğitim", "Test"], range=[NEUTRAL, ACCENT])),
            tooltip=[alt.Tooltip("Model:N"), alt.Tooltip("Veri:N"), alt.Tooltip("rmse:Q", title="RMSE (t/ha)", format=".3f")])
        labels_gap = alt.Chart(gap).mark_text(align="left", dx=4, fontSize=11, color=MUTED).encode(**enc, text="Etiket:N")
        st.altair_chart(alt.layer(bars_gap, labels_gap).properties(height=alt.Step(15)), width="stretch")
        if sentences:
            st.markdown(f'<p class="card-hint" style="margin-top:0.6rem">{" ".join(sentences)}</p>',
                        unsafe_allow_html=True)

with card("dagilim", f"Tahmin ve gerçek değer (test, {y0}–{y1})",
          "Her nokta bir ülke-ürün-yıl kaydı. Noktalar kesikli köşegene ne kadar yakınsa tahmin o kadar isabetli. "
          "Eksenler logaritmik: düşük ve yüksek verimli ürünler aynı grafikte okunsun diye."):
    choices = [m for m in tuned.index if m in models]
    default_pick = best if best in choices else choices[0]
    pick = st.selectbox("Model", choices, index=choices.index(default_pick), format_func=MODEL_LABELS.get,
                        key="cmp_scatter_model")
    pts = test_predictions(pick, models[pick])
    pts["Ürün"] = pts["Item"].map(item_label)
    lo_v = max(min(pts["actual"].min(), pts["pred"].min()), 0.05)
    hi_v = max(pts["actual"].max(), pts["pred"].max())
    scale = alt.Scale(type="log", domain=[lo_v, hi_v], nice=False)
    ticks = [v for v in (0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100) if lo_v <= v <= hi_v]
    diag = alt.Chart(pd.DataFrame({"v": [lo_v, hi_v]})).mark_line(color=MUTED, strokeDash=[5, 4], strokeWidth=1.2).encode(
        x=alt.X("v:Q", scale=scale), y=alt.Y("v:Q", scale=scale))
    dots = alt.Chart(pts).mark_circle(size=18, opacity=0.55).encode(
        x=alt.X("actual:Q", title="Gerçek verim (t/ha)", scale=scale, axis=tr_axis(values=ticks, grid=True)),
        y=alt.Y("pred:Q", title="Tahmin (t/ha)", scale=scale, axis=tr_axis(values=ticks)),
        color=alt.Color("Ürün:N", title=None, scale=alt.Scale(range=SERIES), legend=alt.Legend(columns=4)),
        tooltip=[alt.Tooltip("Area:N", title="Ülke"), alt.Tooltip("Ürün:N"), alt.Tooltip("Year:Q", title="Yıl"),
                 alt.Tooltip("actual:Q", title="Gerçek (t/ha)", format=".2f"),
                 alt.Tooltip("pred:Q", title="Tahmin (t/ha)", format=".2f")])
    st.altair_chart(alt.layer(diag, dots).properties(height=380), width="stretch")
    r = tuned.loc[pick]
    st.markdown(f'<p class="card-hint">{MODEL_LABELS[pick]}: R² {format_tr(r["r2"], 3)} · ortalama sapma '
                f'{format_tr(r["mae"], 2)} t/ha · {format_tr(len(pts), 0)} kayıt.</p>', unsafe_allow_html=True)

with card("urun", f"Hangi üründe ne kadar sapma? ({MODEL_LABELS[best]}, bilinen ülkeler)",
          "Patates, manyok gibi yüksek verimli yumru ürünlerde sapma doğal olarak daha büyük."):
    per_item = pd.DataFrame(report["per_item"]).assign(Ürün=lambda d: d["Item"].map(item_label),
                                                       Etiket=lambda d: d["mae"].map(lambda v: format_tr(v, 2)))
    per_item = per_item.sort_values("mae", ascending=False)
    item_base = alt.Chart(per_item).encode(
        y=alt.Y("Ürün:N", title=None, sort="-x"),
        x=alt.X("mae:Q", title="Ortalama sapma (t/ha)", axis=tr_axis(tickCount=5),
                scale=alt.Scale(domain=[0, per_item["mae"].max() * 1.15])))
    item_chart = item_base.mark_bar(color=ACCENT, height=16).encode(
        tooltip=[alt.Tooltip("Ürün:N"), alt.Tooltip("mae:Q", title="Ortalama sapma (t/ha)", format=".2f"),
                 alt.Tooltip("n:Q", title="Test kaydı")]
    ) + item_base.mark_text(align="left", dx=5, fontSize=11, color="#5F6861").encode(text="Etiket:N")
    st.altair_chart(item_chart.properties(height=300), width="stretch")

footnote(f"Modeller {int(report['train_ranges']['Year'][0])}–{y0 - 1} verisiyle eğitildi. Model seçimi yalnızca bu "
         f"yıllar içindeki doğrulamayla yapıldı; {y0}–{y1} test yılları en sonda, bütün modeller için bir kez kullanıldı.")

# --- Teknik detaylar ------------------------------------------------------------------------------
FIGURES = {
    "Hatalar": (["residuals"], "Hata, verim büyüdükçe genişliyor (huni şekli). Ortalama hata pozitif: modeller artan trendin gerisinde kalıyor."),
    "Permütasyon önemi": (["permutation_importance"], "Test setinde bir kolon karıştırılınca hatanın ne kadar arttığı. KNN'de sıcaklık, yağış ve pestisitin etkisi sıfıra yakın: tahmini neredeyse yalnızca ülke ve ürün belirliyor. Random Forest koşullara da tepki veriyor; ama yağış ve pestisit ülke düzeyinde olduğu için bu önem kısmen 'hangi ülke' bilgisidir. Yılın önemi sıfır: test yıllarının hepsi eğitimden sonra olduğu için ağaçlar ve KNN onları birbirinden ayırt etmiyor."),
    "Öznitelik önemi": (["feature_importance"], "Random Forest'ın impurity tabanlı önemi (eğitim verisinden). En belirleyici bilgi ürün tipi. Soldaki grafik one-hot kolonları ham özniteliğe göre toplar; impurity önemi sürekli değişkenlere yatkın olduğu için permütasyon önemiyle birlikte okunmalı."),
    "Doğrulama eğrileri": (["val_knn_k", "val_tree_depth"], "KNN'de küçük k ezberler, büyük k aşırı düzleştirir; ağaçta derinlik arttıkça eğitim hatası sıfıra iner ama doğrulama hatası bir noktadan sonra iyileşmez."),
    "Karar ağacı": (["tree_depth3"], "Derinliği 3 ile sınırlı ağaç: ilk bölmeler ürün tipine göre. Yapraklardaki değerler log(1 + verim) cinsinden."),
    "Aralık dışı": (["extrapolation"], "Türkiye / Buğday, diğer girişler 2013 değerinde. Ağaç ve orman eğitim aralığının dışında sabit tahmin verir; lineer ve polinom model çizgiyi sınırsız uzatır. KNN iklim girdisine neredeyse tepki vermez."),
}
WIDE = {"tree_depth3", "extrapolation", "feature_importance"}  # yatay geniş grafikler tam genişlikte
NAMES = {**MODEL_LABELS, **NAIVE_LABELS}

with st.expander("Teknik detaylar"):
    tech_label("Değerlendirme yöntemi")
    st.markdown(f"Zamansal ayrım: eğitim 1990–{y0 - 1}, test {y0}–{y1}. Hiperparametreler yalnızca eğitim yılları "
                "içinde, yıl sınırına uyan 5 katlı zaman serisi çapraz doğrulamasıyla (CV) seçildi; ölçüt RMSE. "
                f"**En iyi model de CV RMSE'ye göre seçilir** (sonuç: {MODEL_LABELS[best]}); test yılları seçimden "
                "sonra, bütün modellerin son ölçümü için bir kez kullanılır. Hedef log ölçekte öğrenilir, tahmin "
                "t/ha'ya geri çevrilir.")

    tech_label("Tüm metrikler (varsayılan ve optimize, test)")
    full = table.assign(Varyant=table["variant"].map({"default": "Varsayılan", "tuned": "Optimize"}))
    full["cv_rmse"] = pd.to_numeric(full["cv_rmse"], errors="coerce")
    extra = [c for c in ["cv_rmse_std", "train_r2", "train_rmse"] if c in full.columns]  # eski metrics.json'da yok
    st.dataframe(
        full.sort_values(["rmse"])[["Model", "Varyant", "r2", "mae", "rmse", "cv_rmse", *extra, "fit_seconds"]],
        hide_index=True, width="stretch",
        column_config={
            "r2": st.column_config.NumberColumn("R²", format="%.3f"),
            "mae": st.column_config.NumberColumn("MAE (t/ha)", format="%.3f"),
            "rmse": st.column_config.NumberColumn("RMSE (t/ha)", format="%.3f"),
            "cv_rmse": st.column_config.NumberColumn("CV RMSE", format="%.3f", help="Eğitim yılları içinde, 5 kat"),
            "cv_rmse_std": st.column_config.NumberColumn("CV ±", format="%.3f", help="5 katın RMSE'lerinin standart sapması"),
            "train_r2": st.column_config.NumberColumn("Eğitim R²", format="%.3f"),
            "train_rmse": st.column_config.NumberColumn("Eğitim RMSE", format="%.3f"),
            "fit_seconds": st.column_config.NumberColumn("Eğitim süresi (sn)", format="%.1f"),
        })

    if naive:
        tech_label("Naif karşılaştırma tahminleri (test)")
        naive_df = pd.DataFrame(report["baselines"]).assign(Tahmin=lambda d: d["baseline"].map(NAMES))
        st.dataframe(naive_df[["Tahmin", "r2", "mae", "rmse"]], hide_index=True, width="stretch", column_config={
            "r2": st.column_config.NumberColumn("R²", format="%.3f"),
            "mae": st.column_config.NumberColumn("MAE (t/ha)", format="%.3f"),
            "rmse": st.column_config.NumberColumn("RMSE (t/ha)", format="%.3f")})
        st.caption("Makine öğrenmesi kullanmayan tahminler; yalnızca eğitim yıllarının verimleri kullanılır. "
                   "Geçmişi olmayan seriler için ürün ortalamasına düşülür. KNN'in tahmini, aynı serinin son iki "
                   "eğitim yılının ortalamasına çok yakındır; naif tahminle başa baş olmasının nedeni budur.")

    if report.get("bootstrap"):
        tech_label("Fark anlamlı mı? (eşleştirilmiş blok bootstrap)")
        boot = pd.DataFrame(report["bootstrap"])

        def verdict(r):
            if r["ci_low"] > 0:
                return f"{MODEL_LABELS[best]} anlamlı biçimde daha iyi"
            if r["ci_high"] < 0:
                return f"{MODEL_LABELS[best]} anlamlı biçimde daha kötü"
            return "ayırt edilemez"

        boot = boot.assign(Model=boot["model"].map(NAMES), Aralık=[
            f"[{format_tr(lo, 3)}; {format_tr(hi, 3)}]" for lo, hi in zip(boot["ci_low"], boot["ci_high"])],
            Sonuç=boot.apply(verdict, axis=1))
        st.dataframe(boot[["Model", "rmse_diff", "Aralık", "Sonuç"]], hide_index=True, width="stretch", column_config={
            "rmse_diff": st.column_config.NumberColumn(f"RMSE farkı (model − {MODEL_LABELS[best]})", format="%+.3f"),
            "Aralık": st.column_config.TextColumn("%95 güven aralığı")})
        st.caption("Test seti, ülke-ürün serileri yerine konarak 2.000 kez yeniden örneklendi; iki model her örnekte "
                   "aynı satırlarla ölçüldü. Pozitif fark: model en iyiden kötü. Aralık 0'ı içeriyorsa fark ayırt edilemez.")

    if report.get("per_year"):
        tech_label("Yıllara göre hata (eğitimden uzaklaştıkça)")
        per_year = pd.DataFrame(report["per_year"]).assign(Model=lambda d: d["model"].map(NAMES))
        order = list(per_year.groupby("Model")["rmse"].mean().sort_values().index)
        year_chart = alt.Chart(per_year).mark_line(point=True).encode(
            x=alt.X("year:O", title=None),
            y=alt.Y("rmse:Q", title="RMSE (t/ha)", axis=tr_axis(tickCount=5)),
            color=alt.Color("Model:N", title=None, sort=order, legend=alt.Legend(orient="bottom", columns=3)),
            strokeDash=alt.condition(alt.FieldOneOfPredicate("model", list(NAIVE_LABELS)), alt.value([5, 4]),
                                     alt.value([1, 0])),
            tooltip=[alt.Tooltip("Model:N"), alt.Tooltip("year:O", title="Yıl"),
                     alt.Tooltip("rmse:Q", title="RMSE", format=".3f")],
        ).properties(height=260)
        st.altair_chart(year_chart, width="stretch")
        st.caption("Bütün yöntemlerin hatası yıl ilerledikçe büyüyor: verim artmaya devam ediyor, ama ağaçlar ve KNN "
                   "eğitimde görmedikleri seviyelere çıkamıyor. Kesikli çizgi naif tahmin.")

    if unseen:
        tech_label("Hiç görülmemiş ülkeler (ülkeye göre gruplanmış CV)")
        unseen_df = pd.DataFrame(report["unseen_country"]).assign(Model=lambda d: d["model"].map(NAMES))
        st.dataframe(unseen_df.sort_values("rmse")[["Model", "r2", "mae", "rmse"]], hide_index=True, width="stretch",
                     column_config={"r2": st.column_config.NumberColumn("R²", format="%.3f"),
                                    "mae": st.column_config.NumberColumn("MAE (t/ha)", format="%.3f"),
                                    "rmse": st.column_config.NumberColumn("RMSE (t/ha)", format="%.3f")})
        st.caption("GroupKFold (5 kat, tüm yıllar): her katta ülkelerin yaklaşık beşte biri eğitimden tamamen çıkarıldı. "
                   "Seri geçmişi olmadığı için KNN'in 'son yıllara bakma' yolu kapanır; ürün, iklim ve pestisitten "
                   "genelleyebilen model öne çıkar.")

    pivot = table.pivot(index="model", columns="variant", values="rmse")
    gain = ((pivot["default"] - pivot["tuned"]) / pivot["default"] * 100)
    top_gain = gain.idxmax()
    tech_label("Varsayılan ve optimize (test RMSE)")
    variant_chart = alt.Chart(full).mark_bar(height=10).encode(
        y=alt.Y("Model:N", title=None, sort=alt.EncodingSortField("rmse", op="min")),
        yOffset=alt.YOffset("Varyant:N", sort=["Varsayılan", "Optimize"]),
        x=alt.X("rmse:Q", title="Test RMSE (t/ha)", axis=tr_axis(tickCount=5)),
        color=alt.Color("Varyant:N", title=None,
                        scale=alt.Scale(domain=["Varsayılan", "Optimize"], range=[SERIES[2], ACCENT])),
        tooltip=["Model", "Varyant", alt.Tooltip("rmse:Q", format=".3f", title="RMSE")],
    ).properties(height=240)
    st.altair_chart(variant_chart, width="stretch")
    st.caption(f"Optimizasyon en çok {MODEL_LABELS[top_gain]} modelini iyileştirdi (%{format_tr(gain[top_gain], 1)}). "
               "Optimize bir model testte biraz daha kötü çıkabilir: arama eğitim yıllarındaki hatayı küçültür, "
               "test dönemini garanti etmez.")

    tech_label("Seçilen hiperparametreler")
    tuned_rows = table[table["variant"] == "tuned"]
    defaults = {r["model"]: r["best_params"] for r in report["models"] if r["variant"] == "default"}
    params = tuned_rows[["Model"]].assign(
        Seçilen=tuned_rows["best_params"].map(format_params),
        Varsayılan=[format_params(defaults[m]) if m in defaults else "—" for m in tuned_rows["model"]],
        CV=pd.to_numeric(tuned_rows["cv_rmse"], errors="coerce"))
    st.dataframe(params.sort_values("CV"), hide_index=True, width="stretch", column_config={
        "CV": st.column_config.NumberColumn("CV RMSE", format="%.3f")})

    if report["split_comparison"]:
        tech_label("Rastgele ve zamansal ayrım")
        split = pd.DataFrame(report["split_comparison"])
        wide = split.pivot(index="model", columns="split", values=["r2", "rmse"])
        wide.columns = [f"{m}_{s}" for m, s in wide.columns]
        wide = wide.reset_index()
        wide["Model"] = wide["model"].map(MODEL_LABELS)
        st.dataframe(wide[["Model", "r2_random", "r2_temporal", "rmse_random", "rmse_temporal"]], hide_index=True,
                     width="stretch", column_config={
                         "r2_random": st.column_config.NumberColumn("R² rastgele", format="%.3f"),
                         "r2_temporal": st.column_config.NumberColumn("R² zamansal", format="%.3f"),
                         "rmse_random": st.column_config.NumberColumn("RMSE rastgele", format="%.3f"),
                         "rmse_temporal": st.column_config.NumberColumn("RMSE zamansal", format="%.3f")})
        k = wide.set_index("model").loc[best]
        st.caption(f"Rastgele ayrımda aynı ülke-ürünün komşu yılları hem eğitimde hem testte olduğu için hata "
                   f"olduğundan düşük görünür ({MODEL_LABELS[best]}: {format_tr(k['rmse_random'], 2)} yerine "
                   f"{format_tr(k['rmse_temporal'], 2)} t/ha). Zamansal ayrım geleceği tahmin etmeyi dürüstçe ölçer.")

    available = {name: spec for name, spec in FIGURES.items()
                 if all((FIGURES_DIR / f"{s}.png").exists() for s in spec[0])}
    if available:
        tech_label("Analiz grafikleri")
        choice = st.segmented_control("Grafik", list(available), default=list(available)[0],
                                      key="figure_choice", label_visibility="collapsed")
        stems, caption = available[choice or list(available)[0]]
        if stems[0] in WIDE:
            st.image(str(FIGURES_DIR / f"{stems[0]}.png"), width="stretch")
        else:
            cols = st.columns(2)  # tek grafik de yarım genişlikte: oranlar tutarlı kalsın
            for col, stem in zip(cols, stems):
                col.image(str(FIGURES_DIR / f"{stem}.png"), width="stretch")
        st.caption(caption)
