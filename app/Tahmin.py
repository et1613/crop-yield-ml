"""Streamlit giriş sayfası: ürün verimi tahmini.  Çalıştırma:  streamlit run app/Tahmin.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import altair as alt
import pandas as pd
import streamlit as st

from app.common import country_item_selectors, model_selector, require_artifacts, require_data
from app.style import ACCENT, NEUTRAL, SLATE, card, pill, setup_page, sidebar_scope, tech_label, tr_axis
from app.utils import (MODEL_LABELS, default_inputs, extrapolation_details, extrapolation_flags, format_tr,
                       history_note, history_status, interactive_model_name, item_label, predict_yield, tr_suffix)

setup_page("Ürün Verimi Tahmini", "Ürün verimi tahmini",
           "Ülkeyi, ürünü ve koşulları seçin; hektar başına beklenen verimi geçmiş verilerle karşılaştırarak görün.")

df = require_data()
models, report = require_artifacts()

left, right = st.columns([5, 7], gap="large")

with left:
    with card("girdiler", "Koşullar", "Değerler seçilen ülke ve ürünün son yılıyla doldurulur; dilediğiniz gibi değiştirin."):
        country, item = country_item_selectors(df, "tahmin")
        defaults = default_inputs(df, country, item)
        k = f"{country}_{item}"  # ülke/ürün değişince form yeni varsayılanlarla yenilensin
        r1, r2 = st.columns(2), st.columns(2)
        inputs = {
            "Area": country,
            "Item": item,
            "Year": r1[0].number_input("Yıl", 1990, 2040, int(defaults["Year"]), key=f"y_{k}"),
            "avg_temp": r1[1].number_input("Sıcaklık (°C)", -10.0, 45.0, float(defaults["avg_temp"]),
                                           step=0.1, format="%.1f", key=f"t_{k}",
                                           help="Yıllık ortalama hava sıcaklığı."),
            "average_rain_fall_mm_per_year": r2[0].number_input(
                "Yağış (mm/yıl)", 0.0, 5000.0, float(defaults["average_rain_fall_mm_per_year"]), step=10.0,
                format="%.0f", key=f"r_{k}", help="Ülkenin uzun dönem yıllık yağış ortalaması."),
            "pesticides_tonnes": r2[1].number_input(
                "Pestisit (ton)", 0.0, 1_000_000.0, float(defaults["pesticides_tonnes"]),
                step=100.0, format="%.0f", key=f"p_{k}",
                help="Ülkede bir yılda kullanılan toplam pestisit; ürüne özel değildir."),
        }

    default_model = interactive_model_name(models)
    with st.expander("Gelişmiş: Model seçimi"):
        model_name, model = model_selector(models, report, "tahmin", default=default_model)
        why = ("sıcaklık, yağış ve pestisit değişikliklerine tepki verir ve hiç görülmemiş ülkelerde en iyi sonucu "
               "veren modeldir." if default_model == "random_forest"
               else "sıcaklık, yağış ve pestisit değişikliklerine tepki veren modeldir.")
        best = report["best_model"]
        boot = {b["model"]: b for b in report.get("bootstrap", [])}
        if best != default_model:
            same = default_model in boot and boot[default_model]["ci_low"] <= 0 <= boot[default_model]["ci_high"]
            why += (f" Çapraz doğrulamada genel en iyi model {MODEL_LABELS[best]}"
                    + ("; ikisinin testteki farkı anlamlı değil." if same else "."))
        st.caption(f"Varsayılan {MODEL_LABELS[default_model]}: {why}")
        if model_name == "knn":
            st.caption("KNN aynı ülke ve ürünün son yıllarını tekrarlar: geçmiş yıllarda biraz daha isabetlidir, "
                       "ama koşulları değiştirmek sonucu neredeyse hiç etkilemez.")

sidebar_scope(df, MODEL_LABELS[model_name])

pred = predict_yield(model, inputs)
history = df[(df["Area"] == country) & (df["Item"] == item)]
mean_yield = history["yield_t_ha"].mean()
first_year, last_year = int(history["Year"].min()), int(history["Year"].iloc[-1])
last_value = history["yield_t_ha"].iloc[-1]
diff = pred - mean_yield
pct = diff / mean_yield * 100 if mean_yield > 0 else None
crop = item_label(item)
year_max = int(report["train_ranges"]["Year"][1])
y0, y1 = report["test_years"]
status = history_status(df, country, item, train_end=year_max)
# Belirsizlik ipucu: modelin bu tür durumlardaki ortalama sapması (metrics.json)
tuned = {m["model"]: m for m in report["models"] if m["variant"] == "tuned"}
unseen = {u["model"]: u for u in report.get("unseen_country", [])}
if status["level"] == "new_country" and model_name in unseen and model_name in tuned:
    typical = (f"Hiç görülmemiş ülkelerde bu model ortalama {format_tr(unseen[model_name]['mae'], 2)} t/ha sapıyor "
               f"(bilinen ülkelerde {format_tr(tuned[model_name]['mae'], 2)} t/ha).")
elif model_name in tuned:
    typical = f"Bu model {y0}–{y1} testinde ortalama {format_tr(tuned[model_name]['mae'], 2)} t/ha sapıyor."
else:
    typical = ""

with right:
    with card("sonuc"):
        if pct is None or abs(pct) < 0.5:
            badge = pill("geçmiş ortalamayla aynı", None)
            sentence = f"Bu tahmin, {first_year}–{last_year} ortalamasıyla ({format_tr(mean_yield, 2)} t/ha) hemen hemen aynı."
        else:
            word = "yüksek" if diff > 0 else "düşük"
            badge = pill(f"%{format_tr(abs(pct), 0)} geçmiş ortalamaya göre", diff)
            sentence = (f"Bu tahmin, {country} / {crop} için {first_year}–{last_year} ortalamasından "
                        f"({format_tr(mean_yield, 2)} t/ha) %{format_tr(abs(pct), 0)} daha {word}.")
        st.markdown(
            f'<div class="hero-label">Tahmin edilen verim · {country}, {crop}, {inputs["Year"]}</div>'
            f'<div class="hero-value">{format_tr(pred, 2)}<span>t/ha</span></div>{badge}'
            f'<p class="hero-note">{sentence}</p>'
            f'<p class="hero-meta">Son gerçek değer: {format_tr(last_value, 2)} t/ha ({last_year}) · '
            f"t/ha = hektar başına ton<br>{typical}</p>",
            unsafe_allow_html=True)

    if note := history_note(status, country, crop):  # sapma sayıları sonuç kartında, burada tekrarlanmaz
        (st.info if status["level"] == "short" else st.warning)(note)

    flags = extrapolation_flags(inputs, report["train_ranges"])
    if "Year" in flags and inputs["Year"] > year_max:
        # Eğitim sonrası yılları tahmin etmek projenin amacı (test dönemi 2010–2013); ayrı ve yumuşak not
        flags.remove("Year")
        # Verinin bittiği yıldan (2013) sonrası için görünür not; test yıllarında (2010–2013) ana görünüm sade kalır
        if inputs["Year"] > int(df["Year"].max()):
            if model_name in ("knn", "tree", "random_forest"):
                # Ağaçlar ve KNN eğitim aralığı dışına ekstrapolasyon yapamaz: 2009 sonrası tüm yıllar aynı sonucu verir
                st.info(f"Model {tr_suffix(year_max, 'dative')} kadarki verilerle öğrendi ve sonraki yılları birbirinden ayırt etmez: "
                        f"{year_max} sonrasındaki her yıl için aynı tahmini verir. Yılın etkisini görmek için "
                        "Gelişmiş bölümünden Lineer Regresyon'u seçebilirsiniz.")
            else:
                st.info(f"Model {tr_suffix(year_max, 'dative')} kadarki eğilimi ileriye uzatır; yıl uzaklaştıkça tahmin belirsizleşir.")
    if flags:
        details = "\n".join(f"- {line}" for line in extrapolation_details(inputs, report["train_ranges"], flags))
        st.warning("**Bazı değerler geçmiş verinin dışında**\n\n" + details +
                   "\n\nModel bu kadar uç değerleri hiç görmedi; sonucu kaba bir yaklaşım olarak okuyun.")

    with card("gecmis", "Geçmiş verim ve tahmin"):
        points = pd.concat([
            history[["Year", "yield_t_ha"]].assign(Seri="Gerçek verim"),
            pd.DataFrame({"Year": [inputs["Year"]], "yield_t_ha": [pred], "Seri": ["Tahmin"]}),
        ])
        series = ["Gerçek verim", "Tahmin", "Geçmiş ortalama"]
        color = alt.Color("Seri:N", title=None, scale=alt.Scale(domain=series, range=[ACCENT, SLATE, NEUTRAL]))
        x = alt.X("Year:Q", title=None, scale=alt.Scale(zero=False), axis=alt.Axis(format="d", tickCount=6))
        y = alt.Y("yield_t_ha:Q", title="Verim (t/ha)", axis=tr_axis(tickCount=5))
        tip = [alt.Tooltip("Year:Q", title="Yıl"), alt.Tooltip("yield_t_ha:Q", title="t/ha", format=".2f")]
        mean_df = pd.DataFrame({"yield_t_ha": [mean_yield], "Seri": ["Geçmiş ortalama"]})
        avg = alt.Chart(mean_df).mark_rule(strokeDash=[5, 4], strokeWidth=1.5).encode(y=y, color=color)
        line = alt.Chart(points[points["Seri"] == "Gerçek verim"]).mark_line(
            point=alt.OverlayMarkDef(size=22)).encode(x, y, color, tooltip=tip)
        dot = alt.Chart(points[points["Seri"] == "Tahmin"]).mark_point(
            size=170, filled=True, shape="diamond", opacity=1).encode(x, y, color, tooltip=tip)
        st.altair_chart((avg + line + dot).properties(height=280), width="stretch")

with st.expander("Teknik detaylar"):
    tech_label("Model ve doğruluk")
    if model_name in tuned:
        m = tuned[model_name]
        st.markdown(f"Seçilen model **{MODEL_LABELS[model_name]}**. {y0}–{y1} test yıllarında tahminler gerçek "
                    f"verimden ortalama **{format_tr(m['mae'], 2)} t/ha** saptı (R² {format_tr(m['r2'], 3)}).")
    best = report["best_model"]
    if best != default_model and best in tuned:
        reason = "koşul değişikliklerine tepki verir"
        if default_model in unseen and best in unseen and unseen[default_model]["mae"] < unseen[best]["mae"]:
            reason += " ve hiç görülmemiş ülkelerde daha isabetlidir"
        st.markdown(f"Genel en iyi model, eğitim yıllarındaki çapraz doğrulama hatasına (CV RMSE) göre seçilir: "
                    f"**{MODEL_LABELS[best]}** (test sapması {format_tr(tuned[best]['mae'], 2)} t/ha). Uygulama "
                    f"varsayılan olarak {MODEL_LABELS[default_model]} kullanır, çünkü {reason} (Model karşılaştırma "
                    "sayfası).")
    naive = {b["baseline"]: b for b in report.get("baselines", [])}
    if "persistence" in naive:
        st.markdown(f"Karşılaştırma için: her ülke-ürünün son verimini aynen tekrarlamak (naif tahmin) ortalama "
                    f"{format_tr(naive['persistence']['mae'], 2)} t/ha sapıyor. Bilinen ülkelerde kısa vadede bu "
                    "basit tahmini geçmek zordur; modelin katkısı koşullara tepki vermesi ve yeni ülkelere genellemesidir.")
    st.markdown(f"Modeller {int(report['train_ranges']['Year'][0])}–{y0 - 1} verisiyle eğitildi ve hiç görmedikleri "
                f"{y0}–{y1} yıllarında sınandı. Ayrıntılar Model karşılaştırma sayfasında.")
    tech_label("Yıl etkisi")
    st.markdown(f"Karar ağacı, Random Forest ve KNN eğitim yıllarının ({tr_suffix(year_max, 'dative')} kadar) ötesine eğilim uzatmaz; "
                f"{year_max} sonrasındaki tüm yıllar için aynı tahmini verir. Lineer ve polinom model eğilimi uzatır.")
    tech_label("Uç değer kontrolü")
    st.markdown("Girilen sayılar eğitim verisindeki en küçük ve en büyük değerlerle karşılaştırılır; dışında "
                "kalanlar uyarı olarak gösterilir. Verim negatif olamayacağı için tahmin en az 0'dır.")
