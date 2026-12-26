"""NOOR web app:  streamlit run app/streamlit_app.py"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RES, DATA = ROOT / "results", ROOT / "data"

st.set_page_config(page_title="NOOR · Iraq outages from space", page_icon="🛰️", layout="wide")

TXT = {
    "en": {"title": "NOOR: Measuring Iraq's Power Outages from Space",
           "sub": "NASA Black Marble night lights (Suomi-NPP, ~01:30 local) + a two-stage AI model",
           "night": "Night (local evening date)", "gov": "Governorate",
           "tabs": ["🗺 Night map", "⚡ Grid supply (MW)", "📈 Timeline", "🏆 Reliability index",
                    "🌡 People & heat", "🧪 Model lab", "📚 Event catalog"],
           "grid": "Iraq's federal grid on this night, estimated from space",
           "vs30": "vs. previous 30 nights",
           "Outage": "Outage", "Normal": "Normal", "Unobservable": "Unobservable (cloud)",
           "nodata": "NASA has no usable image of Iraq for this night (a gap in the satellite record, not cloud). "
                     "Pick another night.",
           "prob": "Outage probability", "people": "People in darkened areas (est.)",
           "before": "Previous night", "after": "Selected night", "lang": "العربية"},
    "ar": {"title": "نور: قياس انقطاعات الكهرباء في العراق من الفضاء",
           "sub": "أضواء الليل من القمر الصناعي (ناسا، حوالي 01:30) + نموذج ذكاء اصطناعي من مرحلتين",
           "night": "الليلة (تاريخ المساء)", "gov": "المحافظة",
           "tabs": ["🗺 خريطة الليلة", "⚡ إنتاج المنظومة (ميغاواط)", "📈 السلسلة الزمنية", "🏆 مؤشر الموثوقية",
                    "🌡 السكان والحرارة", "🧪 مختبر النموذج", "📚 سجل الأحداث"],
           "grid": "المنظومة الاتحادية في هذه الليلة، تقدير من الفضاء",
           "vs30": "مقارنة بالليالي الثلاثين السابقة",
           "Outage": "انقطاع", "Normal": "طبيعي", "Unobservable": "غير مرئي (غيوم)",
           "nodata": "ما موجودة صورة صالحة للعراق من ناسا بهذه الليلة (فجوة ببيانات القمر الصناعي، مو غيوم). "
                     "اختار ليلة ثانية.",
           "prob": "احتمال الانقطاع", "people": "السكان في المناطق المظلمة (تقدير)",
           "before": "الليلة السابقة", "after": "الليلة المختارة", "lang": "English"},
}
COLORS = {"Outage": "#d1495b", "Normal": "#2a9d8f", "Unobservable": "#b8b8b8"}


@st.cache_data
def load_all(stamp: float):            # stamp = newest results file -> cache refreshes after a rerun
    pred = pd.read_parquet(RES / "predictions.parquet")
    pred["night_id"] = pd.to_datetime(pred["night_id"])
    # A night where almost no pixel in the whole country is clear is a missing satellite image, not cloud
    # (it happens in August too, and for the newest nights before NASA publishes them).
    country_clear = pred.groupby("night_id")["clear_frac"].transform("mean")
    pred["no_data"] = country_clear.fillna(0) < 0.02
    geo = json.loads((DATA / "boundaries" / "irq_adm1.geojson").read_text(encoding="utf-8"))
    metrics = json.loads((RES / "metrics.json").read_text(encoding="utf-8")) if (RES / "metrics.json").exists() else {}
    tables = {n: pd.read_csv(RES / f"{n}.csv") for n in
              ["model_comparison", "ablation", "detection_limit", "feature_importance", "anomalies_for_review",
               "event_check"]
              if (RES / f"{n}.csv").exists()}
    catalog = pd.read_csv(DATA / "labels" / "event_catalog.csv")
    s3 = {}
    if (RES / "stage3_supply.json").exists():
        s3 = {"res": json.loads((RES / "stage3_supply.json").read_text(encoding="utf-8")),
              "nightly": pd.read_csv(RES / "stage3_nightly_estimate.csv", index_col=0, parse_dates=True),
              "monthly": pd.read_csv(RES / "stage3_monthly_estimate.csv", index_col=0, parse_dates=True),
              "points": pd.read_csv(RES / "stage3_points.csv", parse_dates=["date"])}
    return pred, geo, metrics, tables, catalog, s3


if not (RES / "predictions.parquet").exists():
    st.error("No results yet. Run the pipeline first:  python -m noor.pipeline")
    st.stop()

pred, geo, metrics, tables, catalog, s3 = load_all(
    max(p.stat().st_mtime for p in list(RES.glob("*.*")) + [DATA / "labels" / "event_catalog.csv"]))
lang = st.sidebar.radio("Language / اللغة", ["en", "ar"], format_func=lambda x: "English" if x == "en" else "العربية")
T = TXT[lang]
if lang == "ar":
    st.markdown("<style>.main, .stMarkdown, h1, h2, h3 {direction: rtl; text-align: right;}</style>",
                unsafe_allow_html=True)

st.title(T["title"])
st.caption(T["sub"])

nights = sorted(pred.loc[~pred["no_data"], "night_id"].unique())
default = pd.Timestamp("2026-03-04") if pd.Timestamp("2026-03-04") in set(nights) else nights[-1]
night = pd.Timestamp(st.sidebar.date_input(T["night"], value=default, min_value=nights[0], max_value=nights[-1]))
names = pred.drop_duplicates("region_id").set_index("region_id")
name_col = "name_ar" if lang == "ar" else "name"
gov = st.sidebar.selectbox(T["gov"], names.index.tolist(),
                           index=names.index.tolist().index("IQ-BG"), format_func=lambda r: names.loc[r, name_col])
st.sidebar.markdown("---")
st.sidebar.caption("Data: NASA VNP46A2 v002 via Google Earth Engine · Labels: Iraq Grid Event Catalog")

if s3:
    ne = s3["nightly"]["estimated_mw"]
    near = ne[(ne.index >= night - pd.Timedelta(days=3)) & (ne.index <= night + pd.Timedelta(days=3))]
    if len(near):
        mw = near.iloc[np.argmin(np.abs((near.index - night).days))]
        prev = ne[(ne.index < night - pd.Timedelta(days=3)) & (ne.index >= night - pd.Timedelta(days=33))].median()
        err = s3["res"]["final"]["loo_mape_pct"]
        h1, h2 = st.columns([2, 3])
        h1.metric(T["grid"], f"≈ {mw / 1000:.1f} thousand MW",
                  delta=f"{100 * (mw / prev - 1):+.1f}% {T['vs30']}" if prev == prev else None)
        h2.caption(f"Stage 3 supply estimator: night lights of 15 federal governorates → MW, calibrated on "
                   f"{s3['res']['n_readings_used']} news-verified production readings. Typical error ±{err:.0f}% "
                   f"(leave-one-out). Kurdistan has its own grid and is not included.")

# ?view=grid (map, grid, timeline, reliability, people, lab, catalog) opens that tab first: shareable links
KEYS = ["map", "grid", "timeline", "reliability", "people", "lab", "catalog"]
view = st.query_params.get("view", "map")
order = [view] + [k for k in KEYS if k != view] if view in KEYS else KEYS
_t = dict(zip(order, st.tabs([T["tabs"][KEYS.index(k)] for k in order])))
tabs = [_t[k] for k in KEYS]

# ------------------------------------------------------------------ 1. night map
with tabs[0]:
    day = pred[pred["night_id"] == night].copy()
    if day.empty or day["no_data"].all():
        st.warning(T["nodata"])
    else:
        day["status_t"] = day["status"].map(lambda s: T[s])
        day["label_name"] = day[name_col]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric(T["Outage"], int((day["status"] == "Outage").sum()))
        c2.metric(T["Normal"], int((day["status"] == "Normal").sum()))
        c3.metric(T["Unobservable"], int((day["status"] == "Unobservable").sum()))
        if "people_in_dark_est" in day:
            c4.metric(T["people"], f"{day.loc[day.status == 'Outage', 'people_in_dark_est'].sum() / 1e6:.2f} M")
        fig = px.choropleth_map(day, geojson=geo, locations="region_id", featureidkey="properties.shapeISO",
                                color="status", color_discrete_map=COLORS, hover_name="label_name",
                                hover_data={"prob_outage": ":.2f", "light_delivered_pct": ":.0f",
                                            "clear_frac": ":.2f", "region_id": False, "status": True},
                                map_style="carto-darkmatter", center={"lat": 33.2, "lon": 43.7}, zoom=4.6,
                                opacity=0.65, height=560)
        fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), legend_title_text="")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(day[["label_name", "status_t", "prob_outage", "light_delivered_pct", "dark_frac", "z",
                          "clear_frac"]].sort_values("prob_outage", ascending=False)
                     .rename(columns={"label_name": T["gov"], "status_t": "status", "prob_outage": T["prob"]}),
                     hide_index=True, use_container_width=True)
        gibs = ("https://gibs.earthdata.nasa.gov/wms/epsg4326/best/wms.cgi?SERVICE=WMS&REQUEST=GetMap&VERSION=1.3.0"
                "&LAYERS=VIIRS_SNPP_DayNightBand_At_Sensor_Radiance&CRS=EPSG:4326&BBOX=29,38.5,37.5,48.8"
                "&WIDTH=800&HEIGHT=660&FORMAT=image/jpeg&TIME={d}")
        a, b = st.columns(2)
        a.image(gibs.format(d=(night - pd.Timedelta(days=1)).strftime("%Y-%m-%d")),
                caption=f"{T['before']} · {(night - pd.Timedelta(days=1)).date()}")
        b.image(gibs.format(d=night.strftime("%Y-%m-%d")), caption=f"{T['after']} · {night.date()}")
        st.caption("Raw NASA imagery (not moon-corrected) for visual comparison; the model uses the corrected product.")

# ------------------------------------------------------------------ 1b. grid supply (Stage 3)
with tabs[1]:
    if not s3:
        st.info("Run Stage 3 first:  python -m noor.models.stage3_supply")
    else:
        r, mon, pts = s3["res"], s3["monthly"], s3["points"]
        f = r["final"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Leave-one-out R²", f"{f['loo_r2']:.2f}")
        c2.metric("Typical error", f"±{f['loo_mape_pct']:.1f}%  (≈{f['loo_mae_mw']:,.0f} MW)")
        c3.metric("Unseen years 2024-26", f"±{f['test_mape_pct']:.1f}%",
                  help="fitted only on readings up to 2023, scored on 2024-2026")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=mon.index, y=mon["estimated_mw"], name="estimated from night lights (monthly)",
                                 line=dict(color="#ff3426")))
        u = pts[pts["used"]]
        fig.add_trace(go.Scatter(x=u["date"], y=u["value"], mode="markers", name="reported (news-verified)",
                                 marker=dict(color="#fff4ef", size=9),
                                 text=u["time_note"].fillna(""), hovertemplate="%{x|%Y-%m-%d}: %{y:,} MW<br>%{text}"))
        x = pts[~pts["used"]]
        fig.add_trace(go.Scatter(x=x["date"], y=x["value"], mode="markers", name="reported, not used (annual / intraday)",
                                 marker=dict(color="rgba(0,0,0,0)", size=9, line=dict(color="#999", width=1.5))))
        fig.add_vline(x=night, line_dash="dot", line_color="grey")
        fig.update_layout(height=470, template="plotly_dark", yaxis_title="MW", margin=dict(l=10, r=10, t=30, b=10),
                          title="Iraq federal grid production: satellite estimate vs official figures")
        st.plotly_chart(fig, use_container_width=True)
        a, b = st.columns(2)
        a.subheader("Model comparison (ablation)")
        a.dataframe(pd.DataFrame(r["ablation"]).round(3), hide_index=True, use_container_width=True)
        a.caption("Only 'lights + season' keeps a positive R² on years it never saw; a pure time trend fails.")
        b.subheader("Do the lights fall when MW is lost?")
        b.dataframe(pd.DataFrame(r["shocks"]), hide_index=True, use_container_width=True)
        b.caption("Light index, 7 nights after vs. the week before each ministry-reported loss.")

# ------------------------------------------------------------------ 2. timeline
with tabs[2]:
    span = st.slider("Days around the selected night", 15, 365, 60)
    g = pred[(pred["region_id"] == gov) & (pred["night_id"].between(night - pd.Timedelta(days=span),
                                                                     night + pd.Timedelta(days=span)))]
    g = g[g["observable"]]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=g["night_id"], y=np.exp(g["q90"]), line=dict(width=0), showlegend=False))
    fig.add_trace(go.Scatter(x=g["night_id"], y=np.exp(g["q10"]), fill="tonexty", line=dict(width=0),
                             fillcolor="rgba(42,157,143,0.2)", name="expected range (Stage 1)"))
    fig.add_trace(go.Scatter(x=g["night_id"], y=np.exp(g["logR"]), mode="lines+markers",
                             marker=dict(size=4), line=dict(color="#e9c46a"), name="observed light ratio"))
    out = g[g["status"] == "Outage"]
    fig.add_trace(go.Scatter(x=out["night_id"], y=np.exp(out["logR"]), mode="markers",
                             marker=dict(size=11, color=COLORS["Outage"], symbol="x"), name="AI: outage"))
    ev = g[g["label"] == 1]
    fig.add_trace(go.Scatter(x=ev["night_id"], y=np.exp(ev["logR"]), mode="markers",
                             marker=dict(size=15, color="rgba(0,0,0,0)", line=dict(color="white", width=2)),
                             name="catalogued event"))
    fig.add_vline(x=night, line_dash="dot", line_color="grey")
    fig.update_layout(height=460, yaxis_title="tonight ÷ normal", template="plotly_dark",
                      margin=dict(l=10, r=10, t=30, b=10), title=names.loc[gov, name_col])
    st.plotly_chart(fig, use_container_width=True)

# ------------------------------------------------------------------ 3. reliability index
with tabs[3]:
    p = pred[pred["observable"]].copy()
    p["month"] = p["night_id"].dt.to_period("M").dt.to_timestamp()
    lri = p.groupby(["month", "region_id"])["light_delivered_pct"].mean().reset_index()
    lri["gov"] = lri["region_id"].map(names[name_col])
    recent = lri[lri["month"] >= lri["month"].max() - pd.DateOffset(months=23)]
    heat = recent.pivot(index="gov", columns="month", values="light_delivered_pct")
    fig = px.imshow(heat, color_continuous_scale="RdYlGn", zmin=60, zmax=100, aspect="auto",
                    labels=dict(color="% of expected light"))
    fig.update_layout(height=560, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)
    year = lri[lri["month"] >= lri["month"].max() - pd.DateOffset(months=11)]
    rank = year.groupby("gov")["light_delivered_pct"].mean().sort_values().round(1)
    st.subheader("Last 12 months: Lights Reliability Index (lowest = most under-served)")
    st.bar_chart(rank, horizontal=True)

# ------------------------------------------------------------------ 4. people & heat
with tabs[4]:
    d = pred[pred["night_id"] == night].copy()
    if "people_in_dark_est" not in d:
        st.info("Population layer not extracted yet (run: python -m noor.extract.gee_lights meta).")
    else:
        hot = d[(d["status"] == "Outage")]
        tot = hot["people_in_dark_est"].sum()
        tmax = hot["t2m_max"].max() if len(hot) else np.nan
        st.metric(T["people"], f"{tot / 1e6:.2f} million",
                  help="population × share of grid-lit area that went dark beyond normal")
        if len(hot) and not np.isnan(tmax):
            st.markdown(f"### ≈ {tot / 1e6:.1f} million people without grid power, daytime max up to {tmax:.0f} °C")
        st.dataframe(d[[name_col, "status", "population", "excess_dark", "people_in_dark_est", "t2m_max"]]
                     .sort_values("people_in_dark_est", ascending=False), hide_index=True, use_container_width=True)

# ------------------------------------------------------------------ 5. model lab
with tabs[5]:
    if metrics:
        st.markdown(f"**Best model (chosen on validation):** `{metrics.get('best_model')}`")
        st.json(metrics.get("label_counts", {}), expanded=False)
    if "model_comparison" in tables:
        mc = tables["model_comparison"]
        st.subheader("Model comparison")
        st.dataframe(mc[mc["set"] != "timing"][["model", "set", "n", "positives", "accuracy", "precision",
                                                "recall", "f1", "roc_auc", "pr_auc"]].round(3),
                     hide_index=True, use_container_width=True)
        st.subheader("Inference time")
        st.dataframe(mc[mc["set"] == "timing"][["model", "ms_per_country_night", "ms_per_row"]].round(3),
                     hide_index=True)
    if "detection_limit" in tables:
        st.subheader("Detection limit: recall vs outage severity (synthetic test)")
        dl = tables["detection_limit"]
        st.plotly_chart(px.bar(dl, x="bin", y="detected", text_auto=".0%", range_y=[0, 1],
                               labels={"bin": "darkening = affected share × light lost", "detected": "recall"}),
                        use_container_width=True)
    c1, c2 = st.columns(2)
    if "ablation" in tables:
        c1.subheader("Ablation (LightGBM F1)")
        c1.dataframe(tables["ablation"].round(3), hide_index=True)
    if "feature_importance" in tables:
        c2.subheader("Feature importance (gain)")
        fi = tables["feature_importance"].rename(columns={tables["feature_importance"].columns[0]: "feature"})
        c2.bar_chart(fi.set_index("feature")["gain"].head(12), horizontal=True)
    st.subheader("Live inference")
    if not ((RES / "models" / "stage2.joblib").is_file()
            and (DATA / "processed" / "features.parquet").is_file()):
        st.info("Showing recorded predictions. Run `python -m noor.pipeline` locally to enable live inference.")
    elif st.button("Run the model on the selected night now"):
        import joblib
        from noor.features.build_features import load
        models = joblib.load(RES / "models" / "stage2.joblib")
        m = models[metrics.get("best_model", "M3_lightgbm")]
        feats = load("features")
        x = feats[(feats["night_id"] == night) & (feats["rtype"] == "gov") & feats["observable"]]
        t = time.perf_counter()
        p = m.proba(x) if len(x) else []
        ms = 1000 * (time.perf_counter() - t)
        st.success(f"Scored {len(x)} governorates in {ms:.1f} ms")

# ------------------------------------------------------------------ 6. catalog
with tabs[6]:
    st.dataframe(catalog, hide_index=True, use_container_width=True)
    if "event_check" in tables:
        st.subheader("What the satellite saw around each event (night before / of / after)")
        st.dataframe(tables["event_check"], hide_index=True, use_container_width=True)
    if "anomalies_for_review" in tables:
        st.subheader("Unexplained anomalies to verify (active-labeling loop)")
        st.dataframe(tables["anomalies_for_review"], hide_index=True, use_container_width=True)
    st.download_button("Download all predictions (CSV)", pred.to_csv(index=False).encode("utf-8"),
                       "noor_predictions.csv", "text/csv")
