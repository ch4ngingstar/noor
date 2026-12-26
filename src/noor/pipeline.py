"""One command for the whole AI pipeline:  python -m noor.pipeline

raw Earth Engine rows -> features -> Stage 1 -> context -> labels -> synthetic outages
-> Stage 2 (4 models) -> evaluation (metrics, CIs, timing, ablation, detection limit,
error audit, anomaly review list) -> predictions for the web app.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from noor.common import DATA, RESULTS, split_of
from noor.evaluate.metrics import bootstrap_ci, detection_limit, inference_time, scores
from noor.features.build_features import add_context, base_features, load_raw, save
from noor.labels.build_labels import build_labels, label_summary
from noor.models import stage1_expected as s1
from noor.models import stage2_classifier as s2
from noor.models import stage3_supply as s3
from noor.models.synthetic import generate_all


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def evaluate(models: dict, sets: dict) -> tuple[pd.DataFrame, str]:
    rows = []
    for name, m in models.items():
        for part in ["val", "test_real_strict", "test_real", "test_syn"]:
            d = sets[part]
            if len(d) == 0:
                continue
            p, yhat = m.proba(d), m.predict(d)
            r = {"model": name, "set": part, "threshold": m.threshold, **scores(d["label"], p, yhat)}
            if part.startswith("test_real") and d["label"].sum() > 0:
                r["f1_ci95"] = bootstrap_ci(d, p, yhat, "f1")
                r["recall_ci95"] = bootstrap_ci(d, p, yhat, "recall")
            rows.append(r)
            if part != "val" and name != "M0_rule":                 # alert-mode operating point
                ya = m.predict(d, alert=True)
                rows.append({"model": name, "set": part + "_alert", "threshold": m.threshold_alert,
                             **scores(d["label"], p, ya)})
        t = inference_time(m, sets["val"])
        rows.append({"model": name, "set": "timing", **t})
    table = pd.DataFrame(rows)
    val = table[(table["set"] == "val")].set_index("model")["f1"]
    best = val.drop("M0_rule", errors="ignore").idxmax()
    return table, best


def ablation(sets: dict) -> pd.DataFrame:
    rows = []
    variants = {"all features": s2.FEATURES}
    for group, cols in s2.FEATURE_GROUPS.items():
        variants[f"without {group}"] = [f for f in s2.FEATURES if f not in cols]
    for label, feats in variants.items():
        m = s2.CalibratedModel("M3_lightgbm", s2.make_models(1.0)["M3_lightgbm"], feats)
        pw = max(1.0, (sets["train"]["label"] == 0).sum() / max(1, sets["train"]["label"].sum()))
        m.model.set_params(scale_pos_weight=pw)
        m.fit(sets["train"], sets["val"])
        r = {"variant": label}
        for part in ["val", "test_real", "test_syn"]:
            d = sets[part]
            if len(d) and d["label"].nunique() > 1:
                r[f"{part}_f1"] = scores(d["label"], m.proba(d), m.predict(d))["f1"]
        rows.append(r)
    return pd.DataFrame(rows)


def weather_explained(pred: pd.DataFrame) -> pd.DataFrame:
    """How many false alarms fall on nights with a news-verified dust storm or dense fog
    (same governorate, that night or the next)? Compared with how often any normal night
    is a weather night - the 'lift' says whether weather really drives the false alarms."""
    path = DATA / "labels" / "weather_nights.csv"
    if not path.exists():
        return pd.DataFrame()
    w = pd.read_csv(path, encoding="utf-8-sig")
    keys = set()
    for _, r in w.iterrows():
        n = pd.Timestamp(r["night_id"])
        for g in str(r["governorates"]).split(";"):
            for d in (n - pd.Timedelta(days=1), n):        # storm in the evening or the morning after
                keys.add((d, g.strip(), r["type"]))
    hit = {(d, g) for d, g, _ in keys}
    p = pred[pred["label"] == 0].copy()
    p["weather"] = [(n, g) in hit for n, g in zip(p["night_id"], p["region_id"])]
    rows = []
    for part, d in [("all", p)] + [(s, p[p["split"] == s]) for s in ["train", "val", "test"]]:
        fa = d[d["status"] == "Outage"]
        if len(d) == 0:
            continue
        base = d["weather"].mean()
        rows.append({"split": part, "normal_nights": len(d), "false_alarms": len(fa),
                     "false_alarms_on_weather_nights": int(fa["weather"].sum()),
                     "share": round(fa["weather"].mean(), 4) if len(fa) else np.nan,
                     "base_rate": round(base, 5),
                     "lift": round(fa["weather"].mean() / base, 1) if len(fa) and base else np.nan})
    return pd.DataFrame(rows)


def predictions(df: pd.DataFrame, model) -> pd.DataFrame:
    g = df[df["rtype"] == "gov"].copy()
    g["prob_outage"] = np.nan
    ok = g["observable"] & g["z"].notna()
    g.loc[ok, "prob_outage"] = model.proba(g[ok])
    g["status"] = np.where(~ok, "Unobservable",
                           np.where(g["prob_outage"] >= model.threshold, "Outage", "Normal"))
    g["light_delivered_pct"] = 100 * np.minimum(np.exp(g["resid"]), 1.0)
    normal_dark = g[g["label"] == 0].groupby("region_id")["dark_frac"].median()
    g["excess_dark"] = (g["dark_frac"] - g["region_id"].map(normal_dark)).clip(lower=0)
    meta = DATA / "raw" / "regions_meta.csv"
    if meta.exists():
        pop = pd.read_csv(meta).set_index("region_id")["population"]
        g["population"] = g["region_id"].map(pop)
        g["people_in_dark_est"] = (g["population"] * g["excess_dark"]).round()
    keep = ["night_id", "region_id", "name", "name_ar", "zone", "split", "observable", "clear_frac",
            "logR", "q10", "q50", "q90", "z", "dark_frac", "ref_z", "diff_z", "n_other_dark",
            "t2m_max", "dust_aod", "label", "event_id", "prob_outage", "status",
            "light_delivered_pct", "excess_dark", "population", "people_in_dark_est"]
    return g[[c for c in keep if c in g.columns]]


def event_check(pred: pd.DataFrame) -> pd.DataFrame:
    """Case-study table: what the model saw around every catalogued event (D-1, D, D+1).

    Events with unknown timing are NOT used in the metrics (that would let the satellite
    grade itself); they are reported here so a human can read them.
    """
    from noor.labels.build_labels import load_catalog, visible_at_overpass
    rows = []
    for _, ev in load_catalog().iterrows():
        vis = visible_at_overpass(ev)
        for off in (-1, 0, 1):
            n = ev["night_id"] + pd.Timedelta(days=off)
            d = pred[(pred["night_id"] == n) & pred["region_id"].isin(ev["governorates"])]
            obs = d[d["observable"]]
            rows.append({"event_id": ev["event_id"], "confidence": ev["confidence"], "visible": vis,
                         "night": n.date(), "offset": off, "govs_observable": f"{len(obs)}/{len(d)}",
                         "median_light_pct": round(float(np.exp(obs["logR"]).median() * 100), 1) if len(obs) else np.nan,
                         "median_z": round(float(obs["z"].median()), 2) if len(obs) else np.nan,
                         "flagged_outage": int((obs["status"] == "Outage").sum())})
    return pd.DataFrame(rows)


def review_list(df: pd.DataFrame, top: int = 60) -> pd.DataFrame:
    """Active labeling: strongest unexplained anomalies to verify in the news.

    Only train/val years: verifying nights the model itself flagged in the TEST years and
    then scoring the model on them would bias the test in the model's favour.
    """
    g = df[(df["rtype"] == "gov") & df["observable"] & (df["event_id"] == "") & (df["split"] != "test")]
    hit = g[(g["z"] < -3) & (g["dark_frac"] >= 0.25)]           # big deficit AND real dark area
    nights = (hit.groupby("night_id")
              .agg(n_govs=("region_id", "size"), min_z=("z", "min"), mean_dark=("dark_frac", "mean"),
                   max_dust=("dust_aod", "max"), govs=("name", lambda s: ", ".join(sorted(s))))
              .assign(score=lambda x: x["n_govs"] * x["mean_dark"])
              .sort_values("score", ascending=False).head(top).reset_index())
    nights["verdict"] = ""            # fill in: outage / dust / cloud-edge / unknown + source URL
    return nights


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    log("loading raw Earth Engine rows")
    base = base_features(load_raw())
    log(f"base features: {base.shape}, observable {base['observable'].mean():.2%}")

    log("Stage 1: expected-light model (self-supervised)")
    bundle = s1.fit(base)
    bundle = s1.calibrate(base, bundle)
    df = s1.predict(base, bundle)
    s1_report = {"n_train": bundle["n_train"], "z_scale": bundle["z_scale"], **s1.report(df)}
    log(f"Stage 1 report: {s1_report}")

    df = add_context(df)
    df["label_strict"] = build_labels(df, include_audit=False)["label"].to_numpy()
    df = build_labels(df)
    df["split"] = split_of(df["night_id"]).to_numpy()
    log("labels per split:\n" + label_summary(df).to_string())
    save(df, "features")

    log("synthetic outages")
    syn = generate_all(df)
    log(f"synthetic rows: {len(syn)}, positives: {int((syn['label'] == 1).sum())}")

    sets = s2.assemble(df, syn)
    log("set sizes: " + ", ".join(f"{k}={len(v)} (pos {int(v['label'].sum())})" for k, v in sets.items()))
    log("Stage 2: training M0-M3")
    models = s2.train_all(sets)
    s2.save(models)

    log("evaluation")
    table, best = evaluate(models, sets)
    table.to_csv(RESULTS / "model_comparison.csv", index=False)
    log(f"best model on validation: {best}")
    abl = ablation(sets)
    abl.to_csv(RESULTS / "ablation.csv", index=False)
    det = detection_limit(models[best], sets["test_syn"])
    det.to_csv(RESULTS / "detection_limit.csv", index=False)

    tr = sets["test_real"].copy()
    if len(tr):
        tr["prob"], tr["pred"] = models[best].proba(tr), models[best].predict(tr)
        tr[tr["pred"] != tr["label"]].to_csv(RESULTS / "errors_test.csv", index=False)

    review_list(df).to_csv(RESULTS / "anomalies_for_review.csv", index=False)
    pred = predictions(df, models[best])
    pred.to_parquet(RESULTS / "predictions.parquet", index=False)
    ec = event_check(pred)
    ec.to_csv(RESULTS / "event_check.csv", index=False)
    log("event check\n" + ec.to_string(index=False))
    wx = weather_explained(pred)
    wx.to_csv(RESULTS / "weather_false_alarms.csv", index=False)
    log("false alarms on news-verified dust/fog nights\n" + wx.to_string(index=False))

    log("Stage 3: supply estimator (night lights -> MW)")
    s3_res = s3.run(df)
    s3.figure(s3_res)
    log("Stage 3 ablation\n" + pd.DataFrame(s3_res["ablation"]).round(3).to_string(index=False))

    imp = pd.Series(models["M3_lightgbm"].model.booster_.feature_importance("gain"),
                    index=s2.FEATURES).sort_values(ascending=False)
    imp.to_csv(RESULTS / "feature_importance.csv", header=["gain"])

    summary = {"stage1": s1_report, "best_model": best,
               "label_counts": {k: {"rows": len(v), "positives": int(v["label"].sum())} for k, v in sets.items()},
               "results": json.loads(table.to_json(orient="records")),
               "stage3_supply": s3_res["final"], "weather_false_alarms": wx.to_dict("records")}
    (RESULTS / "metrics.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    view = table[table["set"] != "timing"][
        ["model", "set", "n", "positives", "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]]
    log("RESULTS\n" + view.round(3).to_string(index=False))
    log("timing\n" + table[table["set"] == "timing"][["model", "ms_per_country_night", "ms_per_row"]].round(3).to_string(index=False))
    log("ablation\n" + abl.round(3).to_string(index=False))
    log("detection limit\n" + det.to_string(index=False))


if __name__ == "__main__":
    main()
