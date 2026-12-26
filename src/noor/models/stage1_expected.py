"""Stage 1 - Expected-Light model (self-supervised: needs no outage labels).

Learns "how bright should this region be tonight, relative to its own recent baseline?"
from sky, moon, dust, season, holidays and the reference cities, using LightGBM
quantile regression. Output: expected q50 and an uncertainty band -> deficit z-score.
"""
from __future__ import annotations

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from noor.common import RESULTS, load_config, split_of
from noor.labels.build_labels import load_catalog

FEATURES = ["region_code", "doy_sin", "doy_cos", "orbit_phase16", "lunar", "dust_aod",
            "total_aod", "t2m_max", "clear_frac", "ramadan", "eid", "ashura", "arbaeen",
            "weekday", "ref_logR", "arbaeen_in_base", "ramadan_in_base"]
Z_SCALE = 2.563          # (q90 - q10) of a normal distribution in sigma units
MIN_SPREAD = 0.03


def _prep(df: pd.DataFrame, categories: list[str]) -> pd.DataFrame:
    X = df.copy()
    X["region_code"] = pd.Categorical(X["region_id"], categories=categories)
    return X[FEATURES]


def training_rows(df: pd.DataFrame) -> pd.Series:
    """Clear nights in the training years, away from any catalogued event."""
    cfg = load_config()
    ok = df["observable"] & df["logR"].notna() & (split_of(df["night_id"]) == "train")
    buf = pd.Timedelta(days=cfg["labels"]["negative_buffer_days"])
    near = pd.Series(False, index=df.index)
    for _, ev in load_catalog().iterrows():
        near |= (df["night_id"] >= ev["night_id"] - buf) & (df["night_id"] <= ev["night_id"] + buf)
    return ok & ~near


def fit(df: pd.DataFrame) -> dict:
    cfg = load_config()["stage1"]
    cats = sorted(df["region_id"].unique())
    rows = training_rows(df)
    X, y = _prep(df[rows], cats), df.loc[rows, "logR"]
    models = {}
    for q in cfg["quantiles"]:
        m = lgb.LGBMRegressor(objective="quantile", alpha=q, n_estimators=cfg["n_estimators"],
                              learning_rate=cfg["learning_rate"], num_leaves=cfg["num_leaves"],
                              min_child_samples=40, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.8, verbose=-1)
        m.fit(X, y, categorical_feature=["region_code"])
        models[q] = m
    bundle = {"models": models, "categories": cats, "n_train": int(rows.sum())}
    (RESULTS / "models").mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, RESULTS / "models" / "stage1.joblib")
    return bundle


def predict(df: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    out = df.copy()
    X = _prep(out, bundle["categories"])
    qs = sorted(bundle["models"])
    preds = {q: bundle["models"][q].predict(X) for q in qs}
    out["q10"], out["q50"], out["q90"] = preds[qs[0]], preds[qs[1]], preds[qs[2]]
    out["spread"] = np.maximum((out["q90"] - out["q10"]) / Z_SCALE, MIN_SPREAD) * bundle.get("z_scale", 1.0)
    out["resid"] = out["logR"] - out["q50"]
    out["z"] = out["resid"] / out["spread"]
    out.loc[~out["observable"], ["resid", "z"]] = np.nan
    return out


def calibrate(df: pd.DataFrame, bundle: dict) -> dict:
    """Rescale the uncertainty so normal validation nights have robust std(z) = 1.

    Quantile trees are usually over-confident; one scalar fitted on held-out years (never on
    the test years) fixes the z-score scale without touching the ranking of nights.
    """
    bundle = {**bundle, "z_scale": 1.0}
    pred = predict(df, bundle)
    v = pred[(split_of(pred["night_id"]) == "val") & training_rows_any_split(pred)]["z"].dropna()
    mad = 1.4826 * np.median(np.abs(v - np.median(v))) if len(v) > 50 else 1.0
    bundle["z_scale"] = float(max(mad, 0.5))
    joblib.dump(bundle, RESULTS / "models" / "stage1.joblib")
    return bundle


def training_rows_any_split(df: pd.DataFrame) -> pd.Series:
    """Clear nights away from catalogued events, in any split."""
    cfg = load_config()
    ok = df["observable"] & df["logR"].notna()
    buf = pd.Timedelta(days=cfg["labels"]["negative_buffer_days"])
    for _, ev in load_catalog().iterrows():
        ok &= ~((df["night_id"] >= ev["night_id"] - buf) & (df["night_id"] <= ev["night_id"] + buf))
    return ok


def report(df: pd.DataFrame) -> dict:
    """How well Stage 1 explains normal nights (validation years)."""
    v = df[(split_of(df["night_id"]) == "val") & df["observable"] & df["z"].notna()]
    inside = ((v["logR"] >= v["q10"]) & (v["logR"] <= v["q90"])).mean()
    return {"val_rows": int(len(v)), "val_mae_logR": float(v["resid"].abs().mean()),
            "val_coverage_q10_q90": float(inside), "val_z_std": float(v["z"].std())}
