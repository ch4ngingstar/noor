"""Evaluation: metrics with bootstrap CIs, inference time, ablation, detection limit."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score)


def scores(y, p, yhat) -> dict:
    y, p, yhat = np.asarray(y), np.asarray(p), np.asarray(yhat)
    both = len(np.unique(y)) == 2
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return {
        "n": int(len(y)), "positives": int(y.sum()),
        "accuracy": accuracy_score(y, yhat),
        "precision": precision_score(y, yhat, zero_division=0),
        "recall": recall_score(y, yhat, zero_division=0),
        "f1": f1_score(y, yhat, zero_division=0),
        "roc_auc": roc_auc_score(y, p) if both else np.nan,
        "pr_auc": average_precision_score(y, p) if both else np.nan,
        "brier": brier_score_loss(y, p) if both else np.nan,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def bootstrap_ci(df: pd.DataFrame, p, yhat, metric: str, n_boot: int = 500, seed: int = 0):
    """95 % CI, resampling whole NIGHTS (rows of one night are not independent)."""
    rng = np.random.default_rng(seed)
    d = df[["night_id", "label"]].copy()
    d["p"], d["yhat"] = p, yhat
    nights = d["night_id"].unique()
    groups = {n: g for n, g in d.groupby("night_id")}
    vals = []
    for _ in range(n_boot):
        sample = pd.concat([groups[n] for n in rng.choice(nights, len(nights), replace=True)])
        if sample["label"].nunique() < 2 and metric in ("roc_auc", "pr_auc"):
            continue
        vals.append(scores(sample["label"], sample["p"], sample["yhat"])[metric])
    if not vals:
        return (np.nan, np.nan)
    return tuple(np.nanpercentile(vals, [2.5, 97.5]))


def inference_time(model, df: pd.DataFrame, repeats: int = 200) -> dict:
    """Median latency for one whole-country night (18 governorates) and per row."""
    night = df.groupby("night_id").filter(lambda g: len(g) >= 10)
    sample = night[night["night_id"] == night["night_id"].iloc[0]] if len(night) else df.head(18)
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        model.proba(sample)
        times.append(time.perf_counter() - t)
    ms = 1000 * float(np.median(times))
    return {"ms_per_country_night": ms, "rows": int(len(sample)), "ms_per_row": ms / max(1, len(sample))}


def detection_limit(model, syn_test: pd.DataFrame, bins=(0, .1, .2, .3, .4, .5, .6, .7, .8, 1.0)) -> pd.DataFrame:
    """Recall as a function of effective darkening a*k on synthetic test outages."""
    d = syn_test[syn_test["syn_a"] > 0].copy()
    d["severity"] = d["syn_a"] * d["syn_k"]
    d["flag"] = model.predict(d)
    d["bin"] = pd.cut(d["severity"], bins=list(bins), include_lowest=True)
    return d.groupby("bin", observed=True).agg(n=("flag", "size"), detected=("flag", "mean")).reset_index()
