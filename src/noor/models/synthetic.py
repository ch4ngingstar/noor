"""Synthetic Outage Generator.

Takes REAL normal nights (real sky, moon, dust) and switches off part of a governorate's
grid-lit area, in a way that is consistent with the per-pixel histogram we extracted:

  a = share of the governorate's web pixels affected
  k = share of each affected pixel's light that disappears (generators keep 1-k)

  ratio  R'  = R * (1 - a*k)
  hist   H'  = (1-a) * H  +  a * shift(H, log2(1-k))

Single-governorate, grid-zone (cascade) and national events are generated, then the
cross-region context features are recomputed for the whole night. Used for training and
validation only; the final test uses real events.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from noor.common import load_config, split_of
from noor.features.build_features import add_context, hist_cols, histogram_features


def shift_hist(H: np.ndarray, delta_log2: np.ndarray) -> np.ndarray:
    """Move each row's histogram mass by delta (in log2 units, negative = darker)."""
    h = load_config()["histogram"]
    w = (h["hi"] - h["lo"]) / h["n_bins"]
    nb = H.shape[1]
    out = np.zeros_like(H)
    s = delta_log2 / w                                   # shift in bins (float, per row)
    lo, frac = np.floor(s).astype(int), s - np.floor(s)
    idx = np.arange(nb)
    for r in range(H.shape[0]):
        for part, off in ((1 - frac[r], lo[r]), (frac[r], lo[r] + 1)):
            tgt = np.clip(idx + off, 0, nb - 1)
            np.add.at(out[r], tgt, H[r] * part)
    return out


def _eligible_nights(df: pd.DataFrame, split: str) -> np.ndarray:
    gov = df[(df["rtype"] == "gov") & (split_of(df["night_id"]) == split)]
    stats = gov.groupby("night_id").agg(n_obs=("observable", "sum"),
                                         med_z=("z", "median"),
                                         any_event=("label", lambda s: (s != 0).sum()))
    ok = (stats["n_obs"] >= 12) & (stats["med_z"] > -1) & (stats["any_event"] <= 18 - stats["n_obs"])
    return stats.index[ok].to_numpy()


def generate(df: pd.DataFrame, split: str, n_nights: int, rng: np.random.Generator) -> pd.DataFrame:
    cfg = load_config()
    sc, lab = cfg["synthetic"], cfg["labels"]
    zones = sorted({v["zone"] for v in cfg["governorates"].values()})
    federal = [k for k, v in cfg["governorates"].items() if v["zone"] != "Kurdistan"]
    nights = _eligible_nights(df, split)
    if len(nights) == 0:
        return pd.DataFrame()
    pick = rng.choice(nights, size=min(n_nights, len(nights)), replace=False)
    pats, probs = zip(*sc["patterns"].items())
    hc = hist_cols()
    out = []
    for i, night in enumerate(pick):
        block = df[df["night_id"] == night].copy()
        obs_gov = block[(block["rtype"] == "gov") & block["observable"]]["region_id"].tolist()
        pattern = rng.choice(pats, p=np.array(probs) / sum(probs))
        if pattern == "single":
            targets = [rng.choice(obs_gov)]
        elif pattern == "zone":
            z = rng.choice(zones)
            targets = [g for g in obs_gov if cfg["governorates"][g]["zone"] == z] or [rng.choice(obs_gov)]
        else:
            targets = [g for g in obs_gov if g in federal]
        k = rng.uniform(*sc["k_range"])
        a0 = rng.uniform(*sc["a_range"])
        m = block["region_id"].isin(targets).to_numpy()
        n = int(m.sum())
        a = np.clip(a0 + rng.normal(0, 0.08, n), 0.02, 1.0) if pattern != "single" else np.array([a0])
        kk = np.clip(k + rng.normal(0, 0.05, n), 0.05, 0.99)

        H = block.loc[m, hc].to_numpy(float)
        Hs = shift_hist(H, np.log2(1 - kk))
        block.loc[m, hc] = (1 - a)[:, None] * H + a[:, None] * Hs
        block.loc[m, "logR"] = block.loc[m, "logR"] + np.log(1 - a * kk)
        block["syn_a"], block["syn_k"] = 0.0, 0.0
        block.loc[m, "syn_a"], block.loc[m, "syn_k"] = a, kk
        block = histogram_features(block)
        block["resid"] = block["logR"] - block["q50"]
        block["z"] = block["resid"] / block["spread"]
        block.loc[~block["observable"], ["resid", "z"]] = np.nan
        block = add_context(block)
        positive = (block["syn_a"] >= lab["min_affected_share"]) & (block["syn_k"] >= 0.5)
        block["label"] = np.where(block["rtype"] == "gov", np.where(block["observable"], positive.astype(int), -1), -1)
        block["is_synthetic"] = 1
        block["syn_id"] = f"{split}-{i:05d}-{pattern}"
        out.append(block[block["rtype"] == "gov"])
    return pd.concat(out, ignore_index=True)


def generate_all(df: pd.DataFrame) -> pd.DataFrame:
    sc = load_config()["synthetic"]
    rng = np.random.default_rng(sc["seed"])
    parts = [generate(df, s, n, rng) for s, n in sc["nights_per_split"].items()]
    syn = pd.concat([p for p in parts if len(p)], ignore_index=True)
    syn["split"] = split_of(syn["night_id"]).to_numpy()
    return syn
