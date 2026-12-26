"""Turn raw Earth Engine rows into per (region, night) features.

Two passes:
  base_features()   - everything computable from one region's own row + reference cities
  add_context()     - cross-region features that need Stage-1 z-scores (cascade, ref_z)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from noor.common import calendar_features, data_dir, gov_ids, load_config, reference_cities

EPS = 1e-6


# --------------------------------------------------------------------------- histogram helpers
def hist_cols() -> list[str]:
    return [f"h{i:02d}" for i in range(load_config()["histogram"]["n_bins"])]


def bin_upper_edges() -> np.ndarray:
    h = load_config()["histogram"]
    w = (h["hi"] - h["lo"]) / h["n_bins"]
    return h["lo"] + w * (np.arange(h["n_bins"]) + 1)


def mass_below(H: np.ndarray, log2_threshold: float) -> np.ndarray:
    """Fraction of pixels whose log2(tonight/baseline) is below the threshold."""
    total = H.sum(axis=1)
    below = H[:, bin_upper_edges() <= log2_threshold + 1e-9].sum(axis=1)
    return np.where(total > 0, below / np.maximum(total, EPS), np.nan)


def histogram_features(df: pd.DataFrame) -> pd.DataFrame:
    H = df[hist_cols()].to_numpy(float)
    dark = load_config()["labels"]["dark_log2"]
    out = df.copy()
    out["dark_frac"] = mass_below(H, dark)            # lost > 50 % of its usual light
    out["deep_dark_frac"] = mass_below(H, dark - 1)   # lost > 75 %
    return out


# --------------------------------------------------------------------------- loading
def load_raw(demo: bool = False) -> pd.DataFrame:
    folder = data_dir(demo) / "raw" / "lights"
    # Fresh Earth Engine exports take precedence over the bundled monthly tables.
    tables = {p.stem: p for p in folder.glob("*.csv.gz")}
    tables.update({p.name: p for p in folder.glob("*.csv")})
    files = [tables[name] for name in sorted(tables)]
    if not files:
        raise FileNotFoundError(f"No raw files in {folder}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df["night_id"] = pd.to_datetime(df["night_id"])
    return df.drop_duplicates(["region_id", "night_id"]).sort_values(["night_id", "region_id"])


def region_table() -> pd.DataFrame:
    cfg = load_config()
    rows = [{"region_id": k, "rtype": "gov", "zone": v["zone"], "ref_group": None,
             "name": v["name"], "name_ar": v["name_ar"]} for k, v in cfg["governorates"].items()]
    for _, r in reference_cities().iterrows():
        rows.append({"region_id": r.region_id, "rtype": "ref", "zone": None,
                     "ref_group": r.group, "name": r.region_id, "name_ar": r.region_id})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- base features
def base_features(raw: pd.DataFrame) -> pd.DataFrame:
    cfg = load_config()
    q = cfg["qc"]
    df = raw.merge(region_table(), on="region_id", how="inner")

    df["clear_frac"] = df["n_clear"] / df["n_web"].where(df["n_web"] > 0)
    df["observable"] = (df["clear_frac"] >= q["min_clear_frac"]) & (df["n_use"] >= q["min_pixels"])
    # Ratio of sums over the SAME clear pixels: robust to which pixels the clouds hide.
    df["logR"] = np.log((df["rad_sum_b"] + EPS) / (df["base_sum"] + EPS))
    df.loc[df["n_use"] < q["min_pixels"], "logR"] = np.nan
    df["lunar"] = df["lunar_sum"] / df["n_web"].where(df["n_web"] > 0)
    df["outlier_frac"] = df["n_outlier"] / df["n_clear"].where(df["n_clear"] > 0)
    if "t2m_max" in df:
        df["t2m_max"] = df["t2m_max"] - 273.15
    for c in ["dust_aod", "total_aod", "t2m_max"]:
        if c not in df:
            df[c] = np.nan
    df = histogram_features(df)
    df = calendar_features(df)
    df = add_reference_logR(df)
    return df.reset_index(drop=True)


def _group_median(df: pd.DataFrame, value: str) -> pd.DataFrame:
    """night x reference-group median of `value` over observable reference cities."""
    ref = df[(df["rtype"] == "ref") & df["observable"]]
    return ref.groupby(["night_id", "ref_group"])[value].median().unstack("ref_group")


def _matched_reference(df: pd.DataFrame, table: pd.DataFrame) -> pd.Series:
    """For each row: mean of the reference groups that control its zone."""
    cfg = load_config()
    out = pd.Series(np.nan, index=df.index)
    for zone, groups in cfg["zone_references"].items():
        m = (df["rtype"] == "gov") & (df["zone"] == zone)
        cols = [g for g in groups if g in table.columns]
        if cols and m.any():
            vals = table[cols].mean(axis=1, skipna=True)
            out[m] = df.loc[m, "night_id"].map(vals).to_numpy()
    for grp in table.columns:                      # a reference city is compared with the others
        m = (df["rtype"] == "ref") & (df["ref_group"] == grp)
        others = [g for g in table.columns if g != grp]
        if others and m.any():
            vals = table[others].mean(axis=1, skipna=True)
            out[m] = df.loc[m, "night_id"].map(vals).to_numpy()
    return out


def add_reference_logR(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ref_logR"] = _matched_reference(df, _group_median(df, "logR"))
    return df


# --------------------------------------------------------------------------- context (after Stage 1)
DARK_Z = -3.0


def add_context(df: pd.DataFrame) -> pd.DataFrame:
    """Cascade + differential features. Needs columns z (Stage 1) and observable."""
    df = df.copy()
    df["ref_z"] = _matched_reference(df, _group_median(df, "z"))
    df["diff_z"] = df["z"] - df["ref_z"]

    gov = df["rtype"] == "gov"
    ok = gov & df["observable"] & df["z"].notna()
    is_dark = (ok & (df["z"] < DARK_Z)).astype(int)
    night_dark = is_dark.groupby(df["night_id"]).transform("sum")
    df["n_other_dark"] = np.where(gov, night_dark - is_dark, np.nan)

    zsum = df["z"].where(ok, 0).groupby([df["night_id"], df["zone"]]).transform("sum")
    zcnt = ok.astype(int).groupby([df["night_id"], df["zone"]]).transform("sum")
    own = df["z"].where(ok, 0)
    others = (zcnt - ok.astype(int))
    df["zone_mean_z_others"] = np.where(gov & (others > 0), (zsum - own) / others.clip(lower=1), np.nan)

    krg = ok & (df["zone"] == "Kurdistan")
    fed = ok & (df["zone"] != "Kurdistan")
    krg_mean = df["z"].where(krg).groupby(df["night_id"]).transform("mean")
    fed_mean = df["z"].where(fed).groupby(df["night_id"]).transform("mean")
    df["krg_minus_fed"] = np.where(gov, krg_mean - fed_mean, np.nan)
    return df


def save(df: pd.DataFrame, name: str, demo: bool = False) -> None:
    out = data_dir(demo) / "processed"
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / f"{name}.parquet", index=False)


def load(name: str, demo: bool = False) -> pd.DataFrame:
    return pd.read_parquet(data_dir(demo) / "processed" / f"{name}.parquet")


if __name__ == "__main__":
    import sys
    demo = "--demo" in sys.argv
    feats = base_features(load_raw(demo))
    save(feats, "base_features", demo)
    print(feats.shape, "observable share:", round(feats["observable"].mean(), 3))
    print(feats[feats.rtype == "gov"].groupby("region_id")["logR"].describe()[["count", "mean", "std"]])
    assert set(gov_ids()) <= set(feats["region_id"])
