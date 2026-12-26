"""Shared paths, configuration and calendar helpers."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RESULTS = ROOT / "results"


def data_dir(demo: bool = False) -> Path:
    """Real data lives in data/, the synthetic DEMO dataset in data/demo/."""
    return DATA / "demo" if demo else DATA


@lru_cache(maxsize=1)
def load_config() -> dict:
    with open(ROOT / "config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    env_project = os.environ.get("NOOR_GEE_PROJECT")
    if env_project:
        cfg["gee"]["project"] = env_project
    return cfg


def governorates() -> pd.DataFrame:
    cfg = load_config()
    rows = [{"region_id": k, **v} for k, v in cfg["governorates"].items()]
    return pd.DataFrame(rows)


def reference_cities() -> pd.DataFrame:
    cfg = load_config()
    rows = [{"region_id": k, **v} for k, v in cfg["reference_cities"].items()]
    return pd.DataFrame(rows)


def gov_ids() -> list[str]:
    return list(load_config()["governorates"].keys())


def split_of(night: pd.Series) -> pd.Series:
    """train / val / test by night_id (leak-proof temporal split)."""
    cfg = load_config()["splits"]
    night = pd.to_datetime(night)
    out = np.where(night <= cfg["train_end"], "train",
                   np.where(night <= cfg["val_end"], "val", "test"))
    return pd.Series(out, index=night.index)


# --------------------------------------------------------------------------- calendar
def hijri_flags(nights: pd.Series) -> pd.DataFrame:
    """Ramadan / Eid / Ashura / Arbaeen flags for each night_id (local evening date)."""
    from hijridate import Gregorian

    uniq = pd.to_datetime(pd.Series(nights.unique()))
    rec = []
    for d in uniq:
        h = Gregorian(d.year, d.month, d.day).to_hijri()
        rec.append({
            "night_id": d,
            "ramadan": int(h.month == 9),
            "eid": int((h.month == 10 and h.day <= 3) or (h.month == 12 and 10 <= h.day <= 13)),
            "ashura": int(h.month == 1 and 8 <= h.day <= 10),
            "arbaeen": int(h.month == 2 and 10 <= h.day <= 20),
        })
    table = pd.DataFrame(rec)
    return pd.DataFrame({"night_id": pd.to_datetime(nights)}).merge(table, on="night_id", how="left")


@lru_cache(maxsize=1)
def _baseline_window_shares() -> pd.DataFrame:
    """For each month: share of the pixel-baseline window (previous N months) that fell in
    the Arbaeen walk (Safar 1-20) or Ramadan. Both light up Iraqi cities at night, so a
    baseline that contains them is inflated and the following nights look 'dark'."""
    from hijridate import Gregorian
    n = load_config()["masks"]["baseline_months"]
    days = pd.date_range("2011-10-01", "2027-01-31", freq="D")
    h = [Gregorian(d.year, d.month, d.day).to_hijri() for d in days]
    daily = pd.DataFrame({"day": days,
                          "arb": [int(x.month == 2 and x.day <= 20) for x in h],
                          "ram": [int(x.month == 9) for x in h]})
    rows = []
    for m in pd.period_range("2012-01", "2026-12", freq="M"):
        start = m.start_time
        win = daily[(daily["day"] >= start - pd.DateOffset(months=n)) & (daily["day"] < start)]
        rows.append({"month": m, "arbaeen_in_base": win["arb"].mean(), "ramadan_in_base": win["ram"].mean()})
    return pd.DataFrame(rows)


def calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    n = pd.to_datetime(df["night_id"])
    doy = n.dt.dayofyear
    out = df.copy()
    out["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    out["weekday"] = n.dt.weekday                      # Thu(3)/Fri(4) are the Iraqi weekend
    # Suomi-NPP repeats its ground track every 16 days -> same viewing geometry.
    out["orbit_phase16"] = ((n - pd.Timestamp("2012-01-19")).dt.days % 16).astype(int)
    out["year_frac"] = n.dt.year + (doy - 1) / 365.25
    flags = hijri_flags(out["night_id"])
    for c in ["ramadan", "eid", "ashura", "arbaeen"]:
        out[c] = flags[c].values
    shares = _baseline_window_shares().set_index("month")
    month = n.dt.to_period("M")
    out["arbaeen_in_base"] = month.map(shares["arbaeen_in_base"]).astype(float).values
    out["ramadan_in_base"] = month.map(shares["ramadan_in_base"]).astype(float).values
    return out
