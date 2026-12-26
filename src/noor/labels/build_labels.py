"""Time-aware labels from the Iraq Grid Event Catalog.

label =  1  outage active at the ~01:30 satellite pass (confidence A/B, visible)
         0  observable normal night, no catalogued event within +-buffer days
        -1  excluded: unobservable, uncertain timing, low confidence, or near an event

Events can span several nights (night_id .. last_night). Each event records how it was
found: "news-first" (catalogued before looking at any model output) or "fp-audit" (found
while checking the model's false positives). Strict metrics use news-first events only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from noor.common import DATA, gov_ids, load_config


def load_catalog(include_audit: bool = True) -> pd.DataFrame:
    cat = pd.read_csv(DATA / "labels" / "event_catalog.csv", dtype=str).fillna("")
    if "found_by" not in cat:
        cat["found_by"] = "news-first"
    if not include_audit:
        cat = cat[cat["found_by"] != "fp-audit"]
    cat["night_id"] = pd.to_datetime(cat["night_id"])
    last = cat.get("last_night", pd.Series("", index=cat.index)).replace("", np.nan)
    cat["last_night"] = pd.to_datetime(last).fillna(cat["night_id"])
    cat["governorates"] = cat["governorates"].str.split(";").apply(
        lambda xs: [x.strip() for x in xs if x.strip()])
    return cat.reset_index(drop=True)


def overpass_time(night_id: pd.Timestamp) -> pd.Timestamp:
    hh, mm = map(int, load_config()["time"]["overpass_local"].split(":"))
    return night_id + pd.Timedelta(days=1, hours=hh, minutes=mm)


def visible_at_overpass(ev: pd.Series) -> str:
    """'yes' / 'no' / 'unknown' - computed from times when both are known."""
    if ev["start_local"] and ev["restore_local"]:
        t = overpass_time(ev["night_id"])
        start, restore = pd.Timestamp(ev["start_local"]), pd.Timestamp(ev["restore_local"])
        return "yes" if start <= t < restore else "no"
    return (ev["visible_at_overpass"] or "unknown").strip().lower()


def build_labels(df: pd.DataFrame, catalog: pd.DataFrame | None = None,
                 include_audit: bool = True) -> pd.DataFrame:
    cfg = load_config()["labels"]
    cat = load_catalog(include_audit) if catalog is None else catalog
    df = df.copy()
    gov = df["rtype"] == "gov"
    df["label"] = np.where(gov & df["observable"], 0, -1)
    df["event_id"] = ""

    buf = pd.Timedelta(days=cfg["negative_buffer_days"])
    for _, ev in cat.iterrows():
        govs = set(ev["governorates"]) & set(gov_ids())
        affected = gov & df["region_id"].isin(govs)
        near = affected & (df["night_id"] >= ev["night_id"] - buf) & (df["night_id"] <= ev["last_night"] + buf)
        df.loc[near & (df["label"] == 0), "label"] = -1          # never call a nearby night "normal"
        during = affected & (df["night_id"] >= ev["night_id"]) & (df["night_id"] <= ev["last_night"])
        df.loc[during, "event_id"] = ev["event_id"]
        if ev["confidence"] in ("A", "B") and visible_at_overpass(ev) == "yes":
            df.loc[during & df["observable"], "label"] = 1
    return df


def label_summary(df: pd.DataFrame) -> pd.DataFrame:
    from noor.common import split_of
    g = df[df["rtype"] == "gov"].copy()
    g["split"] = split_of(g["night_id"])
    return g.pivot_table(index="split", columns="label", values="region_id", aggfunc="count", fill_value=0)
