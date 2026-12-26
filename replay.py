"""Inspect a night or change the alert threshold on the held-out observations."""
import argparse
from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).resolve().parent / "results"


def observations():
    return pd.read_parquet(RESULTS / "predictions.parquet")


def score(data, threshold):
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1.")
    rows = data[(data.split == "test") & data.observable & data.label.isin([0, 1])]
    if rows.prob_outage.isna().any():
        raise ValueError("Missing scores on observable test rows")
    predicted = rows.prob_outage >= threshold
    positive = rows.label == 1
    return dict(tp=int((predicted & positive).sum()), fp=int((predicted & ~positive).sum()),
                fn=int((~predicted & positive).sum()), tn=int((~predicted & ~positive).sum()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--night", default="2026-03-04")
    parser.add_argument("--threshold", type=float, default=0.38)
    args = parser.parse_args()
    data = observations()
    night = data[data.night_id == pd.Timestamp(args.night)].copy()
    if night.empty:
        parser.error("No observations for that night")
    night["decision"] = "unknown"
    seen = night.observable & night.prob_outage.notna()
    night.loc[seen, "decision"] = "normal"
    night.loc[seen & (night.prob_outage >= args.threshold), "decision"] = "flag"
    print(args.night, " / threshold", args.threshold)
    print(night[["name", "clear_frac", "prob_outage", "decision"]].round(3).to_string(index=False))
    print("Full held-out set", score(data, args.threshold))
