"""Report figures:  python -m noor.evaluate.figures   ->  results/figures/*.png"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from noor.common import RESULTS

FIG = RESULTS / "figures"
plt.rcParams.update({"figure.dpi": 150, "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False})
RED, TEAL, GREY, GOLD = "#d1495b", "#2a9d8f", "#9e9e9e", "#e9a03b"


def blackout_bars(pred: pd.DataFrame, night="2026-03-04") -> None:
    n = pd.Timestamp(night)
    d = pred[pred["night_id"].isin([n - pd.Timedelta(days=1), n, n + pd.Timedelta(days=1)])]
    d = d[d["observable"]]
    t = d.pivot(index="name", columns="night_id", values="logR").apply(np.exp).dropna()
    t = t.sort_values(n)
    fig, ax = plt.subplots(figsize=(8, 5))
    y = np.arange(len(t))
    for i, (col, c) in enumerate(zip(t.columns, [GREY, RED, TEAL])):
        ax.barh(y + (i - 1) * 0.27, t[col], 0.27, color=c, label=col.strftime("%d %b %Y"))
    ax.axvline(1, color="black", lw=0.8, ls=":")
    ax.set_yticks(y, t.index)
    ax.set_xlabel("light tonight ÷ normal light (clear-sky governorates)")
    ax.set_title("Nationwide blackout of 4 March 2026 seen from orbit")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "blackout_2026-03-04.png")
    plt.close(fig)


def timeline(pred: pd.DataFrame, region="IQ-BG", start="2025-12-01", end="2026-04-30") -> None:
    g = pred[(pred["region_id"] == region) & pred["observable"] &
             pred["night_id"].between(pd.Timestamp(start), pd.Timestamp(end))]
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.fill_between(g["night_id"], np.exp(g["q10"]), np.exp(g["q90"]), color=TEAL, alpha=0.25,
                    label="expected range (Stage 1)")
    ax.plot(g["night_id"], np.exp(g["logR"]), color=GOLD, lw=1.2, marker=".", label="observed")
    o = g[g["status"] == "Outage"]
    ax.scatter(o["night_id"], np.exp(o["logR"]), color=RED, marker="x", s=60, zorder=5, label="AI: outage")
    ax.set_ylabel("tonight ÷ normal")
    ax.set_title(f"{g['name'].iloc[0] if len(g) else region}: observed vs expected night light")
    ax.legend(frameon=False, ncol=3, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / f"timeline_{region}.png")
    plt.close(fig)


def model_comparison() -> None:
    mc = pd.read_csv(RESULTS / "model_comparison.csv")
    sets = [s for s in ["val", "test_real_strict", "test_real", "test_syn"] if s in set(mc["set"])]
    models = mc["model"].unique()
    fig, ax = plt.subplots(figsize=(8, 3.8))
    w = 0.8 / len(sets)
    for i, s in enumerate(sets):
        v = mc[mc["set"] == s].set_index("model").reindex(models)["f1"]
        ax.bar(np.arange(len(models)) + i * w, v, w, label=s)
    ax.set_xticks(np.arange(len(models)) + w * (len(sets) - 1) / 2, models)
    ax.set_ylabel("F1 (outage class)")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False)
    ax.set_title("Rule baseline vs learned models")
    fig.tight_layout()
    fig.savefig(FIG / "model_comparison.png")
    plt.close(fig)


def detection_curve() -> None:
    d = pd.read_csv(RESULTS / "detection_limit.csv")
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.bar(d["bin"].astype(str), d["detected"], color=TEAL)
    for i, (v, n) in enumerate(zip(d["detected"], d["n"])):
        ax.text(i, v + 0.02, f"{v:.0%}\n(n={n})", ha="center", fontsize=8)
    ax.set_ylim(0, 1.15)
    ax.set_xlabel("darkening = affected share × light lost")
    ax.set_ylabel("recall")
    ax.set_title("Detection limit (synthetic outages on real 2025-26 nights)")
    plt.xticks(rotation=30)
    fig.tight_layout()
    fig.savefig(FIG / "detection_limit.png")
    plt.close(fig)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    pred = pd.read_parquet(RESULTS / "predictions.parquet")
    pred["night_id"] = pd.to_datetime(pred["night_id"])
    blackout_bars(pred)
    for r in ["IQ-BG", "IQ-DQ", "IQ-AR"]:
        timeline(pred, r)
    model_comparison()
    detection_curve()
    print("figures written")


if __name__ == "__main__":
    main()
