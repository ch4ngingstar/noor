"""Stage 3 - Supply Estimator: how many megawatts is the grid delivering, seen from space?

Night-light index  : sum over the 15 federal governorates of (mean radiance of clear lit pixels
                     x lit-pixel count), each governorate's radiance taken as the median over a
                     +-7-night window (washes out clouds, moon and single bad nights).
Ground truth       : dated production readings from the news (mw_figures.csv, figure_type =
                     total_generation, scope = national), every one verified against its source.
Model              : log(MW) = a + b * log(index)   (two parameters - honest for ~30 points)
Evaluation         : leave-one-out and a time split (fit <= 2023, test 2024-2026), each compared
                     with a 'time trend only' baseline, so we can see whether the lights add
                     information beyond "production grows every year".
Kurdistan has its own grid and is not in the federal figures, so it is left out of the index.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from noor.common import DATA, RESULTS, load_config

KRG = {"IQ-AR", "IQ-DA", "IQ-SU"}
WINDOW = 7                      # nights either side of a reading
MIN_COVER = 0.6                 # share of federal lit pixels that must have a clear estimate
# readings that are not "what the grid produced on that day"
EXCLUDE_NOTES = ("annual", "best case", "maximum", "before iranian gas halt", "morning", "midday")


def nightly_radiance(df: pd.DataFrame) -> pd.DataFrame:
    """Mean radiance of clear lit pixels per federal governorate and night (NaN when cloudy)."""
    g = df[(df["rtype"] == "gov") & ~df["region_id"].isin(KRG)].copy()
    g["m"] = np.where(g["observable"] & (g["n_clear"] > 0), g["rad_sum"] / g["n_clear"], np.nan)
    return g.pivot_table(index="night_id", columns="region_id", values="m"), \
        g.groupby("region_id")["n_web"].median()


def light_index(rad: pd.DataFrame, weights: pd.Series, window: int = WINDOW) -> pd.Series:
    """Index for every night: per-governorate rolling median, weighted sum, scaled up for
    governorates without a clear estimate (if they cover < MIN_COVER of lit pixels -> NaN)."""
    rad = rad.reindex(pd.date_range(rad.index.min(), rad.index.max()))
    med = rad.rolling(2 * window + 1, center=True, min_periods=min(2, window + 1)).median()
    w = weights.reindex(med.columns)
    have = med.notna()
    cover = (have * w).sum(axis=1) / w.sum()
    idx = (med.fillna(0) * w).sum(axis=1) / cover
    return idx.where(cover >= MIN_COVER).rename("light_index")


def light_index_tonight(rad: pd.DataFrame, weights: pd.Series, min_cover: float = 0.25) -> pd.Series:
    """Index for a single night even when clouds hide part of the country:
    national level of the previous 15 nights x tonight's change in the governorates we CAN see
    (assumption: hidden governorates changed like the visible ones)."""
    rad = rad.reindex(pd.date_range(rad.index.min(), rad.index.max()))
    prev = rad.shift(1).rolling(15, min_periods=3).median()          # per governorate, excluding tonight
    w = weights.reindex(rad.columns)
    both = rad.notna() & prev.notna()
    cover = (both * w).sum(axis=1) / w.sum()
    change = (rad.where(both).fillna(0) * w).sum(axis=1) / (prev.where(both).fillna(0) * w).sum(axis=1)
    pcover = (prev.notna() * w).sum(axis=1) / w.sum()
    level = (prev.fillna(0) * w).sum(axis=1) / pcover
    return (level * change).where((cover >= min_cover) & (pcover >= MIN_COVER)).rename("light_index")


def readings() -> pd.DataFrame:
    m = pd.read_csv(DATA / "labels" / "mw_figures.csv", parse_dates=["date"])
    m = m[(m["figure_type"] == "total_generation") & (m["scope"] == "national")].copy()
    note = m["time_note"].fillna("").str.lower()
    m["used"] = ~note.str.contains("|".join(EXCLUDE_NOTES))
    return m


def season(dates: pd.Series | pd.DatetimeIndex) -> np.ndarray:
    """+1 at the mid-July air-conditioning peak, -1 in mid-January."""
    doy = pd.DatetimeIndex(dates).dayofyear
    return np.cos(2 * np.pi * (doy - 200) / 365.25)


# the variants compared in the ablation; the first one is the final model
VARIANTS = {"lights+season": ("L", "s"), "lights": ("L",), "trend": ("t",),
            "trend+season": ("t", "s"), "lights+trend+season": ("L", "t", "s")}


def _design(pts: pd.DataFrame, cols) -> np.ndarray:
    src = {"L": np.log(pts["light_index"].values), "t": pts["year_frac"].values, "s": season(pts["date"])}
    return np.column_stack([np.ones(len(pts))] + [src[c] for c in cols])


def _fit_predict(pts, cols, train, test):
    """Light models are fitted in log space (MW ~ index^b), time models in MW."""
    A, y = _design(pts, cols), pts["value"].values.astype(float)
    logy = "L" in cols
    beta, *_ = np.linalg.lstsq(A[train], np.log(y[train]) if logy else y[train], rcond=None)
    pred = A[test] @ beta
    return (np.exp(pred) if logy else pred), beta


def _scores(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    ss = ((y_true - y_true.mean()) ** 2).sum()
    return {"n": int(len(y_true)), "r2": float(1 - ((y_true - y_pred) ** 2).sum() / ss) if ss else float("nan"),
            "mae_mw": float(np.abs(y_true - y_pred).mean()),
            "mape_pct": float(100 * np.mean(np.abs(y_true - y_pred) / y_true))}


def evaluate(pts: pd.DataFrame) -> dict:
    """Ablation: every variant scored by leave-one-out and by a time split
    (fit on readings up to 2023, test on 2024-2026 = years the model never saw)."""
    y, n = pts["value"].values.astype(float), len(pts)
    tr, te = (pts["date"].dt.year <= 2023).values, (pts["date"].dt.year >= 2024).values
    rows, test_pred = [], {}
    for name, cols in VARIANTS.items():
        loo = [_fit_predict(pts, cols, np.arange(n) != i, np.array([i]))[0][0] for i in range(n)]
        sp, _ = _fit_predict(pts, cols, tr, te)
        test_pred[name] = sp
        a, b = _scores(y, loo), _scores(y[te], sp)
        rows.append({"variant": name, "loo_r2": a["r2"], "loo_mae_mw": a["mae_mw"], "loo_mape_pct": a["mape_pct"],
                     "test_r2": b["r2"], "test_mae_mw": b["mae_mw"], "test_mape_pct": b["mape_pct"]})
    ablation = pd.DataFrame(rows)
    ablation.round(3).to_csv(RESULTS / "stage3_ablation.csv", index=False)
    final = list(VARIANTS)[0]
    _, beta = _fit_predict(pts, VARIANTS[final], np.ones(n, bool), np.ones(n, bool))
    return {"final_variant": final, "n_train_loo": n, "n_test": int(te.sum()),
            "final": ablation.iloc[0].to_dict(), "ablation": ablation.to_dict("records"),
            "model": {"intercept": float(beta[0]), "b_log_index": float(beta[1]), "c_season": float(beta[2]),
                      "form": "log MW = intercept + b*log(index) + c*cos(2pi(doy-200)/365.25)"},
            "test_rows": pts.loc[te, ["date", "value"]].assign(
                estimated=np.round(test_pred[final]).astype(int)).astype(str).to_dict("records")}


def predict_mw(index: pd.Series, model: dict) -> pd.Series:
    s = season(index.index)
    return np.exp(model["intercept"] + model["b_log_index"] * np.log(index) + model["c_season"] * s)


def shocks(idx: pd.Series) -> list[dict]:
    """Do the lights fall when the ministry reports a sudden loss? 7-night median before vs after."""
    nightly = idx.dropna()
    cases = [("2025-12-23", "Iranian gas halt: 22,000 -> 17,000 MW (-23%)"),
             ("2026-03-18", "Iranian gas halt after South Pars strike (3,100 MW out; 14,000 MW on 21 Mar)"),
             ("2025-08-11", "nationwide collapse, 6,000 MW lost (afternoon, restored by night)"),
             ("2024-11-24", "Iranian gas halt for maintenance, 5,500 MW lost"),
             ("2024-02-28", "Iranian gas stop, 4,000 MW lost")]
    out = []
    for d, what in cases:
        d = pd.Timestamp(d)
        before = nightly[(nightly.index >= d - pd.Timedelta(days=10)) & (nightly.index <= d - pd.Timedelta(days=3))]
        after = nightly[(nightly.index >= d) & (nightly.index <= d + pd.Timedelta(days=6))]
        if len(before) and len(after):
            out.append({"date": f"{d:%Y-%m-%d}", "event": what,
                        "change_pct": round(100 * (after.median() / before.median() - 1), 1)})
    return out


def run(df: pd.DataFrame) -> dict:
    rad, w = nightly_radiance(df)
    idx = light_index(rad, w)
    # a quieter index for the shock test: the same idea with a 1-night window
    idx_fast = light_index(rad, w, window=1)
    m = readings()
    m["light_index"] = m["date"].map(idx)
    m["year_frac"] = m["date"].dt.year + (m["date"].dt.dayofyear - 1) / 365.25
    pts = m[m["used"] & m["light_index"].notna()].reset_index(drop=True)
    RESULTS.mkdir(exist_ok=True)
    res = evaluate(pts)
    mdl = res["model"]
    monthly = idx.resample("MS").median().dropna()
    monthly.index = monthly.index + pd.Timedelta(days=14)           # mid-month for the season term
    pd.concat([monthly.rename("light_index"), predict_mw(monthly, mdl).rename("estimated_mw")], axis=1) \
        .to_csv(RESULTS / "stage3_monthly_estimate.csv")
    est_pts = predict_mw(pd.Series(m["light_index"].values, index=m["date"]), mdl).values
    m.assign(estimated_mw=est_pts).to_csv(RESULTS / "stage3_points.csv", index=False)
    # "tonight": the same calibrated model applied to this single night's lights (no smoothing),
    # so a one-night collapse shows up; the smoothed value is kept for the trend line
    tonight = light_index_tonight(rad, w)
    pd.concat([tonight.rename("light_index"), predict_mw(tonight, mdl).rename("estimated_mw"),
               predict_mw(idx, mdl).rename("estimated_mw_smooth")], axis=1) \
        .dropna(subset=["estimated_mw"]).to_csv(RESULTS / "stage3_nightly_estimate.csv")
    res["shocks"] = shocks(idx_fast)
    res["n_readings_total"], res["n_readings_used"] = int(len(m)), int(len(pts))
    (RESULTS / "stage3_supply.json").write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    return res


def figure(res: dict | None = None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pts = pd.read_csv(RESULTS / "stage3_points.csv", parse_dates=["date"])
    mon = pd.read_csv(RESULTS / "stage3_monthly_estimate.csv", index_col=0, parse_dates=True)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [2.2, 1]})
    ax[0].plot(mon.index, mon["estimated_mw"] / 1000, color="#2b6cb0", lw=1.4, label="estimated from night lights (monthly)")
    u = pts[pts["used"]]
    ax[0].scatter(u["date"], u["value"] / 1000, color="#c05621", zorder=3, s=22, label="reported by ministry / news (verified)")
    x = pts[~pts["used"]]
    ax[0].scatter(x["date"], x["value"] / 1000, facecolors="none", edgecolors="#999", s=22, label="reported, not used (annual / intraday)")
    ax[0].set_ylabel("thousand MW"); ax[0].set_title("Iraq federal grid: satellite estimate vs reported production")
    ax[0].legend(fontsize=8, loc="upper left"); ax[0].grid(alpha=.3)
    lim = [u[["value", "estimated_mw"]].min().min() / 1000 * .9, u[["value", "estimated_mw"]].max().max() / 1000 * 1.05]
    ax[1].scatter(u["estimated_mw"] / 1000, u["value"] / 1000, color="#c05621", s=22)
    ax[1].plot(lim, lim, color="#2b6cb0", lw=1, ls="--", label="perfect agreement")
    ax[1].set_xlabel("estimated from space (thousand MW)"); ax[1].set_ylabel("reported (thousand MW)")
    ax[1].grid(alpha=.3); ax[1].legend(fontsize=8)
    if res:
        f = res["final"]
        ax[1].set_title(f"leave-one-out R2={f['loo_r2']:.2f}, error {f['loo_mape_pct']:.1f}%", fontsize=10)
    fig.tight_layout()
    (RESULTS / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(RESULTS / "figures" / "stage3_supply.png", dpi=150)


if __name__ == "__main__":
    from noor.features.build_features import load
    r = run(load("features"))
    figure(r)
    print(json.dumps({k: v for k, v in r.items() if k != "test_rows"}, indent=2, default=str))
