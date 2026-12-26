"""Stage 2 - Outage classifier.

Compares four models on the same leak-proof splits:
  M0  rule baseline        (dark_frac > 0.25 and z < -3)  - no learning
  M1  Logistic Regression
  M2  Random Forest
  M3  LightGBM

Train = real labels 2012-2022 + synthetic outages on real 2012-2022 nights
Val   = real labels 2023-2024 + synthetic on 2023-2024 nights  (calibration + threshold)
Test  = REAL labels 2025-2026 only (sealed final exam); synthetic test kept separately
        for the detection-limit curve.
"""
from __future__ import annotations

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from noor.common import RESULTS

FEATURE_GROUPS = {
    "deficit":     ["z", "resid"],
    "dark_pixels": ["dark_frac", "deep_dark_frac"],
    "reference":   ["ref_z", "diff_z"],
    "cascade":     ["n_other_dark", "zone_mean_z_others", "krg_minus_fed"],
    "conditions":  ["clear_frac", "lunar", "dust_aod", "total_aod", "t2m_max", "doy_sin", "doy_cos",
                    "arbaeen_in_base", "ramadan_in_base"],
}
FEATURES = [f for group in FEATURE_GROUPS.values() for f in group]


class RuleModel:
    """M0: the 'no-AI' baseline every learned model must beat."""
    name = "M0_rule"

    def fit(self, X, y):
        return self

    def predict_proba(self, X):
        z = X["z"].fillna(0).to_numpy()
        dark = X["dark_frac"].fillna(0).to_numpy()
        hit = (dark > 0.25) & (z < -3)
        score = 1 / (1 + np.exp(z + 3))           # smooth score for ROC / PR curves
        p = np.where(hit, np.maximum(score, 0.5), np.minimum(score, 0.49))
        return np.column_stack([1 - p, p])


def make_models(pos_weight: float) -> dict:
    return {
        "M0_rule": RuleModel(),
        "M1_logreg": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                   LogisticRegression(max_iter=2000, class_weight="balanced")),
        "M2_random_forest": make_pipeline(SimpleImputer(strategy="median"),
                                          RandomForestClassifier(n_estimators=400, min_samples_leaf=3,
                                                                 class_weight="balanced_subsample",
                                                                 n_jobs=-1, random_state=0)),
        "M3_lightgbm": lgb.LGBMClassifier(n_estimators=500, learning_rate=0.03, num_leaves=31,
                                          min_child_samples=30, subsample=0.8, subsample_freq=1,
                                          colsample_bytree=0.8, scale_pos_weight=pos_weight,
                                          random_state=0, verbose=-1),
    }


class CalibratedModel:
    """Model + isotonic calibration + F1-optimal threshold, both fitted on validation."""

    def __init__(self, name, model, features):
        self.name, self.model, self.features = name, model, features
        self.iso, self.threshold, self.threshold_alert = None, 0.5, 0.5

    def raw(self, df):
        return self.model.predict_proba(df[self.features])[:, 1]

    def fit(self, train, val):
        self.model.fit(train[self.features], train["label"])
        s = self.raw(val)
        if val["label"].nunique() == 2 and self.name != "M0_rule":
            self.iso = IsotonicRegression(out_of_bounds="clip").fit(s, val["label"])
        p = self.proba(val)
        grid = np.linspace(0.05, 0.95, 91)
        f1s = [f1_score(val["label"], p >= t, zero_division=0) for t in grid]
        self.threshold = 0.5 if self.name == "M0_rule" else float(grid[int(np.argmax(f1s))])
        # Alert mode: lowest threshold whose false-alarm rate on REAL validation nights <= 0.1 %
        real_neg = (val.get("is_synthetic", 0) != 1) & (val["label"] == 0)
        if self.name != "M0_rule" and real_neg.any():
            fine = np.linspace(0.05, 0.995, 190)
            ok = [t for t in fine if (p[real_neg.to_numpy()] >= t).mean() <= 0.001]
            self.threshold_alert = float(ok[0]) if ok else 0.995
        return self

    def proba(self, df):
        s = self.raw(df)
        return self.iso.predict(s) if self.iso is not None else s

    def predict(self, df, alert: bool = False):
        t = self.threshold_alert if alert else self.threshold
        return (self.proba(df) >= t).astype(int)


def assemble(real: pd.DataFrame, syn: pd.DataFrame) -> dict:
    """Leak-proof datasets. real/syn already carry 'split' and 'label' columns."""
    r = real[(real["rtype"] == "gov") & real["label"].isin([0, 1])]
    s = syn[syn["label"].isin([0, 1])]
    strict = real[(real["rtype"] == "gov") & (real["split"] == "test")]
    if "label_strict" in strict:
        strict = strict[strict["label_strict"].isin([0, 1])].assign(label=lambda x: x["label_strict"])
    return {
        "test_real_strict": strict.reset_index(drop=True),
        "train": pd.concat([r[r.split == "train"], s[s.split == "train"]], ignore_index=True),
        "val": pd.concat([r[r.split == "val"], s[s.split == "val"]], ignore_index=True),
        "test_real": r[r.split == "test"].reset_index(drop=True),
        "test_syn": s[s.split == "test"].reset_index(drop=True),
    }


def train_all(sets: dict, features: list[str] = FEATURES) -> dict:
    tr = sets["train"]
    pos_weight = max(1.0, (tr["label"] == 0).sum() / max(1, (tr["label"] == 1).sum()))
    fitted = {}
    for name, model in make_models(pos_weight).items():
        fitted[name] = CalibratedModel(name, model, features).fit(tr, sets["val"])
    return fitted


def save(models: dict) -> None:
    (RESULTS / "models").mkdir(parents=True, exist_ok=True)
    joblib.dump(models, RESULTS / "models" / "stage2.joblib")


def load() -> dict:
    return joblib.load(RESULTS / "models" / "stage2.joblib")
