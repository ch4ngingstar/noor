"""Guards for the design decisions that would silently ruin accuracy if broken."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from noor.common import ROOT, load_config
from noor.features.build_features import hist_cols, mass_below
from noor.labels.build_labels import build_labels, load_catalog, visible_at_overpass
from noor.models.synthetic import shift_hist

ALIGN = ROOT / "data" / "raw" / "mar2026_alignment_test.csv"


def test_never_uses_gap_filled_band():
    from noor.extract import gee_lights
    assert gee_lights.RAD == "DNB_BRDF_Corrected_NTL"
    src = Path(gee_lights.__file__).read_text(encoding="utf-8")
    assert ".select(\"Gap_Filled" not in src and ".select('Gap_Filled" not in src


@pytest.mark.skipif(not ALIGN.exists(), reason="alignment fixture not downloaded")
def test_night_alignment_march_2026_blackout():
    """night_id 2026-03-04 must show the nationwide blackout (started 21:18 local)."""
    df = pd.read_csv(ALIGN)
    df["R"] = df["rad_sum_b"] / df["base_sum"]
    df["clear"] = df["n_clear"] / df["n_web"]
    clear_both = ["IQ-DQ", "IQ-MU", "IQ-NA", "IQ-QA", "IQ-BB", "IQ-WA", "IQ-KA", "IQ-MA"]
    r = df[df.region_id.isin(clear_both)].pivot(index="region_id", columns="night_id", values="R")
    assert (r["2026-03-04"] < 0.7 * r["2026-03-03"]).all()
    assert r["2026-03-04"].median() < 0.5
    assert r["2026-03-05"].median() > r["2026-03-04"].median() + 0.2     # restored next night


def test_shift_hist_conserves_pixels_and_darkens():
    nb = load_config()["histogram"]["n_bins"]
    H = np.zeros((1, nb))
    H[0, 24] = 100.0                                   # all pixels at log2 ratio = 0
    out = shift_hist(H, np.array([np.log2(1 - 0.8)]))
    assert out.sum() == pytest.approx(100.0)
    assert mass_below(out, -1.0)[0] == pytest.approx(1.0)   # all became "dark"
    assert mass_below(H, -1.0)[0] == pytest.approx(0.0)


def test_time_aware_labels():
    cat = load_catalog()
    ev = cat.set_index("event_id")
    assert visible_at_overpass(ev.loc["E2026-03-04"].rename(None).to_frame().T.iloc[0]) == "yes"
    assert visible_at_overpass(ev.loc["E2025-08-11"].rename(None).to_frame().T.iloc[0]) == "no"
    nights = pd.to_datetime(["2025-08-11", "2026-03-04", "2026-03-20"])
    df = pd.DataFrame([(n, g) for n in nights for g in ["IQ-BG", "IQ-AR"]], columns=["night_id", "region_id"])
    df["rtype"], df["observable"] = "gov", True
    lab = build_labels(df, cat).set_index(["night_id", "region_id"])["label"]
    assert lab[(pd.Timestamp("2026-03-04"), "IQ-BG")] == 1      # blackout visible at 01:30
    assert lab[(pd.Timestamp("2025-08-11"), "IQ-BG")] == -1     # restored by midnight -> excluded
    assert lab[(pd.Timestamp("2026-03-04"), "IQ-AR")] == -1     # Kurdistan: Khor Mor supply crisis (audit)
    assert lab[(pd.Timestamp("2026-03-20"), "IQ-BG")] == 0
    strict = build_labels(df, include_audit=False).set_index(["night_id", "region_id"])["label"]
    assert strict[(pd.Timestamp("2026-03-04"), "IQ-AR")] == 0   # news-first catalog: separate grid, normal


def test_multi_night_event():
    cat = load_catalog()
    df = pd.DataFrame({"night_id": pd.to_datetime(["2025-11-25", "2025-11-26", "2025-11-28", "2025-11-29"]),
                       "region_id": "IQ-SU", "rtype": "gov", "observable": True})
    lab = build_labels(df, cat)["label"].tolist()
    assert lab == [-1, 1, 1, 1]                                   # Khor Mor attack nights; day before buffered


def test_histogram_columns_match_config():
    assert len(hist_cols()) == load_config()["histogram"]["n_bins"]
