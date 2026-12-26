import pandas as pd
from replay import RESULTS, observations, score


def test_recorded_thresholds():
    frame = observations()
    summary = pd.read_csv(RESULTS / "model_comparison.csv")
    model = summary[summary.model == "M3_lightgbm"].set_index("set")
    for key in ("test_real", "test_real_alert"):
        row = model.loc[key]
        assert score(frame, row.threshold) == {k: int(row[k]) for k in ("tp", "fp", "fn", "tn")}


def test_compressed_snapshot():
    from noor.features.build_features import load_raw
    raw = load_raw()
    assert not raw.duplicated(["region_id", "night_id"]).any()
    assert set(observations().night_id.unique()).issubset(set(raw.night_id.unique()))
