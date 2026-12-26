<h1 align="center">NOOR · نور</h1>
<p align="center"><i>Can you see Iraq’s power outages from orbit?</i></p>
<p align="center">
  <a href="https://github.com/ch4ngingstar/noor/actions/workflows/ci.yml"><img alt="Tests" src="https://github.com/ch4ngingstar/noor/actions/workflows/ci.yml/badge.svg?branch=main"></a>
  <img alt="NASA Black Marble" src="https://img.shields.io/badge/NASA-Black%20Marble-172338">
  <img alt="18 governorates" src="https://img.shields.io/badge/Iraq-18%20governorates-19756B">
  <img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-375B83">
</p>
<p align="center"><a href="#replay-a-night">Replay a night</a> · <a href="#results">Results</a> · <a href="#dashboard">Dashboard</a> · <a href="docs/methods.md">Methods and data</a></p>

| 3 March 2026 | 4 March 2026 | 5 March 2026 |
|:---:|:---:|:---:|
| ![Before the event](evidence/1_normal_night_2026-03-03_SNPP.png) | ![During the outage](evidence/2_blackout_night_2026-03-04_SNPP.png) | ![Following night](evidence/3_restored_night_2026-03-05_SNPP.png) |
| Before | Grid outage | Recovery |

*Suomi NPP / VIIRS night imagery, NASA. Dates follow the local evening when each night began.*

On 4 March, a grid outage left parts of Iraq dark long enough for a satellite to see. On 11 August 2025, power returned before the satellite passed. **The second event is the harder case.** A bright image at 01:30 tells us very little about what happened at noon.

NOOR compares the lights a governorate should have produced with the lights the satellite actually recorded. It estimates normal brightness from recent history, weather, moonlight and nearby reference cities. When clouds obscure too much of the region, the dashboard shows **unobservable**.

## Replay a night

The repository includes 94,554 governorate-night predictions. Use Python 3.12 in a fresh environment. The replay works offline after installing two packages.

```bash
git clone https://github.com/ch4ngingstar/noor.git
cd noor
python -m pip install pandas pyarrow
python replay.py --night 2026-03-04
python replay.py --night 2026-03-04 --threshold 0.725
```

The first table shows sky coverage, model score and decision for each governorate. The last line recomputes the confusion matrix over the entire labeled test set. Change the threshold to see which alerts disappear.

## Results

The 2025–26 test set contains **8,522 observable, labeled governorate-nights**. Its 18 positive rows come from just two events. Adjacent governorates share weather and grid infrastructure, so those rows are correlated.

| LightGBM threshold | Detected | Missed | False alarms | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| 0.380 | 17/18 | 1 | 50 | 25.4% | 94.4% |
| 0.725 | 14/18 | 4 | 15 | 48.3% | 77.8% |

Raising the threshold removed 35 false alarms and missed three more positive rows. Even at the higher threshold, fewer than half the flags matched a catalogued outage. I would use the flags to prioritize manual review.

These figures include labels added during a false-positive audit. On the stricter news-first catalog, the lower threshold caught **9/9** positives with **71** false alarms. See the [model comparison](results/model_comparison.csv), [event catalog](data/labels/event_catalog.csv) and [test errors](results/errors_test.csv).

<details>
<summary>Compare eight governorates across the three nights</summary>

![Nightly light relative to baseline in eight clear-sky governorates](results/figures/blackout_2026-03-04.png)

A value of 1 means normal brightness for that baseline. The chart measures light, so a 50% drop cannot be translated directly into a count of households without electricity.

</details>

## Dashboard

```bash
python -m pip install -e . -r requirements.txt
python -m streamlit run app/streamlit_app.py
```

Start with 4 March 2026 in the Arabic or English view. The dashboard reads the recorded predictions immediately. Live inference becomes available after local training.

## Rebuild the experiment

```bash
python -m pytest -q
python -m noor.pipeline
python -m noor.evaluate.figures
```

The pipeline uses the bundled regional aggregates and writes new results in place. Run it in a fresh clone to preserve the original comparison. Only a new satellite extraction requires Earth Engine credentials.

[Expected light](src/noor/models/stage1_expected.py) · [Outage classifier](src/noor/models/stage2_classifier.py) · [Supply experiment](src/noor/models/stage3_supply.py) · [Data and limitations](docs/methods.md)

---

Built by [Ali Muhammad](https://github.com/ch4ngingstar) · University research project
