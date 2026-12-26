# Reading a night in NOOR

## What enters the model

1. [Extraction](../src/noor/extract/gee_lights.py) selects built-up, historically lit areas and removes likely gas flares. It reads the observed VIIRS band. Gap filling can replace a blackout with yesterday’s normal brightness.
2. [Features](../src/noor/features/build_features.py) compare each clear pixel with its recent baseline. The distribution matters because a dark neighborhood can disappear inside a regional average.
3. [Expected light](../src/noor/models/stage1_expected.py) uses quantile regression to estimate normal brightness and its spread. The deficit goes into a classifier alongside regional context.
4. [Labels](../src/noor/labels/build_labels.py) account for local time and restoration. A night beginning on 4 March includes the overpass at about 01:30 on 5 March. Ambiguous observations are excluded from scoring.

## Evaluation protocol

Training ends in 2022. The 2023–24 validation set mixes real observations and [simulated dimming](../src/noor/models/synthetic.py) for calibration and threshold selection. The real 2025–26 test excludes simulated rows. The two positive event IDs are `E2025-11-26` and `E2026-03-04`. Each accounts for nine labeled rows.

The news-first evaluation freezes evidence collected before error analysis. The audited evaluation also incorporates events found while checking apparent errors. That second pass can improve the measured score. Neither catalog captures every local outage. Dust, private generators and restoration before overpass complicate interpretation.

[Feature ablation](../results/ablation.csv) · [Detection limits](../results/detection_limit.csv) · [Weather review](../results/weather_false_alarms.csv)

## Separate supply estimate

A regression combines lights and season to estimate national generation. It uses 27 training observations and 13 held-out readings. On those 13, the [recorded model](../results/stage3_supply.json) had mean absolute error of 3,059 MW and mean absolute percentage error of 14.76%. The small sample limits generalization.

## Data provenance

| Input | Role |
|---|---|
| [NASA Black Marble VNP46A2](https://blackmarble.gsfc.nasa.gov/) | Nighttime radiance from Suomi NPP VIIRS |
| [NASA MERRA-2](https://gmao.gsfc.nasa.gov/reanalysis/MERRA-2/) and [ECMWF ERA5-Land](https://www.ecmwf.int/en/era5-land) | Aerosols and weather |
| [JRC Global Human Settlement Layer](https://human-settlement.emergency.copernicus.eu/) | Settlement and population context |
| [geoBoundaries](https://www.geoboundaries.org/) | Iraq ADM1 shapes in the study snapshot |
| [Event reports](../data/labels/event_catalog.csv) and [generation readings](../data/labels/mw_figures.csv) | Dated evidence with source links |

The repository contains compressed regional tables. A new plain CSV takes precedence over a bundled gzip file with the same base name. The optional extraction tools use the dataset identifiers in [config.yaml](../config.yaml). Authenticate Earth Engine, set `NOOR_GEE_PROJECT` to your own enabled project and begin with `python -m noor.extract.gee_lights check`. The [extractor](../src/noor/extract/gee_lights.py) documents the remaining export steps.

The recorded pipeline starts from the reviewed label tables. The optional source-verification script expects separate, unbundled review inputs. Model binaries are excluded. Only load joblib files you trained yourself.
