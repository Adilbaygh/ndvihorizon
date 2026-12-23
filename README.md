# Interval forecasts of composite NDVI with an unknown acquisition day

Code, sampled data and results for the manuscript "Quality- and Acquisition-Time-Aware Interval Forecasting of
Vegetation Index Series on the Dried Aral Sea Bed" by Adilbay Kudaybergenov and Malika Jalgasbaeva (Karakalpak
State University named after Berdakh, Nukus, Uzbekistan), prepared for the International Conference on Applied
Innovations in IT (ICAIIT). Version 1.0.0 is archived on Zenodo: https://doi.org/10.5281/zenodo.25566321 (citation data:
`CITATION.cff`).

This work was carried out within project AL-9424104879, funded by the Agency of Innovative Development under the
Ministry of Higher Education, Science and Innovation of the Republic of Uzbekistan.

The model bounds the error of each past observation by its quality class, propagates the exact set of admissible
levels and slopes, and returns the smallest interval that covers every admissible value on every day of a future
16-day composite. It refuses a forecast when the interval is too wide for a given tolerance, when the
observations contradict the bounds, or when there is no recent observation.

## Quick start

```bash
python -m venv venv && . venv/bin/activate
pip install -r requirements-lock.txt     # exact versions (Python 3.13); minimum versions: requirements.txt
python scripts/09_manifest.py --check    # checksums of the published files
python run_all.py                        # tests, evaluation, figures, model check (about 3 min)
python run_all.py --full                 # also repeats the parameter selection (about 15 min on 16 threads)
```

On Windows, in PowerShell, use `python -m venv venv` and `.\venv\Scripts\python` in place of `python`.
A run writes into `results/` and overwrites the published files; `git status` shows what changed.

## Contents

| Path | What it holds |
|---|---|
| `src/ndvihorizon/sets.py` | state set recursion (5) and window interval (6), (7) of the paper |
| `src/ndvihorizon/season.py`, `study.py`, `baselines.py` | seasonal level (3), experiment set-up, baselines |
| `src/ndvihorizon/lp.py` | reference solution as a linear program over complete trajectories |
| `configs/default.yaml` | year split, pixel rules, parameter grid, tolerances, seeds |
| `scripts/01`–`03` | download of the sampled data and production delay (not needed for a rerun) |
| `scripts/04`–`07` | parameter selection (11), test evaluation, figures, check of Proposition 1 |
| `scripts/08_model_check.py` | forecasts recomputed from the equations of the paper without the model code |
| `docs/RULES.md` | computational rules that the paper gives in one line |
| `data/raw/` | every tenth pixel of MOD13Q1 v6.1 over the study area, superseded file versions (`mod13q1_earlier/`), and elevations |

| Result in the paper | File in `results/` |
|---|---|
| Table 1 | `tables/comparison.csv` |
| Table 2 | `tables/evaluation.json` (`ablation_difference`), `tables/ablation.csv` |
| Figures 1 (refusal rule) and 2 (map and one pixel) | `figures/fig1.png`, `figures/fig2.png` (values: `tables/acceptance.csv`) |
| Confidence intervals, refusals, admissible horizon, interval centers, vegetation thirds | `tables/evaluation.json` |
| Criterion (11) with a minimum share of intervals | `tables/issue_share.csv` |
| Coverage by vegetation density, season and year | `tables/breakdown.csv` |
| Check of Proposition 1 | `tables/box.csv` |
| Selected parameters and all evaluated combinations | `tables/theta_*.json`, `tables/calibration_*.csv` |
| Production delay | `tables/production_delay.json` |

## Data

* MOD13Q1 version 6.1, tile h22v04, 2010–2026: K. Didan, NASA Land Processes Distributed Active Archive Center,
  doi: 10.5067/MODIS/MOD13Q1.061. Read on 23 December 2026 from the Microsoft Planetary Computer. The archive lacked
  11 composites of 2022–2026 on that day; a later download can contain more composites and change the results.
* Copernicus DEM GLO-90, read from the Microsoft Planetary Computer: produced using Copernicus WorldDEM-90 © DLR e.V.
  2010–2014 and © Airbus Defence and Space GmbH 2014–2018 provided under COPERNICUS by the European Union and ESA;
  all rights reserved.

## Licence

Code (`src/`, `scripts/`, `tests/`, `configs/`, `run_all.py`): MIT License (`LICENSE`). Documentation, result tables
and figures: Creative Commons Attribution 4.0 International. The files in `data/raw/` keep the terms of their
providers.
