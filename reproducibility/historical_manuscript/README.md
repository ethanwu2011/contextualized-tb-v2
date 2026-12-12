# Historical manuscript analyses

This folder holds the source code that produced the historical results in the PATCH manuscript
for the analyses whose scripts were later rewritten. It exists so that every reported value can
be regenerated from the restricted data with the code that made it.

## Why it is here

On 26 August 2026 eleven analysis scripts in `scripts/` were rewritten to read the dedicated
died/failure matrix and to fit preprocessing on training rows. The manuscript reports the runs made
before that rewrite. The ten rewritten scripts that feed a reported value are kept here in their
earlier form, with the matrix builder they read. The eleventh, `19_holdout_country_validation.py`,
feeds no reported value and is not included. The current scripts give slightly different values
for the same panels.

| Result | Manuscript | Current `scripts/` |
|---|---|---|
| Supplementary Fig. S5b, highest country AUROC (at least 30 events) | 0.76 | 0.74 |
| Figure 6, patients flagged per 1,000 | 297 | 294 |
| Figure 4a, marked atlas cells | 853 | 841 |
| Supplementary Fig. S3, marked atlas cells | 1,035 | 991 |

The code in this folder returns the manuscript values.

## What each script produces

| Script | Manuscript item |
|---|---|
| `scripts/05b_build_conversion_matrices.py` | Context and regimen matrices read by every script below. Each script recomputes the died or failure outcome from the regimen lines and does not use the culture-conversion outcome in that file |
| `scripts/10_heterogeneity_atlas.py` | Figure 4a, 853 marked cells (rows with `significant` true in `heterogeneity_atlas_unfavorable_raw.csv`). Supplementary Fig. S3, 1,035 marked cells (the same count in `heterogeneity_atlas_unfavorable_interaction.csv`) |
| `scripts/14_heterogeneity_deepening.py` | Variance split between the uniform gradient and drug-specific modification, about 46% and 54% (`heterogeneity_decomposition.csv`) |
| `scripts/24_temporal_validation.py` | Supplementary Fig. S5a, held-out-time AUROC 0.767 |
| `scripts/28_temporal_leakfree.py` | Supplementary Fig. S5a, training-only preprocessing check, AUROC 0.766 |
| `scripts/26_cross_population.py` | Supplementary Fig. S5b, country AUROC 0.62 to 0.76 among countries with at least 30 events (`n_events >= 30` in `cross_population_auroc.csv`) |
| `scripts/15_model_ladder_unfavorable.py` | Supplementary Fig. S5c, model ladder |
| `scripts/34_fair_comparison.py` | Supplementary Fig. S5c,d, nested comparison (PATCH 0.792, baseline 0.795) |
| `scripts/33_hparam_sweep.py` | Supplementary Fig. S5d, hyperparameter sweep |
| `scripts/30_calibration_auprc.py` | Supplementary Fig. S5e,f, calibration (Brier 0.114 and 0.113) |
| `scripts/37_decision_curve.py` | Figure 6 and the PATCH and resistance-class curves of Supplementary Fig. S6 |

All other manuscript results come from the current `scripts/` and from
`reproducibility/current_pipeline/`.

## Provenance

- `src/ctb/` and `scripts/` are the files of the working repository at its commit of 9 July 2026,
  the last one before the rewrite. The code is unchanged. Four module docstrings were reworded
  (scripts 28, 30, 33 and 34), so those four files differ from the commit in comments only.
- On 11 and 12 December 2026 these scripts were re-run from the raw TB Portals files in the
  environment below, the builder first and then the ten analysis scripts. The second run was made
  from this folder as laid out here, following the steps under Running. Every table that feeds a
  reported value matched the table behind the manuscript to 1e-6, with two exceptions that agree at
  the printed precision. The PATCH rung of the model ladder gave 0.78404 and 0.78426 in the two re-runs,
  against 0.78420. The
  variance split is not bit-reproducible. The table behind the manuscript gives 45.51% and 54.49%,
  and the two re-runs gave 45.44% and 54.56%, and 45.51% and 54.49%.
- Tables that the manuscript does not use were not required to match, and some do not. The other
  bootstrap tables of script 14 (drug ranking, effect modifiers and the two interval tables) vary
  between runs, and the atlas tables that script 10 writes for the culture-conversion outcome differ
  from the stored copies.
- `SHA256SUMS` lists the SHA-256 of every file in this folder.

## Environment

`requirements-historical-2026-06.txt` is the full package list of the environment these scripts
ran in (Python 3.11.15, PyTorch 2.12.0, SciPy 1.17.1, scikit-learn 1.5.1, NumPy 1.26.4,
pandas 2.2.2, on macOS, arm64). The `pyproject.toml` and `uv.lock` at the repository root pin
PyTorch 2.7.1 and SciPy 1.15.3 and are not the environment used here. The patient-grouped
validation and Supplementary Data 1 use a third, locked environment in
`reproducibility/current_pipeline/`.

## Running

The scripts need the NIH TB Portals August 2023 clinical export, which is available only under a
Data Use Agreement and is not in this repository.

```bash
cd reproducibility/historical_manuscript
python3.11 -m venv .venv
.venv/bin/pip install -r requirements-historical-2026-06.txt
export CTB_RAW_DIR=/path/to/TB_Portals_Published_Clinical_Data_August_2023
export PYTHONPATH=src
.venv/bin/python scripts/05b_build_conversion_matrices.py
.venv/bin/python scripts/24_temporal_validation.py
```

Run the builder first, then any of the other scripts. Run `24_temporal_validation.py` before
`28_temporal_leakfree.py`, which reads its table. The usage lines inside the script docstrings say
`uv run`. Use the commands above instead, so that the scripts run in this environment and not the
one locked at the repository root.

Outputs are written inside this folder. `data/processed/` holds patient-level matrices.
`results/` holds aggregate tables, figures and metrics, and `logs/` holds run logs. All three are
ignored by Git here. Do not commit or share them.
