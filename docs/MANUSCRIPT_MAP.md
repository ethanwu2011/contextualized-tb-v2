# How the manuscript maps to this repository

This page says which code produced each result in the PATCH manuscript, and what the stricter
analyses under `reproducibility/current_pipeline/` found. Read it before the other documents.

## Two analysis layers

The manuscript reports two layers of analysis and names both in its Methods.

| Layer | Cohort and outcome | Where it is reported | Code |
|---|---|---|---|
| Historical profile analyses | 10,653 condition records from 10,441 patients, 335 context features, died or failure recorded on any regimen line | Figures 1 to 6, Tables 1 and 2, Supplementary Figs. S1 to S7 | `scripts/` and `figures/` at the repository root. Figure 4a, Figure 6 and Supplementary Figs. S3, S5 and S6 use the earlier script versions in `reproducibility/historical_manuscript/` |
| Patient-grouped validation | 9,647 assessed conditions from 9,481 patients, final died or failure against cured or completed | The prediction paragraph of Results, Methods (Validation) and Supplementary Data 1 | `reproducibility/current_pipeline/validation/` |

The figure table in `README.md` maps each figure and supplementary figure to its script.

## What `reproducibility/current_pipeline/` is

It was written after the historical analyses as a complete, stricter re-analysis on the
patient-grouped cohort. The manuscript takes its validation results from it. The folder also holds
analyses, cohort definitions and figure templates that the manuscript does not use, and several of
its documents were written before the manuscript took its final form. Where those documents call
part of the historical analysis "legacy" or describe a "strict" definition, they describe the design
of that pipeline. They do not mean that a result in the manuscript was withdrawn.

## Stricter analyses and where the manuscript reports them

| Analysis | Code | Result | In the manuscript |
|---|---|---|---|
| Subtype stability under bootstrap resampling of the historical model | `scripts/18_subtype_stability.py` | 50 resamples of the condition rows, each with a new seed. Agreement of hard assignments with the reference fit, mean adjusted Rand index 0.27 (0.14 to 0.40). Matched subtype drug-coefficient profiles, mean cosine 0.86, against 0.58 for unmatched pairs | Methods, From archetypes to subtypes |
| Conditional overlap of regimen components | `reproducibility/current_pipeline/scripts/run_aggregate_sensitivities.py` | Receipt of each of the 26 components was predicted from context and the other components. Median AUROC 0.97. None of the 26 met the overlap criterion (predicted receipt between 10% and 90% in at least half of conditions and an effective sample size of at least 50 in each arm) | Methods, Identifiability and the positivity audit |
| Cell support and uncertainty in the patient-grouped pipeline | `reproducibility/current_pipeline/scripts/run_shared_profile_full_pipeline_stability.py` | 104 of 130 profile-by-regimen cells met the marginal support threshold. 37 of these had full-pipeline bootstrap intervals excluding zero | Methods, Identifiability and the positivity audit. The 61 of 130 in Results is the receipt-fraction audit of the historical model (`scripts/35_positivity_audit.py`) |
| Profile refit under six initializations in the patient-grouped pipeline | `reproducibility/current_pipeline/scripts/run_shared_profile_full_pipeline_stability.py` | 15 seed pairs. Coefficient-surface cosine, median 0.92 and minimum 0.91. The ordering of the five profile event rates was the same in every pair. Hard assignments, median adjusted Rand index 0.36 | Methods, Validation |
| Brazilian cohort rebuilt from the source files | `reproducibility/current_pipeline/scripts/run_brazil_source_rebuild_audit.py` | The 298,900-case cohort of the manuscript is reproduced exactly from the five SINAN files. A strict cohort of 296,079 cases uses corrected field coding and excludes cases notified post mortem. In it the profile score had AUROC 0.724 (0.723 to 0.731 across seven seeds), a seven-feature logistic model 0.730 and resistance class alone 0.549. The HIV-enriched profile was the highest-risk profile in both registries in five of seven seeds | Methods, External validation. Figure 5 and the Results use the 298,900-case cohort |
| Number of archetypes in the patient-grouped pipeline | `reproducibility/current_pipeline/scripts/run_shared_k_sensitivity.py` | Held-out AUROC 0.803, 0.805, 0.807, 0.805, 0.802 and 0.804 for K = 3 to 8. Hard assignments were most stable at K = 3 | Not reported. Supplementary Fig. S2c shows the K sweep of the historical model |
| Recalibrated decision curve in Brazil | `reproducibility/current_pipeline/scripts/run_brazil_source_rebuild_audit.py` | After recalibration on 2015 to 2017, the mean net-benefit difference between the profile score and the logistic model in 2018 to 2019 was 0.0004 | Not reported. Supplementary Fig. S6 shows the unrecalibrated curves and states that the two models perform equivalently in Brazil |
| Literature review of the 23 flagged cells | `figures/source_data/fig4_literature_validation.csv`, `docs/EVIDENCE_LEDGER.md` | Post hoc and interpretive. It does not establish causality | Figure 4c,d. The later pipeline does not use it |

The restricted TB Portals data are not in this repository, so the numbers above can be regenerated
only by an approved data holder. The SINAN files are public.
