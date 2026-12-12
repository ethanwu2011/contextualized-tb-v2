"""All-context heterogeneity atlas (Method B) across three outcomes.

Trains the single joint 344-feature contextualized model (the headline model that gives every
patient a personalized treatment-effect vector ``beta(C_i)``) and decomposes that per-patient
variation across **every interpretable context** — demographics, comorbidities, resistance, per-drug
DST, imaging, lineage, and region — for three different outcomes on the *same* cohort:

* ``conversion``       — culture conversion (microbiological efficacy; bugs cleared),
* ``mortality``        — all-cause mortality,
* ``intensification``  — treatment intensification (escalation past the initial regimen).

For each outcome it writes a full ``heterogeneity_atlas_{outcome}.csv`` table (all contexts) and a
clustered heatmap of the most heterogeneous contexts. See
:func:`ctb.models.archetype_contextualized.heterogeneity_atlas` for the method and its caveats.

Usage
-----
    uv run python scripts/10_heterogeneity_atlas.py
"""

from __future__ import annotations

import logging
import sys

import numpy as np
import pandas as pd

from ctb.config import PROCESSED_DIR, TABLES_DIR, ensure_output_dirs
from ctb.data.clean import clean_patient_cases, clean_regimens
from ctb.data.context import build_context_masks, build_context_matrix
from ctb.data.load import load_biochemistry, load_patient_cases, load_regimens
from ctb.data.outcomes import derive_treatment_intensification
from ctb.models.archetype_contextualized import atlas_bootstrap, scan_from_atlas_boot
from ctb.utils.logging import configure_logging
from ctb.utils.reproducibility import set_global_seed
from ctb.viz.contextualized_figures import figure_heterogeneity_clustermap

logger = logging.getLogger(__name__)

# Level values that denote missingness rather than a real patient context (excluded from the atlas).
FIG_TOP_N = 45  # contexts shown in each clustermap (full set is always written to CSV)

_OUTCOME_TITLES = {
    "conversion": "Culture-conversion treatment-effect heterogeneity",
    "unfavorable": "Unfavorable-outcome (died/failure) treatment-effect heterogeneity",
    "intensification": "Treatment-intensification effect heterogeneity",
}




def main() -> int:
    """Run the Method-B heterogeneity atlas for all three outcomes.

    Returns
    -------
    int
        Process exit code.
    """
    configure_logging()
    set_global_seed()
    ensure_output_dirs()

    data = np.load(PROCESSED_DIR / "conversion_model_matrices.npz", allow_pickle=True)
    c = data["C"].astype(np.float64)
    x = data["X"].astype(np.float64)
    drugs = [s.replace("drug_", "") for s in data["drugs"]]
    cond_ids = list(data["cond_ids"])

    # Raw context (for interpretable masks/labels) and the three outcomes on the same cohort.
    pc = clean_patient_cases(load_patient_cases())
    reg = clean_regimens(load_regimens())
    bx = load_biochemistry()
    c_raw, spec = build_context_matrix(pc, bx, cond_ids)
    c_raw = c_raw.reindex(pd.Index(cond_ids, name="condition_id"))
    masks = build_context_masks(c_raw, spec)

    # Primary mortality-family endpoint: unfavorable treatment response (died OR failure), which has
    # higher power than death-only and excludes administrative loss-to-follow-up.
    grp = reg.groupby("condition_id")["outcome_cd"]
    unfav = grp.agg(lambda s: bool(s.dropna().astype(str).isin({"died", "failure"}).any()))
    unfav = unfav.reindex(cond_ids).fillna(False).astype(int)
    ti = derive_treatment_intensification(pc, reg).reindex(cond_ids)["treatment_intensification"]
    outcomes = {
        "conversion": data["y"].astype(np.float64),
        "unfavorable": unfav.to_numpy(dtype=np.float64),
        "intensification": ti.astype(int).to_numpy(dtype=np.float64),
    }

    for outcome, y in outcomes.items():
        logger.info("=== Heterogeneity atlas: %s (prevalence %.1f%%) ===", outcome, 100 * y.mean())
        # One bootstrap of the joint model; derive both the raw and interaction-isolated views.
        boot, names = atlas_bootstrap(c, x, y, masks, n_archetypes=5, n_boot=40, epochs=2000)
        for view, center in (("raw", False), ("interaction", True)):
            scan = scan_from_atlas_boot(boot, names, drugs, center_drugs=center)
            scan = scan.sort_values("pval").reset_index(drop=True)
            stem = f"heterogeneity_atlas_{outcome}_{view}"
            scan.to_csv(TABLES_DIR / f"{stem}.csv", index=False)
            n_sig = int(scan["significant"].sum())
            logger.info("%s [%s]: %d of %d pairs significant", outcome, view, n_sig, len(scan))
            suffix = "" if view == "raw" else " (drug-specific)"
            figure_heterogeneity_clustermap(
                scan,
                name=stem,
                top_n=FIG_TOP_N,
                title=_OUTCOME_TITLES[outcome] + suffix,
            )

    logger.info("Heterogeneity atlas complete for %d outcomes (raw + interaction).", len(outcomes))
    return 0


if __name__ == "__main__":
    sys.exit(main())
