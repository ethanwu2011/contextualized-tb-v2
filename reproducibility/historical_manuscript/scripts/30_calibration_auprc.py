"""Calibration and AUPRC for the unfavorable-outcome model.

The main figures report AUROC only; at 16.3% prevalence a clinical-map paper should also show
calibration and precision-recall. This computes 5-fold out-of-fold predictions for the contextualized
PATCH model and the concatenated-context logistic baseline on the died/failure outcome, and writes the
calibration bins, PR points, AUPRC, and Brier score. Writes aggregate curves only (no per-patient
rows).

Usage
-----
    uv run python scripts/30_calibration_auprc.py
"""

from __future__ import annotations

import logging
import sys

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve
from sklearn.model_selection import StratifiedKFold

from ctb.config import PROCESSED_DIR, TABLES_DIR, ensure_output_dirs
from ctb.data.clean import clean_regimens
from ctb.data.load import load_regimens
from ctb.models.archetype_contextualized import LinearArchetypeContextualized, TrainConfig, train
from ctb.utils.logging import configure_logging
from ctb.utils.reproducibility import set_global_seed

logger = logging.getLogger(__name__)

K = 5
SEED = 0
CFG = TrainConfig(epochs=2000, lr=0.01, weight_decay=1e-3, archetype_l1=5e-4, entropy_weight=1.0)


def main() -> int:
    """Compute OOF calibration + PR curves for PATCH and the context-LR baseline."""
    configure_logging()
    set_global_seed()
    ensure_output_dirs()

    data = np.load(PROCESSED_DIR / "conversion_model_matrices.npz", allow_pickle=True)
    c = data["C"].astype(np.float64)
    x = data["X"].astype(np.float64)
    cond_ids = list(data["cond_ids"])

    reg = clean_regimens(load_regimens())
    g = reg.groupby("condition_id")["outcome_cd"]
    unfav = g.agg(lambda s: bool(s.dropna().astype(str).isin({"died", "failure"}).any()))
    y = unfav.reindex(cond_ids).fillna(False).astype(int).to_numpy(np.int64)

    xc = np.hstack([x, c])
    oof_patch = np.zeros(len(y))
    oof_lr = np.zeros(len(y))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for fold, (tr, te) in enumerate(skf.split(c, y)):
        m = LinearArchetypeContextualized(c.shape[1], x.shape[1], n_archetypes=K, simplex=True,
                                          seed=SEED)
        train(m, c[tr], x[tr], y[tr].astype(np.float64), CFG, seed=SEED)
        oof_patch[te] = m.predict_proba(c[te], x[te])
        lr = LogisticRegression(max_iter=2000).fit(xc[tr], y[tr])
        oof_lr[te] = lr.predict_proba(xc[te])[:, 1]
        logger.info("fold %d done", fold)

    rows = []
    for name, p in [("PATCH", oof_patch), ("context_LR", oof_lr)]:
        ap = average_precision_score(y, p)
        brier = brier_score_loss(y, p)
        frac_pos, mean_pred = calibration_curve(y, p, n_bins=10, strategy="quantile")
        prec, rec, _ = precision_recall_curve(y, p)
        # store calibration bins
        for mp, fp in zip(mean_pred, frac_pos, strict=True):
            rows.append({"model": name, "kind": "calibration", "x": round(float(mp), 4),
                         "y": round(float(fp), 4), "auprc": round(float(ap), 4),
                         "brier": round(float(brier), 4)})
        # store a downsampled PR curve (<=100 points)
        idx = np.linspace(0, len(rec) - 1, min(100, len(rec))).astype(int)
        for ri, pi in zip(rec[idx], prec[idx], strict=True):
            rows.append({"model": name, "kind": "pr", "x": round(float(ri), 4),
                         "y": round(float(pi), 4), "auprc": round(float(ap), 4),
                         "brier": round(float(brier), 4)})
        logger.info("%s: AUPRC=%.3f  Brier=%.3f  (prevalence %.3f)", name, ap, brier, y.mean())

    pd.DataFrame(rows).to_csv(TABLES_DIR / "calibration_auprc.csv", index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
