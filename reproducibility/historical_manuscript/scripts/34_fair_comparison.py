"""Fair, nested-CV head-to-head: tuned contextualized PATCH vs tuned context-LR baseline.

The model ladder compared PATCH to a *default* logistic regression. This is the nested,
tuned version: both models' hyperparameters are tuned on INNER folds and evaluated on held-out OUTER folds,
so neither is advantaged. We report each model's out-of-fold AUROC with a bootstrap 95% CI and a
paired-bootstrap comparison, plus the interpretability (populated-archetype count) of the PATCH config
the nested procedure selected.

The result is reported as obtained, whichever model it favours.

Usage
-----
    uv run python scripts/34_fair_comparison.py
"""

from __future__ import annotations

import logging
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from ctb.config import PROCESSED_DIR, TABLES_DIR, ensure_output_dirs
from ctb.data.clean import clean_regimens
from ctb.data.load import load_regimens
from ctb.models.archetype_contextualized import LinearArchetypeContextualized, TrainConfig, train
from ctb.utils.logging import configure_logging
from ctb.utils.reproducibility import set_global_seed

logger = logging.getLogger(__name__)

SEED = 0
OUTER, INNER = 5, 3
# Small honest PATCH grid for the inner tuning loop (canonical + looser, higher-capacity options).
PATCH_GRID = [
    {"k": 5, "ent": 1.0, "l1": 5e-4},   # canonical (5 interpretable subtypes)
    {"k": 8, "ent": 1.0, "l1": 5e-4},
    {"k": 8, "ent": 0.0, "l1": 0.0},    # loosest / highest-capacity
    {"k": 10, "ent": 0.0, "l1": 0.0},
]


def _fit_patch(c, x, y, cfg_d, seed=SEED):
    cfg = TrainConfig(epochs=1500, lr=0.01, weight_decay=1e-3, archetype_l1=cfg_d["l1"],
                      entropy_weight=cfg_d["ent"])
    m = LinearArchetypeContextualized(c.shape[1], x.shape[1], n_archetypes=cfg_d["k"], simplex=True,
                                      seed=seed)
    train(m, c, x, y, cfg, seed=seed)
    return m


def _boot_ci(y, p, n=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    aucs = []
    idx = np.arange(len(y))
    for _ in range(n):
        b = rng.choice(idx, len(idx), replace=True)
        if len(np.unique(y[b])) < 2:
            continue
        aucs.append(roc_auc_score(y[b], p[b]))
    return float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


def main() -> int:
    """Run the nested-CV fair comparison and write the result table."""
    configure_logging()
    set_global_seed()
    ensure_output_dirs()

    data = np.load(PROCESSED_DIR / "conversion_model_matrices.npz", allow_pickle=True)
    c = data["C"].astype(np.float64)
    x = data["X"].astype(np.float64)
    cond = list(data["cond_ids"])
    reg = clean_regimens(load_regimens())
    g = reg.groupby("condition_id")["outcome_cd"]
    unfav = g.agg(lambda s: bool(s.dropna().astype(str).isin({"died", "failure"}).any()))
    y = unfav.reindex(cond).fillna(False).astype(float).to_numpy()
    xc = np.hstack([x, c])

    oof_lr = np.zeros(len(y))
    oof_pa = np.zeros(len(y))
    chosen = []
    outer = StratifiedKFold(OUTER, shuffle=True, random_state=SEED)
    for fold, (tr, te) in enumerate(outer.split(c, y)):
        # --- LR: tune C on inner folds (LogisticRegressionCV) ---
        lr = LogisticRegressionCV(Cs=np.logspace(-3, 1, 9), cv=INNER, max_iter=2000,
                                  scoring="roc_auc").fit(xc[tr], y[tr])
        oof_lr[te] = lr.predict_proba(xc[te])[:, 1]
        # --- PATCH: pick config by inner-fold AUROC, refit on outer-train ---
        inner = StratifiedKFold(INNER, shuffle=True, random_state=SEED)
        scores = np.zeros(len(PATCH_GRID))
        for gi, cfg_d in enumerate(PATCH_GRID):
            iaucs = []
            for itr, ite in inner.split(c[tr], y[tr]):
                m = _fit_patch(c[tr][itr], x[tr][itr], y[tr][itr], cfg_d)
                iaucs.append(roc_auc_score(y[tr][ite], m.predict_proba(c[tr][ite], x[tr][ite])))
            scores[gi] = float(np.mean(iaucs))
        best = PATCH_GRID[int(scores.argmax())]
        mbest = _fit_patch(c[tr], x[tr], y[tr], best)
        oof_pa[te] = mbest.predict_proba(c[te], x[te])
        sub = mbest.predict_loadings(c[tr]).argmax(1)
        pop = int((np.bincount(sub, minlength=best["k"]) / len(sub) >= 0.03).sum())
        chosen.append({**best, "populated": pop})
        logger.info("fold %d: LR C=%.3g | PATCH picked K=%d ent=%.1f (pop %d)",
                    fold, float(lr.C_[0]), best["k"], best["ent"], pop)

    auc_lr, auc_pa = roc_auc_score(y, oof_lr), roc_auc_score(y, oof_pa)
    lo_lr, hi_lr = _boot_ci(y, oof_lr)
    lo_pa, hi_pa = _boot_ci(y, oof_pa)
    # paired bootstrap: P(PATCH >= LR)
    rng = np.random.default_rng(SEED)
    idx = np.arange(len(y))
    wins = 0
    for _ in range(2000):
        b = rng.choice(idx, len(idx), replace=True)
        if len(np.unique(y[b])) < 2:
            continue
        wins += roc_auc_score(y[b], oof_pa[b]) >= roc_auc_score(y[b], oof_lr[b])
    p_ge = wins / 2000

    out = {
        "auroc_patch_tuned": round(auc_pa, 4), "patch_ci": f"{lo_pa:.3f}-{hi_pa:.3f}",
        "auroc_lr_tuned": round(auc_lr, 4), "lr_ci": f"{lo_lr:.3f}-{hi_lr:.3f}",
        "delta_patch_minus_lr": round(auc_pa - auc_lr, 4),
        "P(PATCH>=LR)_paired_boot": round(p_ge, 3),
        "patch_config_modal_K": int(pd.Series([c2["k"] for c2 in chosen]).mode().iloc[0]),
        "patch_populated_mean": round(float(np.mean([c2["populated"] for c2 in chosen])), 1),
    }
    pd.DataFrame([out]).to_csv(TABLES_DIR / "fair_comparison.csv", index=False)
    logger.info("=== FAIR (nested-CV) COMPARISON ===")
    logger.info("PATCH (tuned): %.4f [%.3f-%.3f]", auc_pa, lo_pa, hi_pa)
    logger.info("LR    (tuned): %.4f [%.3f-%.3f]", auc_lr, lo_lr, hi_lr)
    logger.info("delta (PATCH-LR): %+.4f | P(PATCH>=LR) paired-boot = %.3f", auc_pa - auc_lr, p_ge)
    logger.info("nested procedure selected PATCH K(modal)=%d, mean populated=%.1f",
                out["patch_config_modal_K"], out["patch_populated_mean"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
