"""Hyperparameter sweep: how much discrimination can the archetype model actually buy?

Maps the accuracy <-> interpretability frontier of the contextualized archetype model on the primary
died/failure outcome. For a grid over K, the entropy load-balancing weight, the archetype L1, and the
learning rate, computes 5-fold out-of-fold AUROC and the number of populated archetypes (>=3%), and
compares to the concatenated-context logistic baseline (the model PATCH "matches but does not beat").

The point is to report the trade-off directly. The sweep checks whether the canonical config was
under-tuned and whether a looser, less-interpretable config can reach or exceed the baseline.

Usage
-----
    uv run python scripts/33_hparam_sweep.py
"""

from __future__ import annotations

import logging
import sys
from itertools import product

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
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
N_SPLITS = 5
# Grid (kept focused so it finishes in minutes). The canonical config is K=5, ent=1.0, l1=5e-4, lr=0.01.
KS = [5, 6, 8, 10]
ENTROPY = [0.0, 1.0]
L1 = [0.0, 5e-4]
LR = [0.01, 0.02]


def _oof(c: np.ndarray, x: np.ndarray, y: np.ndarray, k: int, ent: float, l1: float,
         lr: float) -> tuple[float, float]:
    """Return (5-fold OOF AUROC, mean populated-archetype count) for one config."""
    cfg = TrainConfig(epochs=1500, lr=lr, weight_decay=1e-3, archetype_l1=l1, entropy_weight=ent)
    oof = np.zeros(len(y))
    pops = []
    for tr, te in StratifiedKFold(N_SPLITS, shuffle=True, random_state=SEED).split(c, y):
        m = LinearArchetypeContextualized(c.shape[1], x.shape[1], n_archetypes=k, simplex=True,
                                          seed=SEED)
        train(m, c[tr], x[tr], y[tr], cfg, seed=SEED)
        oof[te] = m.predict_proba(c[te], x[te])
        sub = m.predict_loadings(c[tr]).argmax(1)
        pops.append(int((np.bincount(sub, minlength=k) / len(sub) >= 0.03).sum()))
    return roc_auc_score(y, oof), float(np.mean(pops))


def main() -> int:
    """Run the sweep and write the accuracy-vs-interpretability frontier table."""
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

    # Baseline: concatenated-context logistic regression (the bar PATCH matches).
    oof_lr = np.zeros(len(y))
    xc = np.hstack([x, c])
    for tr, te in StratifiedKFold(N_SPLITS, shuffle=True, random_state=SEED).split(c, y):
        lr_m = LogisticRegression(max_iter=2000).fit(xc[tr], y[tr])
        oof_lr[te] = lr_m.predict_proba(xc[te])[:, 1]
    base = roc_auc_score(y, oof_lr)
    logger.info("Concatenated-context LR baseline OOF AUROC = %.4f", base)

    rows = []
    for k, ent, l1, lr in product(KS, ENTROPY, L1, LR):
        auc, pop = _oof(c, x, y, k, ent, l1, lr)
        canonical = (k == 5 and ent == 1.0 and l1 == 5e-4 and lr == 0.01)
        rows.append({"K": k, "entropy": ent, "l1": l1, "lr": lr, "oof_auroc": round(auc, 4),
                     "populated": round(pop, 1), "vs_baseline": round(auc - base, 4),
                     "canonical": canonical})
        logger.info("K=%2d ent=%.1f l1=%.0e lr=%.2f -> AUROC %.4f (pop %.1f) %s",
                    k, ent, l1, lr, auc, pop, "<= CANONICAL" if canonical else "")

    df = pd.DataFrame(rows).sort_values("oof_auroc", ascending=False).reset_index(drop=True)
    df.attrs["baseline"] = base
    df.to_csv(TABLES_DIR / "hparam_sweep.csv", index=False)
    best = df.iloc[0]
    canon = df[df["canonical"]].iloc[0]
    logger.info("=== FRONTIER ===")
    logger.info("baseline (concat LR): %.4f", base)
    logger.info("best config: K=%d ent=%.1f l1=%.0e lr=%.2f -> AUROC %.4f (pop %.1f), %+.4f vs baseline",
                best["K"], best["entropy"], best["l1"], best["lr"], best["oof_auroc"],
                best["populated"], best["vs_baseline"])
    logger.info("canonical (K=5): AUROC %.4f (pop %.1f), %+.4f vs baseline",
                canon["oof_auroc"], canon["populated"], canon["vs_baseline"])
    logger.info("# configs beating baseline: %d / %d", int((df["vs_baseline"] > 0).sum()), len(df))
    return 0


if __name__ == "__main__":
    sys.exit(main())
