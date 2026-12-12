"""Model ladder on the primary outcome (unfavorable treatment response = died OR failure).

The "value of context" figure: out-of-fold AUROC climbing from a population model -> + context ->
+ contextualized archetypes, with bootstrap 95% CIs and paired-bootstrap significance vs the
previous rung. Establishes that contextualization captures structure a one-size-fits-all model
misses on the died/failure endpoint.

Usage
-----
    uv run python scripts/15_model_ladder_unfavorable.py
"""

from __future__ import annotations

import logging
import sys

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from ctb.config import METRICS_DIR, PROCESSED_DIR, SEED, TABLES_DIR, ensure_output_dirs
from ctb.data.clean import clean_regimens
from ctb.data.load import load_regimens
from ctb.models.archetype_contextualized import LinearArchetypeContextualized, TrainConfig, train
from ctb.utils.logging import configure_logging
from ctb.utils.reproducibility import set_global_seed
from ctb.viz.contextualized_figures import figure_model_ladder

logger = logging.getLogger(__name__)


def _oof_lr(
    feats: NDArray[np.float64], y: NDArray[np.int_], cv: StratifiedKFold
) -> NDArray[np.float64]:
    """Out-of-fold logistic-regression probabilities."""
    oof = np.zeros(len(y))
    for tr, te in cv.split(feats, y):
        lr = LogisticRegression(max_iter=2000).fit(feats[tr], y[tr])
        oof[te] = lr.predict_proba(feats[te])[:, 1]
    return oof


def _oof_ctx(
    x: NDArray[np.float64], c: NDArray[np.float64], y: NDArray[np.int_], cv: StratifiedKFold, k: int,
    entropy: float = 1.0,
) -> NDArray[np.float64]:
    """Out-of-fold contextualized-model probabilities (K archetypes, simplex).

    ``entropy`` is the load-balancing weight: 1.0 = canonical interpretability operating point (five
    balanced subtypes); 0.0 = accuracy operating point (penalty off, subtypes free to collapse).
    """
    oof = np.zeros(len(y))
    for tr, te in cv.split(c, y):
        m = LinearArchetypeContextualized(c.shape[1], x.shape[1], n_archetypes=k, simplex=True)
        cfg = TrainConfig(epochs=2000, lr=0.01, weight_decay=1e-3, archetype_l1=5e-4,
                          entropy_weight=entropy)
        train(m, c[tr], x[tr], y[tr], cfg)
        oof[te] = m.predict_proba(c[te], x[te])
    return oof


def _auc_ci(
    y: NDArray[np.int_], s: NDArray[np.float64], n_boot: int = 1000
) -> tuple[float, float, float]:
    """AUROC with percentile bootstrap 95% CI."""
    rng = np.random.default_rng(SEED)
    n = len(y)
    stats = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if len(np.unique(y[i])) < 2:
            continue
        stats.append(roc_auc_score(y[i], s[i]))
    return roc_auc_score(y, s), float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def _paired_p(
    y: NDArray[np.int_], sa: NDArray[np.float64], sb: NDArray[np.float64], n_boot: int = 2000
) -> float:
    """Two-sided paired bootstrap p-value for AUROC(sa) - AUROC(sb)."""
    rng = np.random.default_rng(0)
    n = len(y)
    diffs = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if len(np.unique(y[i])) < 2:
            continue
        diffs.append(roc_auc_score(y[i], sa[i]) - roc_auc_score(y[i], sb[i]))
    diffs_arr = np.asarray(diffs)
    return float(2 * min((diffs_arr <= 0).mean(), (diffs_arr >= 0).mean()))


def main() -> int:
    """Generate the model-ladder figure for the died/failure outcome.

    Returns
    -------
    int
        Exit code.
    """
    configure_logging()
    set_global_seed()
    ensure_output_dirs()

    data = np.load(PROCESSED_DIR / "conversion_model_matrices.npz", allow_pickle=True)
    x, c = data["X"].astype(np.float64), data["C"].astype(np.float64)
    cond_ids = list(data["cond_ids"])
    reg = clean_regimens(load_regimens())
    grp = reg.groupby("condition_id")["outcome_cd"]
    unfav = grp.agg(lambda s: bool(s.dropna().astype(str).isin({"died", "failure"}).any()))
    y = unfav.reindex(cond_ids).fillna(False).astype(int).to_numpy()
    logger.info("Outcome = died OR failure: %.1f%% positive", 100 * y.mean())

    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    preds = {
        "Population (treatments only)": _oof_lr(x, y, cv),
        "Context only (prognosis)": _oof_lr(c, y, cv),
        "+ Context (concatenated)": _oof_lr(np.hstack([x, c]), y, cv),
        "+ Contextualized archetypes": _oof_ctx(x, c, y, cv, k=5),
    }
    rows = []
    prev: str | None = None
    for nm in preds:
        auc, lo, hi = _auc_ci(y, preds[nm])
        p = _paired_p(y, preds[nm], preds[prev]) if prev else np.nan
        rows.append({"model": nm, "auc": auc, "ci_low": lo, "ci_high": hi, "p_vs_prev": p})
        prev = nm
    ladder = pd.DataFrame(rows)
    ladder.to_csv(TABLES_DIR / "model_ladder_unfavorable.csv", index=False)
    figure_model_ladder(ladder, name="model_ladder_unfavorable")
    (METRICS_DIR / "model_ladder_unfavorable.json").write_text(
        ladder.set_index("model")[["auc", "p_vs_prev"]].round(4).to_json(indent=2)
    )
    logger.info("Model ladder (died/failure):\n%s", ladder.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
