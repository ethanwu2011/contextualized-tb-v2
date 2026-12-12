"""Subtype stability under bootstrap resampling.

Refits the K=5 contextualized model on 50 bootstrap resamples of the condition rows, each with a
new seed, and compares every refit with a reference fit. Reports the agreement of hard subtype
assignments (adjusted Rand index and per-subtype consensus after matching labels by overlap) and
the similarity of the subtype drug-coefficient profiles (cosine similarity after matching profiles,
against the similarity of unmatched profile pairs). The manuscript reports these values in Methods
(mean adjusted Rand index 0.27, profile cosine 0.86 against 0.58). Writes aggregate tables only.

Usage
-----
    uv run python scripts/18_subtype_stability.py
"""

from __future__ import annotations

import logging
import sys

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score

from ctb.config import FIGURES_DIR, TABLES_DIR, ensure_output_dirs
from ctb.data.artifacts import load_primary_matrix
from ctb.models.archetype_contextualized import (
    LinearArchetypeContextualized,
    TrainConfig,
    select_n_archetypes,
    train,
)
from ctb.utils.logging import configure_logging
from ctb.utils.reproducibility import set_global_seed
from ctb.viz.style import PALETTE, save_figure, set_style

logger = logging.getLogger(__name__)
import matplotlib.pyplot as plt  # noqa: E402

N_BOOT = 50
EPOCHS = 2000
CFG = TrainConfig(epochs=EPOCHS, lr=0.01, weight_decay=1e-3, archetype_l1=5e-4,
                  entropy_weight=1.0)
BASE_SEED = 100


def _match(ref: NDArray[np.int_], other: NDArray[np.int_], k: int) -> dict[int, int]:
    """Map ``other`` labels to ``ref`` labels by maximum patient overlap."""
    overlap = np.zeros((k, k))
    for i in range(k):
        ri = ref == i
        for j in range(k):
            overlap[i, j] = int(np.logical_and(ri, other == j).sum())
    r_idx, o_idx = linear_sum_assignment(-overlap)
    return {int(o): int(r) for r, o in zip(r_idx, o_idx, strict=True)}


def _profiles(beta: NDArray[np.float64], sub: NDArray[np.int_], k: int) -> NDArray[np.float64]:
    """Mean drug-coefficient vector of the conditions assigned to each subtype."""
    out = np.full((k, beta.shape[1]), np.nan)
    for s in range(k):
        sel = sub == s
        if sel.any():
            out[s] = beta[sel].mean(axis=0)
    return out


def _cos(a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
    if np.isnan(a).any() or np.isnan(b).any():
        return 0.0
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else 0.0


def _profile_similarity(
    ref: NDArray[np.float64], other: NDArray[np.float64]
) -> tuple[float, float]:
    """Mean cosine of matched profile pairs and of all unmatched pairs (Hungarian on cosine)."""
    k = ref.shape[0]
    sim = np.array([[_cos(ref[i], other[j]) for j in range(k)] for i in range(k)])
    r_idx, c_idx = linear_sum_assignment(-sim)
    matched = [sim[i, j] for i, j in zip(r_idx, c_idx, strict=True)]
    unmatched = [sim[i, jj] for i, j in zip(r_idx, c_idx, strict=True) for jj in range(k) if jj != j]
    return float(np.mean(matched)), float(np.mean(unmatched))


def main() -> int:
    """Compute subtype stability and write the tables + figure."""
    configure_logging()
    set_global_seed()
    ensure_output_dirs()

    data = load_primary_matrix()
    c = data["C"].astype(np.float64)
    x = data["X"].astype(np.float64)
    drugs = [s.replace("drug_", "") for s in data["drugs"]]
    y = data["y"].astype(np.float64)

    k, seed = select_n_archetypes(
        c, x, y, drug_names=drugs, k_range=range(5, 2, -1), min_subtype_frac=0.03, epochs=EPOCHS
    )
    ref_m = LinearArchetypeContextualized(
        c.shape[1], x.shape[1], n_archetypes=k, simplex=True, seed=seed
    )
    train(ref_m, c, x, y, CFG, seed=seed)
    ref = ref_m.predict_loadings(c).argmax(axis=1)
    ref_profiles = _profiles(ref_m.predict_beta(c)[0], ref, k)
    logger.info("Reference K=%d seed=%d sizes=%s", k, seed, np.bincount(ref, minlength=k).tolist())

    n = c.shape[0]
    rng = np.random.default_rng(BASE_SEED)
    same = np.zeros(n)  # fraction of bootstraps where patient stays in its reference subtype
    aris = []
    matched_cos: list[float] = []
    unmatched_cos: list[float] = []
    all_populated = 0
    for b in range(N_BOOT):
        idx = rng.integers(0, n, n)
        m = LinearArchetypeContextualized(
            c.shape[1], x.shape[1], n_archetypes=k, simplex=True, seed=BASE_SEED + b
        )
        train(m, c[idx], x[idx], y[idx], CFG, seed=BASE_SEED + b)
        sub = m.predict_loadings(c).argmax(axis=1)
        mapped = np.array([_match(ref, sub, k).get(int(s_), -1) for s_ in sub])
        same += (mapped == ref).astype(float)
        aris.append(adjusted_rand_score(ref, sub))
        m_cos, u_cos = _profile_similarity(ref_profiles, _profiles(m.predict_beta(c)[0], sub, k))
        matched_cos.append(m_cos)
        unmatched_cos.append(u_cos)
        all_populated += int((np.bincount(sub, minlength=k) / n >= 0.03).all())
        logger.info("Stability bootstrap %d/%d (ARI=%.3f, profile cosine=%.3f)",
                    b + 1, N_BOOT, aris[-1], m_cos)
    same /= N_BOOT

    rows = []
    for s in range(k):
        msk = ref == s
        rows.append({"subtype": f"S{s}", "n": int(msk.sum()), "consensus": float(same[msk].mean())})
    tab = pd.DataFrame(rows)
    tab.to_csv(TABLES_DIR / "subtype_stability.csv", index=False)
    mean_ari = float(np.mean(aris))
    pd.DataFrame([{
        "n_resamples": N_BOOT,
        "k": k,
        "reference_seed": seed,
        "ari_mean": mean_ari,
        "ari_min": float(np.min(aris)),
        "ari_max": float(np.max(aris)),
        "profile_cos_matched_mean": float(np.mean(matched_cos)),
        "profile_cos_unmatched_mean": float(np.mean(unmatched_cos)),
        "refits_with_all_subtypes_populated": all_populated,
        "consensus_min": float(tab["consensus"].min()),
        "consensus_max": float(tab["consensus"].max()),
    }]).to_csv(TABLES_DIR / "subtype_stability_summary.csv", index=False)
    logger.info("Mean ARI vs reference = %.3f; per-subtype consensus:\n%s",
                mean_ari, tab.to_string(index=False))

    set_style()
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    t = tab.sort_values("consensus")
    ax.barh(t["subtype"], t["consensus"], color=PALETTE[2])
    for i, (_, r) in enumerate(t.iterrows()):
        ax.text(r["consensus"], i, f"  {r['consensus']:.2f} (n={int(r['n'])})",
                va="center", fontsize=7)
    ax.set(xlim=(0, 1), xlabel="Bootstrap consensus (same-subtype fraction)", ylabel="Subtype",
           title=f"Subtype stability (mean ARI vs reference = {mean_ari:.2f})")
    save_figure(fig, FIGURES_DIR / "subtype_stability")
    return 0


if __name__ == "__main__":
    sys.exit(main())
