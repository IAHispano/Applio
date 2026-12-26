"""Statistical analysis helpers modeled directly after lars76/pitch-benchmark.

Provides:
  - Seeded bootstrap 95% confidence intervals
  - Pairwise two-sided Wilcoxon signed-rank tests with Holm-Bonferroni correction
  - Leaderboard Beats / Loses to / Undetermined tallies
"""

from typing import Dict, List, Tuple

import numpy as np
from scipy.stats import wilcoxon


def bootstrap_ci(
    values: List[float],
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Return (mean, ci_low, ci_high) via seeded non-parametric bootstrap."""
    arr = np.asarray(
        [v for v in values if v is not None and not np.isnan(v)], dtype=np.float64
    )
    if len(arr) == 0:
        return float("nan"), float("nan"), float("nan")
    mean = float(np.mean(arr))
    if len(arr) == 1:
        return mean, mean, mean
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    means = np.mean(arr[idx], axis=1)
    lo = float(np.quantile(means, alpha / 2.0))
    hi = float(np.quantile(means, 1.0 - alpha / 2.0))
    return mean, lo, hi


def pairwise_significance(
    model_scores: Dict[str, Dict[str, float]],
    alpha: float = 0.05,
    higher_is_better: bool = True,
) -> Dict[str, Dict[str, int]]:
    """Compute Beats / Loses to / Undetermined counts using Wilcoxon + Holm-Bonferroni.

    Args:
        model_scores: mapping model_name -> {sample_key: score}
        alpha: family-wise significance threshold (default: 0.05)
        higher_is_better: True if larger score means better model

    Returns:
        mapping model_name -> {"beats": int, "loses": int, "undetermined": int}
    """
    models = sorted(model_scores.keys())
    tallies = {m: {"beats": 0, "loses": 0, "undetermined": 0} for m in models}
    if len(models) < 2:
        return tallies

    pairs = []
    for i in range(len(models)):
        for j in range(i + 1, len(models)):
            m1, m2 = models[i], models[j]
            shared = sorted(set(model_scores[m1].keys()) & set(model_scores[m2].keys()))
            v1 = np.array([model_scores[m1][k] for k in shared], dtype=np.float64)
            v2 = np.array([model_scores[m2][k] for k in shared], dtype=np.float64)
            mask = (~np.isnan(v1)) & (~np.isnan(v2))
            v1, v2 = v1[mask], v2[mask]
            diff = v1 - v2
            nz = diff[np.abs(diff) > 1e-12]
            if len(nz) < 6:
                p_val = 1.0
            else:
                try:
                    _, p_val = wilcoxon(nz, alternative="two-sided")
                    p_val = float(p_val)
                except Exception:
                    p_val = 1.0
            mean_diff = float(np.mean(diff)) if len(diff) > 0 else 0.0
            pairs.append((m1, m2, p_val, mean_diff))

    # Holm-Bonferroni step-down multiple-comparison adjustment
    order = sorted(range(len(pairs)), key=lambda k: pairs[k][2])
    m_tests = len(pairs)
    significant = [False] * m_tests
    for rank, idx in enumerate(order):
        thresh = alpha / float(m_tests - rank)
        if pairs[idx][2] <= thresh:
            significant[idx] = True
        else:
            break

    for idx, (m1, m2, _, mean_diff) in enumerate(pairs):
        if not significant[idx] or abs(mean_diff) < 1e-12:
            tallies[m1]["undetermined"] += 1
            tallies[m2]["undetermined"] += 1
        else:
            m1_wins = (mean_diff > 0) if higher_is_better else (mean_diff < 0)
            if m1_wins:
                tallies[m1]["beats"] += 1
                tallies[m2]["loses"] += 1
            else:
                tallies[m2]["beats"] += 1
                tallies[m1]["loses"] += 1

    return tallies
