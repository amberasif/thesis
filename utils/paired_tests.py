"""Paired tests for CV fold metrics (no scipy required)."""

from __future__ import annotations

import math

import numpy as np


def paired_bootstrap_ci(
    a: np.ndarray,
    b: np.ndarray,
    *,
    n_boot: int = 5000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict:
    """
    Paired bootstrap on differences d = b - a.
    Returns mean diff, percentile CI, and two-sided p approx (share of boots with mean<=0 or >=0).
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    n = len(a)
    if n < 2:
        return {"n": n, "mean_diff": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "p_approx": float("nan")}
    d = b - a
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[i] = float(d[idx].mean())
    mean_diff = float(d.mean())
    lo = float(np.quantile(boots, alpha / 2))
    hi = float(np.quantile(boots, 1 - alpha / 2))
    # two-sided p: twice the smaller tail beyond 0
    p_left = float(np.mean(boots <= 0))
    p_right = float(np.mean(boots >= 0))
    p_approx = float(min(1.0, 2 * min(p_left, p_right)))
    return {
        "n": n,
        "mean_diff": mean_diff,
        "ci_low": lo,
        "ci_high": hi,
        "p_approx": p_approx,
        "method": "paired_bootstrap",
    }


def wilcoxon_signed_rank(a: np.ndarray, b: np.ndarray) -> dict:
    """
    Two-sided Wilcoxon signed-rank on paired differences b-a.
    Uses normal approximation with continuity correction (no scipy).
    Zeros (ties at 0) are dropped (Pratt-free, classic Wilcoxon).
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    d = (b - a)[mask]
    d = d[d != 0]
    n = len(d)
    if n < 5:
        return {"n": n, "W": float("nan"), "z": float("nan"), "p_approx": float("nan"), "method": "wilcoxon"}
    abs_d = np.abs(d)
    order = np.argsort(abs_d)
    ranks = np.empty(n, dtype=np.float64)
    # average ranks for ties in |d|
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs_d[order[j + 1]] == abs_d[order[i]]:
            j += 1
        avg = 0.5 * (i + 1 + j + 1)
        ranks[order[i : j + 1]] = avg
        i = j + 1
    w_pos = float(ranks[d > 0].sum())
    w_neg = float(ranks[d < 0].sum())
    w = min(w_pos, w_neg)
    # expected mean/var under H0
    mu = n * (n + 1) / 4.0
    # tie correction for variance
    _, counts = np.unique(abs_d, return_counts=True)
    tie_term = np.sum(counts ** 3 - counts) / 48.0
    sigma = math.sqrt(max(1e-12, n * (n + 1) * (2 * n + 1) / 24.0 - tie_term))
    z = (w - mu + 0.5) / sigma  # continuity correction toward mean
    # two-sided from normal
    p = float(2 * (1 - _norm_cdf(abs(z))))
    p = min(1.0, max(0.0, p))
    return {
        "n": n,
        "W": w,
        "W_pos": w_pos,
        "W_neg": w_neg,
        "z": float(z),
        "p_approx": p,
        "mean_diff": float((b - a)[mask].mean()),
        "method": "wilcoxon_signed_rank_normal_approx",
        "note": "Folds from repeated CV are not fully independent; treat p as descriptive.",
    }


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def align_fold_metric(folds_a: list[dict], folds_b: list[dict], key: str) -> tuple[np.ndarray, np.ndarray]:
    """Align folds by (repeat, fold) for paired comparison."""
    map_b = {(f["repeat"], f["fold"]): f for f in folds_b}
    va, vb = [], []
    for fa in folds_a:
        k = (fa["repeat"], fa["fold"])
        if k not in map_b:
            continue
        xa, xb = fa.get(key), map_b[k].get(key)
        if xa is None or xb is None:
            continue
        if isinstance(xa, float) and (xa != xa):
            continue
        if isinstance(xb, float) and (xb != xb):
            continue
        va.append(float(xa))
        vb.append(float(xb))
    return np.array(va, dtype=np.float64), np.array(vb, dtype=np.float64)
