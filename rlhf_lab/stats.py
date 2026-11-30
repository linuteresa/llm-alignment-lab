"""Uncertainty estimates for every reported number.

Two sources of noise matter here, and they are handled separately:

1. **Sampling noise** (within one run). Each policy is evaluated by sampling
   K replies to every eval prompt, so sampling again would give somewhat
   different numbers. Within one seed we use a percentile bootstrap that is
   *stratified by prompt* (resample the K replies inside each prompt) and
   *paired by prompt* when comparing two policies, so prompt difficulty
   cancels out of the comparison.

2. **Training-seed noise** (between runs). RL from a tiny model is noisy: the
   same config with a different seed can land somewhere quite different.
   Across seeds we report the mean and a Student-t 95% confidence interval for
   the mean, ``mean +/- t * sd / sqrt(n)``. Each per-seed value already contains
   that seed's sampling noise, so this interval covers both sources; it is the
   one to quote. (In this repo the two are of similar size: within-seed win-rate
   intervals have half-width ~0.07, across-seed ones 0.03-0.13.)

Proportions from a single run (e.g. GRPO solve rate on N problems) get a
Wilson score interval, which behaves well near 0 and 1 where the normal
approximation breaks down.

Everything is plain numpy with a fixed RNG seed, so the intervals are
reproducible.
"""

from __future__ import annotations

import math
from typing import Callable, Dict, Sequence

import numpy as np

# Two-sided 97.5% quantiles of Student's t for df = 1..30 (avoids a scipy
# dependency). Beyond 30 we fall back to the normal quantile.
_T975 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
         2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
         2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042]


def t_quantile_975(df: int) -> float:
    if df < 1:
        return float("nan")
    return _T975[df - 1] if df <= len(_T975) else 1.96


def mean_ci_t(values: Sequence[float], bounds=None) -> Dict[str, float]:
    """Mean and 95% t-interval across independent runs (e.g. seeds).

    ``bounds=(0, 1)`` clips the interval to the metric's possible range
    (e.g. win rates), since the t-interval itself is unbounded.
    """
    x = np.asarray(values, dtype=float)
    n = len(x)
    m = float(x.mean()) if n else float("nan")
    if n < 2:
        return {"mean": m, "lo": float("nan"), "hi": float("nan"),
                "sd": float("nan"), "n": n}
    sd = float(x.std(ddof=1))
    half = t_quantile_975(n - 1) * sd / math.sqrt(n)
    lo, hi = m - half, m + half
    if bounds is not None:
        lo, hi = max(lo, bounds[0]), min(hi, bounds[1])
    return {"mean": m, "lo": lo, "hi": hi, "sd": sd, "n": n}


def bootstrap_ci(values: Sequence[float], stat: Callable = np.mean,
                 n_boot: int = 2000, seed: int = 0) -> Dict[str, float]:
    """Percentile-bootstrap 95% interval of ``stat`` over one sample."""
    x = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    boots = np.array([stat(x[i]) for i in idx])
    return {"mean": float(stat(x)), "lo": float(np.percentile(boots, 2.5)),
            "hi": float(np.percentile(boots, 97.5)), "n": len(x)}


def _win_prob(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per-prompt P(sample from A beats sample from B); ties count 0.5.

    a, b: [..., P, K] scores (K samples per prompt). Returns [..., P].
    """
    diff = a[..., :, :, None] - b[..., :, None, :]          # [..., P, K, K]
    w = np.where(diff > 0, 1.0, np.where(diff == 0, 0.5, 0.0))
    return w.mean(axis=(-1, -2))


def paired_bootstrap(a, b, n_boot: int = 2000, seed: int = 0) -> Dict[str, Dict]:
    """Compare policy A with policy B on the same prompts.

    ``a`` and ``b`` are [P, K] arrays: K sampled replies to each of P prompts
    (a 1-D array is treated as K=1). The win rate is the probability that a
    random reply from A beats a random reply from B *to the same prompt*,
    averaged over prompts. The comparison is paired by prompt, so differences in
    prompt difficulty cancel out.

    The bootstrap is stratified by prompt: each replicate keeps every prompt and
    resamples the K replies within it. This measures how much the numbers would
    move if each policy were sampled again on the same prompts. (The eval
    prompt set is the full set of task prompts, not a sample from a larger
    population, so prompts themselves are not resampled.)
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.ndim == 1:
        a, b = a[:, None], b[:, None]
    assert a.shape[0] == b.shape[0], "paired bootstrap needs the same prompts"
    rng = np.random.default_rng(seed)
    P, Ka = a.shape
    Kb = b.shape[1]
    rows = np.arange(P)[None, :, None]
    ia = rng.integers(0, Ka, size=(n_boot, P, Ka))
    ib = rng.integers(0, Kb, size=(n_boot, P, Kb))
    a_b, b_b = a[rows, ia], b[rows, ib]                       # [n_boot, P, K]
    wins = _win_prob(a_b, b_b).mean(axis=-1)
    diffs = a_b.mean(axis=(-1, -2)) - b_b.mean(axis=(-1, -2))
    return {
        "win_rate": {"mean": float(_win_prob(a, b).mean()),
                     "lo": float(np.percentile(wins, 2.5)),
                     "hi": float(np.percentile(wins, 97.5))},
        "mean_diff": {"mean": float(a.mean() - b.mean()),
                      "lo": float(np.percentile(diffs, 2.5)),
                      "hi": float(np.percentile(diffs, 97.5))},
        "n_prompts": P, "n_samples": int(Ka),
    }


def stratified_mean_ci(x, n_boot: int = 2000, seed: int = 0) -> Dict[str, float]:
    """Mean of a [P, K] array with a prompt-stratified bootstrap interval."""
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    rng = np.random.default_rng(seed)
    P, K = x.shape
    idx = rng.integers(0, K, size=(n_boot, P, K))
    boots = x[np.arange(P)[None, :, None], idx].mean(axis=(-1, -2))
    return {"mean": float(x.mean()), "lo": float(np.percentile(boots, 2.5)),
            "hi": float(np.percentile(boots, 97.5)), "n": int(P * K)}


def wilson_ci(k: int, n: int, z: float = 1.96) -> Dict[str, float]:
    """Wilson score interval for a binomial proportion k / n."""
    if n == 0:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return {"mean": p, "lo": max(0.0, centre - half), "hi": min(1.0, centre + half), "n": n}


def fmt(ci: Dict[str, float], digits: int = 2) -> str:
    """'0.59 [0.47, 0.71]' -- the format used throughout the reports."""
    if ci is None or not np.isfinite(ci.get("lo", float("nan"))):
        return f"{ci['mean']:.{digits}f}" if ci else "n/a"
    return f"{ci['mean']:.{digits}f} [{ci['lo']:.{digits}f}, {ci['hi']:.{digits}f}]"
