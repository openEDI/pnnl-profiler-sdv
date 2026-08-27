"""Statistical fidelity and discrepancy evaluation for synthetic profiles."""

import logging

import numpy as np
import pandas as pd
from scipy import stats

from .schemas import MetricResult, ProfileStats

logger = logging.getLogger(__name__)


def compute_profile_stats(series: pd.Series) -> ProfileStats:
    """Compute summary statistics for a profile time series.

    Args:
        series: Pandas Series of profile values.

    Returns:
        ProfileStats instance.
    """
    arr = series.dropna().to_numpy(dtype=float)
    if len(arr) == 0:
        return ProfileStats(
            count=0,
            mean=0.0,
            std=0.0,
            min=0.0,
            max=0.0,
            median=0.0,
            p5=0.0,
            p95=0.0,
        )

    return ProfileStats(
        count=len(arr),
        mean=float(np.mean(arr)),
        std=float(np.std(arr)),
        min=float(np.min(arr)),
        max=float(np.max(arr)),
        median=float(np.median(arr)),
        p5=float(np.percentile(arr, 5)),
        p95=float(np.percentile(arr, 95)),
    )


def compute_mmd(x: np.ndarray, y: np.ndarray, gamma: float | None = None) -> float:
    """Compute Maximum Mean Discrepancy (MMD) with an RBF kernel between two 1D distributions.

    Args:
        x: Sample array 1.
        y: Sample array 2.
        gamma: RBF kernel bandwidth (if None, median heuristic is used).

    Returns:
        MMD float value.
    """
    x = x.reshape(-1, 1)
    y = y.reshape(-1, 1)

    # Subsample if large to keep computation fast
    max_pts = 1000
    if len(x) > max_pts:
        idx_x = np.random.choice(len(x), max_pts, replace=False)
        x = x[idx_x]
    if len(y) > max_pts:
        idx_y = np.random.choice(len(y), max_pts, replace=False)
        y = y[idx_y]

    if gamma is None:
        combined = np.vstack([x, y])
        dists = np.abs(combined - combined.T)
        median_dist = float(np.median(dists))
        gamma = 1.0 / (2.0 * (median_dist**2) + 1e-8)

    # Pairwise distances
    xx_dist = np.exp(-gamma * ((x - x.T) ** 2))
    yy_dist = np.exp(-gamma * ((y - y.T) ** 2))
    xy_dist = np.exp(-gamma * ((x - y.T) ** 2))

    mmd_val = float(np.mean(xx_dist) + np.mean(yy_dist) - 2.0 * np.mean(xy_dist))
    return max(0.0, mmd_val)


def evaluate_profiles(
    profile_name: str,
    real_series: pd.Series,
    synth_series: pd.Series,
) -> MetricResult:
    """Compute comprehensive statistical and distribution discrepancy metrics between real and synthetic profiles.

    Args:
        profile_name: Identifier name of the profile.
        real_series: Historical or reference profile series.
        synth_series: Generated synthetic profile series.

    Returns:
        MetricResult containing statistics and discrepancy values.
    """
    real_stats = compute_profile_stats(real_series)
    synth_stats = compute_profile_stats(synth_series)

    real_arr = real_series.dropna().to_numpy(dtype=float)
    synth_arr = synth_series.dropna().to_numpy(dtype=float)

    wd: float | None = None
    ks_stat: float | None = None
    mmd_val: float | None = None

    if len(real_arr) > 0 and len(synth_arr) > 0:
        try:
            wd = float(stats.wasserstein_distance(real_arr, synth_arr))
            ks_res = stats.ks_2samp(real_arr, synth_arr)
            ks_stat = float(ks_res.statistic)
            mmd_val = compute_mmd(real_arr, synth_arr)
        except Exception as e:
            logger.warning("Could not compute advanced discrepancy metrics for %s: %s", profile_name, e)

    return MetricResult(
        profile_name=profile_name,
        real_stats=real_stats,
        synth_stats=synth_stats,
        wasserstein_distance=wd,
        ks_statistic=ks_stat,
        mmd=mmd_val,
    )
