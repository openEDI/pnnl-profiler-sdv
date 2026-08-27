"""Diagnostic and comparative visualization utilities for synthetic profiles."""

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Non-interactive headless backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .schemas import MetricResult

logger = logging.getLogger(__name__)


def plot_profile_comparison(
    real_series: pd.Series,
    synth_series: pd.Series,
    profile_name: str,
    output_path: Path,
    max_display_points: int = 288,
) -> Path:
    """Plot time-series comparison between real and synthetic profiles.

    Args:
        real_series: Historical profile series.
        synth_series: Synthetic profile series.
        profile_name: Name of the profile.
        output_path: Destination image path.
        max_display_points: Number of points to display (e.g. 288 = 3 days at 15-min).

    Returns:
        Resolved Path to saved plot.
    """
    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    n_pts = min(len(real_series), len(synth_series), max_display_points)
    time_idx = np.arange(n_pts)
    real_sub = real_series.iloc[:n_pts].to_numpy()
    synth_sub = synth_series.iloc[:n_pts].to_numpy()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6), sharex=True, sharey=True)

    # Top: Real vs Synthetic Overlay
    ax1.plot(time_idx, real_sub, label="Real Profile", color="#2980b9", lw=1.8, alpha=0.85)
    ax1.plot(time_idx, synth_sub, label="Synthetic Profile", color="#e67e22", lw=1.8, linestyle="--", alpha=0.9)
    ax1.set_title(f"Time-Series Comparison: {profile_name} (First {n_pts} Steps)", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Multiplier (p.u.)", fontsize=10)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="upper right", framealpha=0.9)

    # Bottom: Difference / Residual
    diff = synth_sub - real_sub
    ax2.plot(time_idx, diff, label="Difference (Synth - Real)", color="#27ae60", lw=1.2)
    ax2.axhline(0, color="gray", linestyle="-", lw=0.8)
    ax2.set_xlabel("Time Step Index", fontsize=10)
    ax2.set_ylabel("Delta (p.u.)", fontsize=10)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="upper right", framealpha=0.9)

    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved profile comparison plot: %s", output_path)
    return output_path


def plot_distribution_comparison(
    real_series: pd.Series,
    synth_series: pd.Series,
    profile_name: str,
    output_path: Path,
) -> Path:
    """Plot probability density histogram and empirical CDF comparing real vs synthetic values.

    Args:
        real_series: Historical profile series.
        synth_series: Synthetic profile series.
        profile_name: Name of the profile.
        output_path: Destination image path.

    Returns:
        Resolved Path to saved plot.
    """
    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    real_vals = real_series.dropna().to_numpy()
    synth_vals = synth_series.dropna().to_numpy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    # Histogram / Density
    bins = np.linspace(
        min(real_vals.min(), synth_vals.min()),
        max(real_vals.max(), synth_vals.max()),
        40,
    )
    ax1.hist(real_vals, bins=bins, density=True, alpha=0.55, color="#2980b9", label="Real", edgecolor="black", lw=0.5)
    ax1.hist(
        synth_vals,
        bins=bins,
        density=True,
        alpha=0.55,
        color="#e67e22",
        label="Synthetic",
        edgecolor="black",
        lw=0.5,
    )
    ax1.set_title(f"Density Histogram: {profile_name}", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Multiplier (p.u.)", fontsize=10)
    ax1.set_ylabel("Probability Density", fontsize=10)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="upper right")

    # Cumulative Distribution (CDF)
    sorted_real = np.sort(real_vals)
    sorted_synth = np.sort(synth_vals)
    cdf_real = np.arange(1, len(sorted_real) + 1) / len(sorted_real)
    cdf_synth = np.arange(1, len(sorted_synth) + 1) / len(sorted_synth)

    ax2.plot(sorted_real, cdf_real, label="Real CDF", color="#2980b9", lw=2.0)
    ax2.plot(sorted_synth, cdf_synth, label="Synthetic CDF", color="#e67e22", lw=2.0, linestyle="--")
    ax2.set_title(f"Empirical CDF: {profile_name}", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Multiplier (p.u.)", fontsize=10)
    ax2.set_ylabel("Cumulative Probability", fontsize=10)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="lower right")

    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved distribution comparison plot: %s", output_path)
    return output_path


def plot_metrics_summary(
    metrics_list: list[MetricResult],
    output_path: Path,
) -> Path:
    """Plot bar chart summarizing discrepancy metrics (Wasserstein distance, KS-stat) across profiles.

    Args:
        metrics_list: List of MetricResult objects.
        output_path: Destination image path.

    Returns:
        Resolved Path to saved plot.
    """
    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not metrics_list:
        return output_path

    names = [m.profile_name for m in metrics_list]
    wd_vals = [m.wasserstein_distance if m.wasserstein_distance is not None else 0.0 for m in metrics_list]
    ks_vals = [m.ks_statistic if m.ks_statistic is not None else 0.0 for m in metrics_list]

    x = np.arange(len(names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(max(8, len(names) * 0.8), 5))
    ax.bar(x - width / 2, wd_vals, width, label="Wasserstein Distance", color="#3498db", edgecolor="black", lw=0.5)
    ax.bar(x + width / 2, ks_vals, width, label="KS Statistic", color="#e74c3c", edgecolor="black", lw=0.5)

    ax.set_title("Synthetic Profile Discrepancy Metrics Summary", fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("Metric Value (lower is closer)", fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.6, axis="y")
    ax.legend(loc="upper right")

    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved metrics summary plot: %s", output_path)
    return output_path
