"""Diagnostic and comparative visualization utilities for synthetic profiles."""

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Non-interactive headless backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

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


def plot_profile_side_by_side(
    real_series: pd.Series,
    synth_series: pd.Series,
    profile_name: str,
    output_path: Path,
    window_size: int = 96,
    max_windows: int = 7,
) -> Path:
    """Plot multi-curve daily profile comparison side-by-side with shared Y-axis.

    Args:
        real_series: Historical profile series.
        synth_series: Synthetic profile series.
        profile_name: Name of the profile.
        output_path: Destination image path.
        window_size: Daily window size in points (e.g. 96 for 15-min intervals).
        max_windows: Maximum number of daily curves to overlay.

    Returns:
        Resolved Path to saved plot.
    """
    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    r_vals = real_series.to_numpy()
    s_vals = synth_series.to_numpy()

    n_r_win = min(max_windows, len(r_vals) // window_size)
    n_s_win = min(max_windows, len(s_vals) // window_size)
    n_win = max(1, min(n_r_win, n_s_win))

    time_idx = np.arange(window_size)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)

    # Real Subplot
    for i in range(n_win):
        w_start = i * window_size
        w_end = w_start + window_size
        ax1.plot(time_idx, r_vals[w_start:w_end], label=f"Day {i + 1}", alpha=0.7, lw=1.5)
    ax1.set_title(f"Real Profiles ({n_win} Days)", fontsize=11, fontweight="bold")
    ax1.set_xlabel(f"Time Step (0-{window_size - 1})", fontsize=10)
    ax1.set_ylabel("Multiplier (p.u.)", fontsize=10)
    ax1.grid(True, linestyle=":", alpha=0.6)
    if n_win <= 7:
        ax1.legend(loc="upper right", fontsize=8)

    # Synthetic Subplot
    for i in range(n_win):
        w_start = i * window_size
        w_end = w_start + window_size
        ax2.plot(time_idx, s_vals[w_start:w_end], label=f"Synth Day {i + 1}", alpha=0.7, lw=1.5)
    ax2.set_title(f"Synthetic Profiles ({n_win} Days)", fontsize=11, fontweight="bold")
    ax2.set_xlabel(f"Time Step (0-{window_size - 1})", fontsize=10)
    ax2.grid(True, linestyle=":", alpha=0.6)
    if n_win <= 7:
        ax2.legend(loc="upper right", fontsize=8)

    fig.suptitle(f"Side-by-Side Daily Profile Comparison: {profile_name}", fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved side-by-side profile plot: %s", output_path)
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


def plot_tsne_comparison(
    real_series: pd.Series,
    synth_series: pd.Series,
    profile_name: str,
    output_path: Path,
    window_size: int = 96,
    perplexity: float = 10.0,
) -> Path:
    """Plot 2D t-SNE manifold embedding comparing real vs synthetic sequence trajectory clusters.

    Args:
        real_series: Historical profile series.
        synth_series: Synthetic profile series.
        profile_name: Name of the profile.
        output_path: Destination image path.
        window_size: Length of each sequence slice (features).
        perplexity: t-SNE perplexity parameter.

    Returns:
        Resolved Path to saved plot.
    """
    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    r_vals = real_series.to_numpy()
    s_vals = synth_series.to_numpy()

    n_r = len(r_vals) // window_size
    n_s = len(s_vals) // window_size

    if n_r < 2 or n_s < 2:
        logger.debug("Not enough sequence windows for t-SNE (n_r=%d, n_s=%d)", n_r, n_s)
        return output_path

    r_mat = r_vals[: n_r * window_size].reshape((n_r, window_size))
    s_mat = s_vals[: n_s * window_size].reshape((n_s, window_size))

    combined = np.vstack([r_mat, s_mat])
    actual_perp = min(perplexity, max(1.0, float((len(combined) - 1) / 3)))

    tsne = TSNE(n_components=2, perplexity=actual_perp, random_state=42)
    embedded = tsne.fit_transform(combined)

    r_emb = embedded[:n_r]
    s_emb = embedded[n_r:]

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(
        r_emb[:, 0],
        r_emb[:, 1],
        c="#2980b9",
        label=f"Real ({n_r} windows)",
        s=45,
        alpha=0.75,
        edgecolors="none",
    )
    ax.scatter(
        s_emb[:, 0],
        s_emb[:, 1],
        c="#e67e22",
        label=f"Synthetic ({n_s} windows)",
        s=45,
        alpha=0.75,
        marker="^",
        edgecolors="none",
    )

    ax.set_title(f"t-SNE Trajectory Embedding: {profile_name} (Window = {window_size})", fontsize=12, fontweight="bold")
    ax.set_xlabel("t-SNE Dimension 1", fontsize=10)
    ax.set_ylabel("t-SNE Dimension 2", fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", framealpha=0.9)

    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved t-SNE comparison plot: %s", output_path)
    return output_path


def plot_pca_comparison(
    real_series: pd.Series,
    synth_series: pd.Series,
    profile_name: str,
    output_path: Path,
    window_size: int = 96,
) -> Path:
    """Plot 2D PCA principal component embedding comparing real vs synthetic trajectory clusters.

    Args:
        real_series: Historical profile series.
        synth_series: Synthetic profile series.
        profile_name: Name of the profile.
        output_path: Destination image path.
        window_size: Length of each sequence slice (features).

    Returns:
        Resolved Path to saved plot.
    """
    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    r_vals = real_series.to_numpy()
    s_vals = synth_series.to_numpy()

    n_r = len(r_vals) // window_size
    n_s = len(s_vals) // window_size

    if n_r < 2 or n_s < 2:
        return output_path

    r_mat = r_vals[: n_r * window_size].reshape((n_r, window_size))
    s_mat = s_vals[: n_s * window_size].reshape((n_s, window_size))

    combined = np.vstack([r_mat, s_mat])
    pca = PCA(n_components=2)
    embedded = pca.fit_transform(combined)

    r_emb = embedded[:n_r]
    s_emb = embedded[n_r:]
    var_exp = pca.explained_variance_ratio_ * 100

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(r_emb[:, 0], r_emb[:, 1], c="#2980b9", label=f"Real ({n_r} windows)", s=45, alpha=0.75)
    ax.scatter(s_emb[:, 0], s_emb[:, 1], c="#e67e22", label=f"Synthetic ({n_s} windows)", s=45, alpha=0.75, marker="^")

    ax.set_title(
        f"PCA Trajectory Projection: {profile_name} (PC1: {var_exp[0]:.1f}%, PC2: {var_exp[1]:.1f}%)",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel(f"Principal Component 1 ({var_exp[0]:.1f}%)", fontsize=10)
    ax.set_ylabel(f"Principal Component 2 ({var_exp[1]:.1f}%)", fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", framealpha=0.9)

    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved PCA comparison plot: %s", output_path)
    return output_path


def plot_loss_curve(
    loss_df: pd.DataFrame,
    profile_name: str,
    output_path: Path,
) -> Path:
    """Plot synthesizer model training loss over epochs.

    Args:
        loss_df: DataFrame containing loss values over iterations or epochs.
        profile_name: Name of the profile.
        output_path: Destination image path.

    Returns:
        Resolved Path to saved plot.
    """
    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if loss_df.empty:
        return output_path

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for col in loss_df.columns:
        ax.plot(loss_df.index, loss_df[col], label=str(col), lw=1.8)

    ax.set_title(f"Synthesizer Training Loss: {profile_name}", fontsize=12, fontweight="bold")
    ax.set_xlabel("Epoch / Iteration", fontsize=10)
    ax.set_ylabel("Loss Value", fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right")

    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved loss curve plot: %s", output_path)
    return output_path


def plot_correlation_comparison(
    real_df: pd.DataFrame,
    synth_df: pd.DataFrame,
    profile_name: str,
    output_path: Path,
) -> Path:
    """Plot heatmaps comparing feature cross-correlation matrix between real and synthetic data.

    Args:
        real_df: Multi-column DataFrame of real profiles or time-steps.
        synth_df: Multi-column DataFrame of synthetic profiles or time-steps.
        profile_name: Name of the profile group.
        output_path: Destination image path.

    Returns:
        Resolved Path to saved plot.
    """
    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    r_corr = real_df.corr().to_numpy()
    s_corr = synth_df.corr().to_numpy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    im1 = ax1.imshow(r_corr, vmin=-1, vmax=1, cmap="coolwarm")
    ax1.set_title(f"Real Correlation: {profile_name}", fontsize=11, fontweight="bold")
    fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)

    im2 = ax2.imshow(s_corr, vmin=-1, vmax=1, cmap="coolwarm")
    ax2.set_title(f"Synthetic Correlation: {profile_name}", fontsize=11, fontweight="bold")
    fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)

    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved correlation comparison plot: %s", output_path)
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
