"""Unit tests for evaluator module."""

import numpy as np
import pandas as pd
import pytest

from pnnl_profiler_sdv.evaluator import compute_mmd, compute_profile_stats, evaluate_profiles


def test_compute_profile_stats(sample_profile_series: pd.Series) -> None:
    """Test statistical summary calculation."""
    stats = compute_profile_stats(sample_profile_series)
    assert stats.count == len(sample_profile_series)
    assert stats.mean > 0
    assert stats.min <= stats.median <= stats.max
    assert stats.p5 <= stats.p95


def test_evaluate_profiles(sample_profile_series: pd.Series) -> None:
    """Test full profile evaluation with discrepancy metrics."""
    synth_series = sample_profile_series + 0.05 * np.random.randn(len(sample_profile_series))
    res = evaluate_profiles("test_prof", sample_profile_series, pd.Series(synth_series))

    assert res.profile_name == "test_prof"
    assert res.real_stats.count == len(sample_profile_series)
    assert res.synth_stats.count == len(synth_series)
    assert res.wasserstein_distance is not None
    assert res.wasserstein_distance >= 0.0
    assert res.ks_statistic is not None
    assert 0.0 <= res.ks_statistic <= 1.0
    assert res.mmd is not None
    assert res.mmd >= 0.0


def test_compute_mmd_identical() -> None:
    """Test MMD computation on identical distributions."""
    x = np.random.randn(100)
    mmd_val = compute_mmd(x, x)
    assert mmd_val == pytest.approx(0.0, abs=1e-5)
