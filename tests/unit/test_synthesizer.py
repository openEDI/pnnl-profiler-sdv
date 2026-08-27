"""Unit tests for ProfileSynthesizer with sequential and tabular SDV models."""

from pathlib import Path

import pandas as pd

from pnnl_profiler_sdv.schemas import SynthesizerSpec
from pnnl_profiler_sdv.synthesizer import ProfileSynthesizer


def test_synthesizer_par_fit_and_sample(sample_profile_series: pd.Series, tmp_path: Path) -> None:
    """Test PARSynthesizer training and sampling with checkpoint caching."""
    cache_dir = tmp_path / "cache"
    spec = SynthesizerSpec(
        synthesizer_type="PARSynthesizer",
        epochs=2,
        sequence_length=48,
        verbose=False,
    )
    synthesizer = ProfileSynthesizer(spec=spec, cache_dir=cache_dir)

    synth_series, model = synthesizer.fit_and_sample(
        profile_name="test_profile",
        series=sample_profile_series,
        target_points=96,
    )

    assert len(synth_series) == 96
    assert (synth_series >= 0).all()
    assert (cache_dir / "test_profile_PARSynthesizer.pkl").exists()

    # Verify loading from cache
    synthesizer2 = ProfileSynthesizer(spec=spec, cache_dir=cache_dir)
    synth_series2, _ = synthesizer2.fit_and_sample(
        profile_name="test_profile",
        series=sample_profile_series,
        target_points=48,
    )
    assert len(synth_series2) == 48


def test_synthesizer_copula_fit_and_sample(sample_profile_series: pd.Series) -> None:
    """Test GaussianCopulaSynthesizer single-table training and sampling."""
    spec = SynthesizerSpec(
        synthesizer_type="GaussianCopulaSynthesizer",
        sequence_length=48,
    )
    synthesizer = ProfileSynthesizer(spec=spec)

    synth_series, _ = synthesizer.fit_and_sample(
        profile_name="test_copula",
        series=sample_profile_series,
        scaling_factor=1.2,
        target_points=96,
    )

    assert len(synth_series) == 96
    assert (synth_series >= 0).all()
