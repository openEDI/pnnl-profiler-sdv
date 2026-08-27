"""Unit tests for Pydantic schemas and configuration models."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from pnnl_profiler_sdv.schemas import (
    ComponentParameters,
    MetricResult,
    ProfileFilterSpec,
    ProfilerSummary,
    ProfileStats,
    SynthesizedProfileResult,
    SynthesizerSpec,
)


def test_synthesizer_spec_defaults() -> None:
    """Test default values for SynthesizerSpec."""
    spec = SynthesizerSpec()
    assert spec.synthesizer_type == "PARSynthesizer"
    assert spec.epochs == 100
    assert spec.sequence_length == 96
    assert spec.enforce_min_max_values is True
    assert spec.verbose is False


def test_synthesizer_spec_invalid_epochs() -> None:
    """Test validation error on non-positive epochs."""
    with pytest.raises(ValidationError):
        SynthesizerSpec(epochs=0)


def test_profile_filter_spec_defaults() -> None:
    """Test default values for ProfileFilterSpec."""
    spec = ProfileFilterSpec()
    assert spec.selected_profiles is None
    assert spec.group_by == "loadshape"
    assert spec.scaling_factor == 1.0
    assert spec.clip_negative is True
    assert spec.sample_start_idx == 0
    assert spec.sample_length is None


def test_component_parameters_valid(minimal_profile_circuit: Path, tmp_path: Path) -> None:
    """Test valid ComponentParameters instantiation."""
    config = ComponentParameters(
        model_dir=minimal_profile_circuit,
        master_file="master.dss",
        output_dir=tmp_path / "output_test",
        synthesizer_spec=SynthesizerSpec(epochs=10),
    )
    assert config.model_dir == minimal_profile_circuit
    assert config.master_file == "master.dss"
    assert config.output_dir == (tmp_path / "output_test").resolve()


def test_component_parameters_missing_model_dir(tmp_path: Path) -> None:
    """Test error when model_dir does not exist."""
    with pytest.raises(ValidationError, match="model_dir does not exist"):
        ComponentParameters(
            model_dir=tmp_path / "non_existent_folder",
            master_file="master.dss",
        )


def test_component_parameters_in_place_output_dir_conflict(
    minimal_profile_circuit: Path,
    tmp_path: Path,
) -> None:
    """Test mutual exclusivity of in_place and output_dir."""
    with pytest.raises(ValidationError, match="Cannot specify both in_place=True and output_dir"):
        ComponentParameters(
            model_dir=minimal_profile_circuit,
            in_place=True,
            output_dir=tmp_path / "out",
        )


def test_profiler_summary_serialization() -> None:
    """Test serialization of ProfilerSummary model."""
    summary = ProfilerSummary(
        success=True,
        model_dir="/path/to/model",
        output_directory="/path/to/output",
        synthesized_profiles=[
            SynthesizedProfileResult(
                profile_name="res_load",
                original_file="res.csv",
                synth_file="synth_res.csv",
                points_count=96,
                metrics=MetricResult(
                    profile_name="res_load",
                    real_stats=ProfileStats(
                        count=96, mean=0.5, std=0.1, min=0.2, max=0.8, median=0.5, p5=0.25, p95=0.75
                    ),
                    synth_stats=ProfileStats(
                        count=96, mean=0.51, std=0.09, min=0.21, max=0.79, median=0.51, p5=0.26, p95=0.74
                    ),
                    wasserstein_distance=0.02,
                    ks_statistic=0.05,
                ),
            )
        ],
        generated_files=["synth_res.csv", "profiler_summary.json"],
    )
    json_str = summary.model_dump_json()
    assert "res_load" in json_str
    assert "synth_res.csv" in json_str
