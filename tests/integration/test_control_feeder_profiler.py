"""Integration tests executing profile extraction and SDV synthesis on control_feeder."""

from pathlib import Path

import opendssdirect as dss
import pytest

from pnnl_profiler_sdv.profiler import ModelProfiler
from pnnl_profiler_sdv.schemas import (
    ComponentParameters,
    ProfileFilterSpec,
    SynthesizerSpec,
)


@pytest.mark.integration
def test_control_feeder_profiler_integration(
    control_feeder_model_dir: Path,
    control_feeder_profiles_dir: Path,
    tmp_path: Path,
) -> None:
    """Test end-to-end extraction, synthesis, and model update on SMART-DS control_feeder."""
    output_dir = tmp_path / "control_feeder_synthetic"

    config = ComponentParameters(
        model_dir=control_feeder_model_dir,
        master_file="Master.dss",
        profile_dir=control_feeder_profiles_dir,
        output_dir=output_dir,
        in_place=False,
        synthesizer_spec=SynthesizerSpec(
            synthesizer_type="PARSynthesizer",
            epochs=2,
            sequence_length=96,
            enforce_min_max_values=True,
            verbose=False,
        ),
        profile_filter=ProfileFilterSpec(
            selected_profiles=["res_kw_5356_pu", "com_kw_19494_pu"],
            sample_start_idx=0,
            sample_length=192,
            scaling_factor=1.0,
            clip_negative=True,
        ),
        evaluate_metrics=True,
        plot_results=True,
    )

    profiler = ModelProfiler(config)
    summary = profiler.run()

    # 1. Verify execution summary
    assert summary.success is True
    assert len(summary.synthesized_profiles) == 2
    assert len(summary.metrics_summary) == 2

    # 2. Verify generated files exist
    assert output_dir.exists()
    assert (output_dir / "profiler_summary.json").exists()
    assert (output_dir / "plots" / "compare_res_kw_5356_pu.png").exists()
    assert (output_dir / "plots" / "metrics_summary.png").exists()

    # 3. Verify that the generated output model compiles and converges cleanly in OpenDSS
    target_master = output_dir / "opendss" / "Master.dss"
    if not target_master.exists():
        target_master = output_dir / "Master.dss"

    assert target_master.exists()

    dss.Text.Command("Clear")
    dss.Text.Command(f"Compile ({target_master})")
    dss.Solution.Solve()
    assert bool(dss.Solution.Converged()) is True
