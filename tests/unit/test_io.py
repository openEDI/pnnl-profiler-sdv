"""Unit tests for I/O utilities."""

import json
from pathlib import Path

import pandas as pd

from pnnl_profiler_sdv.io import prepare_output_directory, save_summary, write_synthetic_profile_csv
from pnnl_profiler_sdv.schemas import ProfilerSummary


def test_prepare_output_directory(minimal_profile_circuit: Path, tmp_path: Path) -> None:
    """Test copying model and profile directories."""
    out_dir = tmp_path / "cloned_output"
    model_dir, prof_dir = prepare_output_directory(
        source_model_dir=minimal_profile_circuit,
        output_dir=out_dir,
    )

    assert out_dir.exists()
    assert (model_dir / "master.dss").exists()
    assert prof_dir.exists()


def test_write_synthetic_profile_csv(tmp_path: Path) -> None:
    """Test writing synthetic profile CSV."""
    csv_file = tmp_path / "synth_test.csv"
    series = pd.Series([0.1, 0.5, 0.9, 1.2])
    out = write_synthetic_profile_csv(csv_file, series)

    assert out.exists()
    lines = csv_file.read_text().strip().splitlines()
    assert len(lines) == 4
    assert float(lines[0]) == 0.1


def test_save_summary(tmp_path: Path) -> None:
    """Test saving ProfilerSummary JSON."""
    summary_file = tmp_path / "summary.json"
    summary = ProfilerSummary(
        success=True,
        model_dir="/source/path",
        output_directory="/out/path",
    )
    saved = save_summary(summary_file, summary)

    assert saved.exists()
    with open(saved, encoding="utf-8") as f:
        data = json.load(f)
    assert data["success"] is True
    assert data["model_dir"] == "/source/path"
