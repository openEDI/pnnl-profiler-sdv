"""Unit tests for OpenDSSEngine circuit inspection and parsing."""

from pathlib import Path

from pnnl_profiler_sdv.dss_engine import OpenDSSEngine


def test_dss_engine_compile_and_solve(minimal_profile_circuit: Path) -> None:
    """Test compiling and solving a minimal OpenDSS circuit."""
    master_path = minimal_profile_circuit / "master.dss"
    engine = OpenDSSEngine(master_path)
    engine.compile()

    converged = engine.solve()
    assert converged is True

    shapes = engine.get_loadshape_names()
    assert len(shapes) == 2
    assert "shape_res" in [s.lower() for s in shapes]
    assert "shape_com" in [s.lower() for s in shapes]


def test_dss_engine_get_loadshape_data(minimal_profile_circuit: Path) -> None:
    """Test extracting PMult and parameters for load shapes."""
    master_path = minimal_profile_circuit / "master.dss"
    engine = OpenDSSEngine(master_path)
    engine.compile()

    p_mult, _, interval, npts = engine.get_loadshape_data("shape_res")
    assert len(p_mult) == 96
    assert interval == 0.25
    assert npts == 96


def test_dss_engine_parse_dss_loadshape_files(minimal_profile_circuit: Path) -> None:
    """Test parsing .dss files for explicit CSV file references."""
    master_path = minimal_profile_circuit / "master.dss"
    engine = OpenDSSEngine(master_path)

    parsed = engine.parse_dss_loadshape_files()
    assert "shape_res" in parsed
    assert "load1_profile.csv" in parsed["shape_res"]["mult_file"]
    assert parsed["shape_res"]["npts"] == 96
    assert parsed["shape_res"]["interval"] == 0.25
