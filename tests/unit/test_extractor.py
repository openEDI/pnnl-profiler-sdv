"""Unit tests for ProfileExtractor."""

from pathlib import Path

from pnnl_profiler_sdv.dss_engine import OpenDSSEngine
from pnnl_profiler_sdv.extractor import ProfileExtractor
from pnnl_profiler_sdv.schemas import ProfileFilterSpec


def test_extractor_extract_all_profiles(minimal_profile_circuit: Path) -> None:
    """Test extracting all profiles from OpenDSS circuit."""
    master_path = minimal_profile_circuit / "master.dss"
    engine = OpenDSSEngine(master_path)
    engine.compile()

    extractor = ProfileExtractor(
        engine=engine,
        filter_spec=ProfileFilterSpec(),
    )
    profiles = extractor.extract_all_profiles()

    assert len(profiles) == 2
    names = [p.name.lower() for p in profiles]
    assert "shape_res" in names
    assert "shape_com" in names

    p_res = next(p for p in profiles if p.name.lower() == "shape_res")
    assert len(p_res.raw_series) == 96
    assert p_res.source_file is not None
    assert p_res.source_file.name == "load1_profile.csv"


def test_extractor_filtered_profiles(minimal_profile_circuit: Path) -> None:
    """Test extracting only selected profiles."""
    master_path = minimal_profile_circuit / "master.dss"
    engine = OpenDSSEngine(master_path)
    engine.compile()

    extractor = ProfileExtractor(
        engine=engine,
        filter_spec=ProfileFilterSpec(selected_profiles=["shape_res"]),
    )
    profiles = extractor.extract_all_profiles()

    assert len(profiles) == 1
    assert profiles[0].name.lower() == "shape_res"


def test_extractor_sliced_profiles(minimal_profile_circuit: Path) -> None:
    """Test extracting sliced window from profiles."""
    master_path = minimal_profile_circuit / "master.dss"
    engine = OpenDSSEngine(master_path)
    engine.compile()

    extractor = ProfileExtractor(
        engine=engine,
        filter_spec=ProfileFilterSpec(sample_start_idx=10, sample_length=48),
    )
    profiles = extractor.extract_all_profiles()

    assert len(profiles) == 2
    assert len(profiles[0].raw_series) == 48
