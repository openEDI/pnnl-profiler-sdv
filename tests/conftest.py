"""Pytest fixtures for pnnl-profiler-sdv tests."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

CONTROL_FEEDER_DIR = Path("/home/tslay/dev/oedisi-components/build/control_feeder")


@pytest.fixture
def control_feeder_model_dir() -> Path:
    """Fixture providing path to control_feeder OpenDSS model directory."""
    dss_dir = CONTROL_FEEDER_DIR / "opendss"
    if not dss_dir.exists():
        pytest.skip(f"control_feeder OpenDSS directory not found at {dss_dir}")
    return dss_dir


@pytest.fixture
def control_feeder_profiles_dir() -> Path:
    """Fixture providing path to control_feeder profiles directory."""
    prof_dir = CONTROL_FEEDER_DIR / "profiles"
    if not prof_dir.exists():
        pytest.skip(f"control_feeder profiles directory not found at {prof_dir}")
    return prof_dir


@pytest.fixture
def sample_profile_series() -> pd.Series:
    """Fixture providing a synthetic 192-point (2-day, 15-min) periodic profile."""
    t = np.linspace(0, 4 * np.pi, 192)
    # Daily diurnal curve with base load and daytime solar/consumption peak
    vals = 0.5 + 0.4 * np.sin(t - np.pi / 2) + 0.05 * np.random.RandomState(42).randn(192)
    vals = np.clip(vals, 0.05, 1.2)
    return pd.Series(vals, name="mult")


@pytest.fixture
def minimal_profile_circuit(tmp_path: Path) -> Path:
    """Fixture creating a self-contained OpenDSS test feeder with CSV loadshapes."""
    model_dir = tmp_path / "minimal_feeder" / "opendss"
    profiles_dir = tmp_path / "minimal_feeder" / "profiles"
    model_dir.mkdir(parents=True)
    profiles_dir.mkdir(parents=True)

    # Write sample CSV profiles
    t = np.linspace(0, 2 * np.pi, 96)
    p1 = 0.6 + 0.3 * np.sin(t)
    p2 = 0.4 + 0.4 * np.sin(t - np.pi / 4)

    csv1 = profiles_dir / "load1_profile.csv"
    csv2 = profiles_dir / "load2_profile.csv"
    pd.Series(p1).to_csv(csv1, index=False, header=False)
    pd.Series(p2).to_csv(csv2, index=False, header=False)

    master_file = model_dir / "master.dss"
    dss_content = f"""Clear
New Circuit.TestCircuit basekv=4.16 Bus1=source pu=1.00 R1=0 X1=0.0001 R0=0 X0=0.0001

New Loadshape.shape_res npts=96 interval=0.25 mult=(file=../profiles/{csv1.name})
New Loadshape.shape_com npts=96 interval=0.25 mult=(file=../profiles/{csv2.name})

New Line.L1 Phases=3 Bus1=source.1.2.3 Bus2=bus1.1.2.3 R1=0.01 X1=0.02 Length=1.0 units=kft
New Line.L2 Phases=3 Bus1=bus1.1.2.3 Bus2=bus2.1.2.3 R1=0.05 X1=0.10 Length=1.0 units=kft

New Load.Load1 Bus1=bus1.1.2.3 Phases=3 kV=4.16 kW=50 kvar=10 Model=1 Conn=Wye yearly=shape_res
New Load.Load2 Bus1=bus2.1.2.3 Phases=3 kV=4.16 kW=75 kvar=15 Model=1 Conn=Wye yearly=shape_com

Set VoltageBases = [4.16]
CalcVoltageBases
Solve
"""
    master_file.write_text(dss_content, encoding="utf-8")
    return model_dir
