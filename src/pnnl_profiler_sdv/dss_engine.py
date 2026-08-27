"""OpenDSS engine interface and circuit inspection utilities."""

import logging
import os
import re
from pathlib import Path
from typing import Any

import opendssdirect as dss

logger = logging.getLogger(__name__)


class OpenDSSEngine:
    """Encapsulates interaction with OpenDSSDirect for model compilation and profile inspection."""

    def __init__(self, master_path: Path) -> None:
        """Initialize the OpenDSS engine.

        Args:
            master_path: Absolute path to the master DSS file.
        """
        self.master_path = master_path.resolve()
        self.working_dir = self.master_path.parent

    def compile(self) -> None:
        """Compile the master OpenDSS circuit and solve initial power flow."""
        original_cwd = os.getcwd()
        try:
            os.chdir(self.working_dir)
            logger.info("Compiling OpenDSS model: %s", self.master_path)
            dss.Text.Command("Clear")
            compile_cmd = f"Compile ({self.master_path.name})"
            dss.Text.Command(compile_cmd)
            dss.Solution.Solve()
            if not dss.Solution.Converged():
                logger.warning("Base circuit power flow did not converge on initial solve.")
            else:
                logger.info("Circuit power flow converged successfully.")
        finally:
            os.chdir(original_cwd)

    def solve(self) -> bool:
        """Solve power flow.

        Returns:
            True if solution converged, False otherwise.
        """
        original_cwd = os.getcwd()
        try:
            os.chdir(self.working_dir)
            dss.Solution.Solve()
            converged = bool(dss.Solution.Converged())
            if not converged:
                logger.warning("Power flow solution did not converge.")
            return converged
        finally:
            os.chdir(original_cwd)

    def get_loadshape_names(self) -> list[str]:
        """Retrieve list of all defined LoadShape names in the circuit (excluding default).

        Returns:
            List of LoadShape name strings.
        """
        original_cwd = os.getcwd()
        try:
            os.chdir(self.working_dir)
            return [s for s in dss.LoadShape.AllNames() if s.lower() != "default"]
        finally:
            os.chdir(original_cwd)

    def get_loadshape_data(self, shape_name: str) -> tuple[list[float], list[float], float, int]:
        """Extract multiplier arrays and parameters for a specific LoadShape.

        Args:
            shape_name: Name of the load shape.

        Returns:
            Tuple of (p_mult_list, q_mult_list, interval, npts).
        """
        original_cwd = os.getcwd()
        try:
            os.chdir(self.working_dir)
            dss.LoadShape.Name(shape_name)
            p_mult = list(dss.LoadShape.PMult())
            q_mult = list(dss.LoadShape.QMult())
            interval = float(dss.LoadShape.HrInterval()) if hasattr(dss.LoadShape, "HrInterval") else 1.0
            npts = int(dss.LoadShape.Npts())
            return p_mult, q_mult, interval, npts
        finally:
            os.chdir(original_cwd)

    def get_loads_dataframe_info(self) -> list[dict[str, Any]]:
        """Extract metadata for all loads defined in the circuit.

        Returns:
            List of dictionaries containing load attributes.
        """
        original_cwd = os.getcwd()
        try:
            os.chdir(self.working_dir)
            loads_data: list[dict[str, Any]] = []
            for load_name in dss.Loads.AllNames():
                dss.Loads.Name(load_name)
                loads_data.append(
                    {
                        "Name": load_name,
                        "Bus1": dss.Loads.Bus1(),
                        "kV": float(dss.Loads.kV()),
                        "kW": float(dss.Loads.kW()),
                        "kvar": float(dss.Loads.kvar()),
                        "Phases": int(dss.Loads.Phases()),
                        "Yearly": dss.Loads.Yearly(),
                        "Daily": dss.Loads.Daily(),
                        "Duty": dss.Loads.Duty(),
                        "Model": int(dss.Loads.Model()),
                    }
                )
            return loads_data
        finally:
            os.chdir(original_cwd)

    def get_pvsystems_info(self) -> list[dict[str, Any]]:
        """Extract metadata for all PV systems defined in the circuit.

        Returns:
            List of dictionaries containing PV system attributes.
        """
        original_cwd = os.getcwd()
        try:
            os.chdir(self.working_dir)
            pv_data: list[dict[str, Any]] = []
            for pv_name in dss.PVSystems.AllNames():
                dss.PVSystems.Name(pv_name)
                pv_data.append(
                    {
                        "Name": pv_name,
                        "Bus1": dss.PVSystems.Bus1(),
                        "kV": float(dss.PVSystems.kV()),
                        "kvar": float(dss.PVSystems.kvar()),
                        "Pmpp": float(dss.PVSystems.Pmpp()),
                        "Yearly": dss.PVSystems.Yearly(),
                        "Daily": dss.PVSystems.Daily(),
                        "Duty": dss.PVSystems.Duty(),
                    }
                )
            return pv_data
        finally:
            os.chdir(original_cwd)

    def parse_dss_loadshape_files(self) -> dict[str, dict[str, Any]]:
        """Parse all .dss files in model directory to find explicit CSV file references for LoadShapes.

        Returns:
            Dictionary mapping loadshape_name (lowercase) to info dict:
            {'mult_file': str, 'qmult_file': str, 'interval': float, 'npts': int, 'dss_file': Path}
        """
        shape_files: dict[str, dict[str, Any]] = {}
        file_pattern = re.compile(
            r"new\s+loadshape\.([\w\-.]+).*?(?:mult\s*=\s*\(file=([^\)]+)\)|mult=([^\s]+))",
            re.IGNORECASE,
        )
        qmult_pattern = re.compile(
            r"(?:qmult\s*=\s*\(file=([^\)]+)\)|qmult=([^\s]+))",
            re.IGNORECASE,
        )
        npts_pattern = re.compile(r"npts\s*=\s*(\d+)", re.IGNORECASE)
        interval_pattern = re.compile(r"interval\s*=\s*([\d.]+)", re.IGNORECASE)

        for dss_path in self.working_dir.glob("**/*.dss"):
            try:
                content = dss_path.read_text(encoding="utf-8", errors="ignore")
                for line in content.splitlines():
                    line_clean = line.strip()
                    if not line_clean or line_clean.startswith("!") or line_clean.startswith("//"):
                        continue
                    m = file_pattern.search(line_clean)
                    if m:
                        shape_name = m.group(1).lower()
                        mult_file = m.group(2) or m.group(3)
                        qm = qmult_pattern.search(line_clean)
                        qmult_file = (qm.group(1) or qm.group(2)) if qm else None

                        nm = npts_pattern.search(line_clean)
                        npts = int(nm.group(1)) if nm else None

                        im = interval_pattern.search(line_clean)
                        interval = float(im.group(1)) if im else 1.0

                        shape_files[shape_name] = {
                            "mult_file": mult_file,
                            "qmult_file": qmult_file,
                            "npts": npts,
                            "interval": interval,
                            "dss_file": dss_path,
                        }
            except Exception as exc:
                logger.debug("Could not parse file %s: %s", dss_path, exc)

        return shape_files
