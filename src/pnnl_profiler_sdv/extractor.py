"""Profile extraction and dataset formatting for OpenDSS network models."""

import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .dss_engine import OpenDSSEngine
from .schemas import ProfileFilterSpec

logger = logging.getLogger(__name__)


@dataclass
class ExtractedProfile:
    """Represents an extracted profile time series and associated OpenDSS metadata.

    Attributes:
        name: Name identifier of the profile or load shape.
        raw_series: Original Pandas Series / DataFrame containing raw values.
        source_file: Path to source CSV file if discovered, otherwise None.
        interval: Time-step interval (hours, e.g. 0.25 for 15-min).
        npts: Total number of points in original series.
        loadshape_names: Associated LoadShape names in OpenDSS.
    """

    name: str
    raw_series: pd.Series
    source_file: Path | None
    interval: float
    npts: int
    loadshape_names: list[str]


class ProfileExtractor:
    """Extracts load and generation profiles from OpenDSS circuits and CSV data files."""

    def __init__(
        self,
        engine: OpenDSSEngine,
        filter_spec: ProfileFilterSpec,
        explicit_profile_dir: Path | None = None,
    ) -> None:
        """Initialize ProfileExtractor.

        Args:
            engine: OpenDSSEngine instance.
            filter_spec: ProfileFilterSpec defining filtering and slicing.
            explicit_profile_dir: Optional explicit directory where CSV profiles reside.
        """
        self.engine = engine
        self.filter_spec = filter_spec
        self.explicit_profile_dir = explicit_profile_dir

    def resolve_profile_csv_path(self, relative_or_absolute_file: str, dss_file_dir: Path) -> Path | None:
        """Resolve profile CSV path from DSS reference or search directories.

        Args:
            relative_or_absolute_file: File path string from DSS mult=(file=...).
            dss_file_dir: Parent directory of the DSS file containing the definition.

        Returns:
            Resolved Path if found, otherwise None.
        """
        clean_name = relative_or_absolute_file.strip().strip("'\"()")
        candidates: list[Path] = [
            dss_file_dir / clean_name,
            self.engine.working_dir / clean_name,
            Path(clean_name),
        ]

        if self.explicit_profile_dir:
            candidates.extend(
                [
                    self.explicit_profile_dir / clean_name,
                    self.explicit_profile_dir / Path(clean_name).name,
                ]
            )

        # Look in parent/profiles/ if in opendss/
        candidates.append(self.engine.working_dir.parent / "profiles" / Path(clean_name).name)

        for candidate in candidates:
            if candidate.exists() and candidate.is_file():
                return candidate.resolve()

        return None

    def extract_all_profiles(self) -> list[ExtractedProfile]:
        """Extract all matching LoadShape profiles from the OpenDSS model.

        Returns:
            List of ExtractedProfile objects.
        """
        parsed_files = self.engine.parse_dss_loadshape_files()
        loadshape_names = self.engine.get_loadshape_names()
        extracted: list[ExtractedProfile] = []

        logger.info("Discovering profiles for %d OpenDSS LoadShapes...", len(loadshape_names))

        for shape_name in loadshape_names:
            shape_lower = shape_name.lower()

            # Apply selected_profiles filter if specified
            if self.filter_spec.selected_profiles is not None:
                matches = [
                    p
                    for p in self.filter_spec.selected_profiles
                    if p.lower() == shape_lower or Path(p).stem.lower() == shape_lower
                ]
                if not matches:
                    logger.debug("Skipping LoadShape '%s' (not in selected_profiles)", shape_name)
                    continue

            # Check if explicit file was parsed from DSS
            file_info = parsed_files.get(shape_lower)
            csv_path: Path | None = None
            raw_series: pd.Series | None = None
            interval = 1.0

            if file_info and file_info.get("mult_file"):
                dss_dir = file_info["dss_file"].parent
                csv_path = self.resolve_profile_csv_path(file_info["mult_file"], dss_dir)
                interval = file_info.get("interval") or 1.0

            if csv_path and csv_path.exists():
                try:
                    df = pd.read_csv(csv_path, header=None)
                    # Use last column or first numerical column
                    if df.shape[1] == 1:
                        series = df.iloc[:, 0]
                    else:
                        # Try to handle indexed CSV
                        series = df.iloc[:, -1]
                    raw_series = pd.to_numeric(series, errors="coerce").dropna()
                except Exception as e:
                    logger.warning("Failed reading profile CSV %s: %s", csv_path, e)

            # Fallback to OpenDSS Direct PMult if CSV could not be read directly
            if raw_series is None or len(raw_series) == 0:
                p_mult, _, dss_interval, dss_npts = self.engine.get_loadshape_data(shape_name)
                if p_mult:
                    raw_series = pd.Series(p_mult)
                    interval = dss_interval if dss_interval > 0 else interval

            if raw_series is None or len(raw_series) == 0:
                logger.warning("Could not extract multiplier values for LoadShape '%s'", shape_name)
                continue

            # Apply window slicing
            start_idx = self.filter_spec.sample_start_idx
            if self.filter_spec.sample_length:
                end_idx = start_idx + self.filter_spec.sample_length
                sliced_series = raw_series.iloc[start_idx:end_idx].reset_index(drop=True)
            elif start_idx > 0:
                sliced_series = raw_series.iloc[start_idx:].reset_index(drop=True)
            else:
                sliced_series = raw_series.reset_index(drop=True)

            profile_obj = ExtractedProfile(
                name=shape_name,
                raw_series=sliced_series,
                source_file=csv_path,
                interval=interval,
                npts=len(sliced_series),
                loadshape_names=[shape_name],
            )
            extracted.append(profile_obj)
            logger.info(
                "Extracted profile '%s' with %d points (source=%s)",
                shape_name,
                len(sliced_series),
                csv_path.name if csv_path else "OpenDSS PMult",
            )

        return extracted
