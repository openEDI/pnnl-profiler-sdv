"""File system operations, model directory management, and summary serialization."""

import json
import logging
import re
import shutil
from pathlib import Path

import pandas as pd

from .schemas import ProfilerSummary

logger = logging.getLogger(__name__)


def prepare_output_directory(
    source_model_dir: Path,
    output_dir: Path,
    source_profile_dir: Path | None = None,
) -> tuple[Path, Path]:
    """Copy source OpenDSS model and profile files into target output directory.

    Args:
        source_model_dir: Path to original model directory.
        output_dir: Destination path for output model.
        source_profile_dir: Optional path to external profile directory.

    Returns:
        Tuple of (target_model_dir, target_profile_dir).
    """
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    # Determine if model files should go into a subfolder or root of output_dir
    has_external_profiles = (output_dir / "profiles").exists() or source_profile_dir is not None
    target_model_dir = output_dir / "opendss" if has_external_profiles else output_dir
    target_model_dir.mkdir(parents=True, exist_ok=True)

    # Copy model files
    for item in source_model_dir.iterdir():
        if item.name.startswith(".") or item.name == "__pycache__":
            continue
        dest_item = target_model_dir / item.name
        if item.is_dir():
            if dest_item.exists():
                shutil.rmtree(dest_item)
            shutil.copytree(item, dest_item)
        elif item.is_file():
            if item.suffix.lower() == ".dss":
                content = item.read_text(encoding="utf-8", errors="ignore")
                # Normalize legacy parameter aliases and deprecated syntax
                content_fixed = re.sub(r"\bkvarlimit\s*=", "kvarMax=", content, flags=re.IGNORECASE)
                content_fixed = re.sub(
                    r"\bVV_RefReactivePower\s*=", "RefReactivePower=", content_fixed, flags=re.IGNORECASE
                )
                dest_item.write_text(content_fixed, encoding="utf-8")
            else:
                shutil.copy2(item, dest_item)

    # Prepare target profile directory
    target_profile_dir: Path
    if source_profile_dir and source_profile_dir.exists():
        target_profile_dir = output_dir / "profiles"
        target_profile_dir.mkdir(parents=True, exist_ok=True)
        for pfile in source_profile_dir.glob("*.csv"):
            shutil.copy2(pfile, target_profile_dir / pfile.name)
    elif (source_model_dir.parent / "profiles").exists():
        # SMART-DS structure where opendss/ and profiles/ are siblings
        target_profile_dir = target_model_dir.parent / "profiles"
        target_profile_dir.mkdir(parents=True, exist_ok=True)
        for pfile in (source_model_dir.parent / "profiles").glob("*.csv"):
            shutil.copy2(pfile, target_profile_dir / pfile.name)
    else:
        target_profile_dir = target_model_dir

    logger.info("Prepared output directories at model='%s', profiles='%s'", target_model_dir, target_profile_dir)
    return target_model_dir, target_profile_dir


def write_synthetic_profile_csv(
    csv_path: Path,
    series: pd.Series,
) -> Path:
    """Write generated synthetic profile series to CSV format suitable for OpenDSS LoadShape mult.

    Args:
        csv_path: Destination path for the CSV file.
        series: Profile multiplier values.

    Returns:
        Resolved Path to written file.
    """
    csv_path = csv_path.resolve()
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    # Write as single-column float values without index or header
    series.to_csv(csv_path, index=False, header=False, float_format="%.6f")
    logger.debug("Wrote synthetic profile CSV to %s", csv_path)
    return csv_path


def save_summary(output_path: Path, summary: ProfilerSummary) -> Path:
    """Serialize ProfilerSummary to a JSON file.

    Args:
        output_path: Destination JSON file path.
        summary: ProfilerSummary instance.

    Returns:
        Path to saved JSON file.
    """
    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    json_data = json.loads(summary.model_dump_json())

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(json_data, f, indent=2)

    logger.info("Saved profiler execution summary: %s", output_path)
    return output_path
