"""Command-line interface for pnnl-profiler-sdv."""

import argparse
import json
import logging
import sys
from pathlib import Path

from .profiler import ModelProfiler
from .schemas import ComponentParameters

logger = logging.getLogger("pnnl_profiler_sdv")


def main(argv: list[str] | None = None) -> int:
    """Main CLI entrypoint for pnnl-profiler-sdv.

    Args:
        argv: Optional command-line arguments list.

    Returns:
        Exit code (0 on success, non-zero on failure).
    """
    parser = argparse.ArgumentParser(
        prog="pnnl-profiler-sdv",
        description="Preprocessing component for OpenDSS profile extraction and synthetic generation using SDV.",
    )
    parser.add_argument(
        "config_file",
        nargs="?",
        type=Path,
        help="Path to JSON scenario/configuration file matching schema.json.",
    )
    parser.add_argument(
        "-c",
        "--config",
        dest="config_opt",
        type=Path,
        help="Path to JSON configuration file (alternative to positional argument).",
    )
    parser.add_argument(
        "--generate-schema",
        type=Path,
        metavar="PATH",
        help="Export the JSON Schema definition to the specified PATH and exit.",
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Logging verbosity level (default: INFO).",
    )

    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if args.generate_schema:
        ComponentParameters.generate_json_schema(args.generate_schema)
        print(f"Generated schema.json at: {args.generate_schema.resolve()}")
        return 0

    config_path = args.config_file or args.config_opt
    if not config_path:
        parser.print_help()
        print("\nError: Please provide a configuration file path or run with --generate-schema <path>.")
        return 1

    if not config_path.exists():
        logger.error("Configuration file not found: %s", config_path)
        return 1

    try:
        with open(config_path, encoding="utf-8") as f:
            config_data = json.load(f)

        config = ComponentParameters.model_validate(config_data)
        logger.info("Loaded configuration from: %s", config_path.resolve())

        profiler = ModelProfiler(config)
        summary = profiler.run()

        print("\n==================================================")
        print("          PNNL PROFILER SDV SUMMARY               ")
        print("==================================================")
        print(f"Status:               {'SUCCESS' if summary.success else 'FAILED'}")
        print(f"Model Directory:      {summary.model_dir}")
        print(f"Output Directory:     {summary.output_directory}")
        print(f"Profiles Synthesized: {len(summary.synthesized_profiles)}")
        print("\nSynthesized Profiles:")
        for sp in summary.synthesized_profiles:
            metric_info = ""
            if sp.metrics:
                wd = f"WD: {sp.metrics.wasserstein_distance:.4f}" if sp.metrics.wasserstein_distance is not None else ""
                ks = f"KS: {sp.metrics.ks_statistic:.4f}" if sp.metrics.ks_statistic is not None else ""
                metric_info = f" ({wd}, {ks})".strip()
            print(f"  - {sp.profile_name:<30} -> {Path(sp.synth_file).name} [{sp.points_count} pts]{metric_info}")

        print("==================================================\n")

        return 0 if summary.success else 2

    except Exception as exc:
        logger.exception("Profiler execution failed with error: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
