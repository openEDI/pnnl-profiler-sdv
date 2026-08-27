"""Core pipeline orchestrator for OpenDSS profile extraction, SDV synthesis, and model updating."""

import logging

from .dss_engine import OpenDSSEngine
from .evaluator import evaluate_profiles
from .extractor import ProfileExtractor
from .io import prepare_output_directory, save_summary, write_synthetic_profile_csv
from .plotting import (
    plot_distribution_comparison,
    plot_metrics_summary,
    plot_profile_comparison,
    plot_profile_side_by_side,
    plot_tsne_comparison,
)
from .schemas import (
    ComponentParameters,
    MetricResult,
    ProfilerSummary,
    SynthesizedProfileResult,
)
from .synthesizer import ProfileSynthesizer

logger = logging.getLogger(__name__)


class ModelProfiler:
    """Orchestrates OpenDSS profile extraction, SDV model training/sampling, and network model updates."""

    def __init__(self, config: ComponentParameters) -> None:
        """Initialize ModelProfiler with validated configuration.

        Args:
            config: ComponentParameters / ProfilerConfig instance.
        """
        self.config = config

    def run(self) -> ProfilerSummary:
        """Execute the profile extraction and synthetic generation pipeline.

        Returns:
            ProfilerSummary containing execution details, generated files, and metric reports.
        """
        # Step 1: Determine target directories
        if self.config.output_dir is not None:
            work_model_dir, work_profile_dir = prepare_output_directory(
                source_model_dir=self.config.model_dir,
                output_dir=self.config.output_dir,
                source_profile_dir=self.config.profile_dir,
            )
        else:
            work_model_dir = self.config.model_dir
            work_profile_dir = self.config.profile_dir or (self.config.model_dir.parent / "profiles")
            if not work_profile_dir.exists():
                work_profile_dir = work_model_dir

        master_path = work_model_dir / self.config.master_file
        logger.info("Initializing OpenDSS engine with master file: %s", master_path)

        # Step 2: Compile circuit
        engine = OpenDSSEngine(master_path)
        engine.compile()

        # Step 3: Extract profiles
        extractor = ProfileExtractor(
            engine=engine,
            filter_spec=self.config.profile_filter,
            explicit_profile_dir=work_profile_dir,
        )
        extracted_profiles = extractor.extract_all_profiles()

        if not extracted_profiles:
            logger.warning("No matching LoadShape profiles found to synthesize.")
            summary = ProfilerSummary(
                success=False,
                model_dir=str(self.config.model_dir),
                output_directory=str(work_model_dir.parent if self.config.output_dir else self.config.model_dir),
                synthesized_profiles=[],
                generated_files=[],
                metrics_summary=[],
                message="No matching LoadShape profiles found to synthesize",
            )
            return summary

        # Step 4: Prepare synthesizer
        synthesizer = ProfileSynthesizer(
            spec=self.config.synthesizer_spec,
            cache_dir=self.config.model_cache_dir,
        )

        plots_dir = (self.config.output_dir or work_model_dir) / "plots"
        if self.config.plot_results:
            plots_dir.mkdir(parents=True, exist_ok=True)

        synthesized_results: list[SynthesizedProfileResult] = []
        metrics_list: list[MetricResult] = []
        generated_files: list[str] = []

        # Step 5: Synthesize and write profiles
        for ext in extracted_profiles:
            logger.info("Synthesizing data for profile '%s'...", ext.name)
            synth_series, _ = synthesizer.fit_and_sample(
                profile_name=ext.name,
                series=ext.raw_series,
                scaling_factor=self.config.profile_filter.scaling_factor,
                clip_negative=self.config.profile_filter.clip_negative,
                target_points=len(ext.raw_series),
            )

            # Determine target CSV path
            if ext.source_file:
                target_csv_name = ext.source_file.name
                target_csv_path = work_profile_dir / target_csv_name
            else:
                target_csv_name = f"{ext.name}_synthetic.csv"
                target_csv_path = work_profile_dir / target_csv_name

            write_synthetic_profile_csv(target_csv_path, synth_series)
            generated_files.append(str(target_csv_path))

            # Evaluate metrics
            metric_res: MetricResult | None = None
            if self.config.evaluate_metrics:
                metric_res = evaluate_profiles(
                    profile_name=ext.name,
                    real_series=ext.raw_series,
                    synth_series=synth_series,
                )
                metrics_list.append(metric_res)

            # Generate individual diagnostic plots
            if self.config.plot_results:
                cmp_plot_path = plots_dir / f"compare_{ext.name}.png"
                sbs_plot_path = plots_dir / f"side_by_side_{ext.name}.png"
                dist_plot_path = plots_dir / f"dist_{ext.name}.png"
                tsne_plot_path = plots_dir / f"tsne_{ext.name}.png"

                plot_profile_comparison(
                    real_series=ext.raw_series,
                    synth_series=synth_series,
                    profile_name=ext.name,
                    output_path=cmp_plot_path,
                )
                plot_profile_side_by_side(
                    real_series=ext.raw_series,
                    synth_series=synth_series,
                    profile_name=ext.name,
                    output_path=sbs_plot_path,
                    window_size=self.config.synthesizer_spec.sequence_length,
                )
                plot_distribution_comparison(
                    real_series=ext.raw_series,
                    synth_series=synth_series,
                    profile_name=ext.name,
                    output_path=dist_plot_path,
                )
                plot_tsne_comparison(
                    real_series=ext.raw_series,
                    synth_series=synth_series,
                    profile_name=ext.name,
                    output_path=tsne_plot_path,
                    window_size=self.config.synthesizer_spec.sequence_length,
                )
                generated_files.extend(
                    [
                        str(cmp_plot_path),
                        str(sbs_plot_path),
                        str(dist_plot_path),
                        str(tsne_plot_path),
                    ]
                )

            res = SynthesizedProfileResult(
                profile_name=ext.name,
                original_file=str(ext.source_file) if ext.source_file else "OpenDSS_PMult",
                synth_file=str(target_csv_path),
                points_count=len(synth_series),
                metrics=metric_res,
            )
            synthesized_results.append(res)

        # Step 6: Generate summary plot if requested
        if self.config.plot_results and metrics_list:
            summary_plot_path = plots_dir / "metrics_summary.png"
            plot_metrics_summary(metrics_list, summary_plot_path)
            generated_files.append(str(summary_plot_path))

        # Step 7: Verify modified OpenDSS model compiles cleanly
        logger.info("Validating power flow convergence on updated model...")
        engine.compile()
        converged = engine.solve()

        summary_file = (self.config.output_dir or work_model_dir) / "profiler_summary.json"
        summary = ProfilerSummary(
            success=converged,
            model_dir=str(self.config.model_dir),
            output_directory=str(self.config.output_dir or work_model_dir),
            synthesized_profiles=synthesized_results,
            generated_files=generated_files,
            metrics_summary=metrics_list,
            message="Completed successfully" if converged else "Power flow did not converge after profile update",
        )

        save_summary(summary_file, summary)
        summary.generated_files.append(str(summary_file))
        return summary
