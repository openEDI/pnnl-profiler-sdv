"""Pydantic schemas and configuration models for OpenDSS profile extraction and SDV synthesis."""

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class SynthesizerSpec(BaseModel):
    """Specification of the SDV synthesizer model and training hyperparameters.

    Attributes:
        synthesizer_type: Model type ('PARSynthesizer', 'GaussianCopulaSynthesizer',
            'CTGANSynthesizer', 'TVAESynthesizer').
        epochs: Number of training epochs.
        sequence_length: Length of each sequence slice for sequential synthesizers.
        num_sequences: Number of sequences to sample per profile group (if None, inferred).
        enforce_min_max_values: Clip synthesized values to min/max observed during training.
        verbose: Verbose progress reporting during training.
        cuda: Whether to use CUDA/GPU if available.
    """

    synthesizer_type: Literal[
        "PARSynthesizer",
        "GaussianCopulaSynthesizer",
        "CTGANSynthesizer",
        "TVAESynthesizer",
    ] = Field(default="PARSynthesizer", description="SDV synthesizer model type")
    epochs: int = Field(default=100, gt=0, description="Number of training epochs")
    sequence_length: int = Field(default=96, gt=0, description="Sequence length for sequential models")
    num_sequences: int | None = Field(
        default=None,
        gt=0,
        description="Number of sequences to sample (inferred from data if omitted)",
    )
    enforce_min_max_values: bool = Field(
        default=True,
        description="Enforce min and max bounds from original data",
    )
    verbose: bool = Field(default=False, description="Enable verbose synthesizer progress")
    cuda: bool = Field(default=False, description="Enable CUDA acceleration for neural synthesizers")


class ProfileFilterSpec(BaseModel):
    """Specification for filtering, grouping, and slicing profiles.

    Attributes:
        selected_profiles: Optional list of specific profile names or CSV filenames to process.
        group_by: Grouping strategy ('loadshape', 'voltage_class', 'all').
        scaling_factor: Linear multiplier applied to generated profiles.
        clip_negative: Whether to clamp negative values to zero (true for load & solar).
        sample_start_idx: Starting index in profile time-series (default 0).
        sample_length: Number of time steps to extract (if None, extract entire profile).
    """

    selected_profiles: list[str] | None = Field(
        default=None,
        description="Optional list of specific profile/loadshape names to process",
    )
    group_by: Literal["loadshape", "voltage_class", "all"] = Field(
        default="loadshape",
        description="Strategy for grouping load profiles during training",
    )
    scaling_factor: float = Field(default=1.0, gt=0, description="Multiplier for synthetic profiles")
    clip_negative: bool = Field(default=True, description="Clip negative values to zero")
    sample_start_idx: int = Field(default=0, ge=0, description="Start index for profile window")
    sample_length: int | None = Field(
        default=None,
        gt=0,
        description="Length of profile slice to extract and synthesize (e.g. 96 or 35040)",
    )


class ComponentParameters(BaseModel):
    """Primary configuration model and OEDISI ComponentParameters for pnnl-profiler-sdv.

    Attributes:
        name: Optional component or scenario name.
        model_dir: Directory containing OpenDSS model files.
        master_file: Name of the master OpenDSS file.
        profile_dir: Optional explicit directory containing CSV profiles.
        output_dir: Optional destination directory for modified OpenDSS files and synthetic profiles.
        in_place: Whether to modify source files in place (mutually exclusive with output_dir).
        synthesizer_spec: SDV synthesizer hyperparameters and model selection.
        profile_filter: Profile selection and slicing configuration.
        model_cache_dir: Optional directory to store or load trained SDV model checkpoints (.pkl).
        evaluate_metrics: Whether to compute fidelity and discrepancy metrics.
        plot_results: Whether to generate visualization plots.
    """

    name: str | None = Field(default=None, description="Optional component/scenario name")
    model_dir: Path = Field(description="Path to OpenDSS model directory")
    master_file: str = Field(default="master.dss", description="Master DSS file name")
    profile_dir: Path | None = Field(default=None, description="Optional directory containing CSV profiles")
    output_dir: Path | None = Field(
        default=None,
        description="Output directory for modified OpenDSS model and synthetic profiles",
    )
    in_place: bool = Field(default=False, description="Modify OpenDSS model in place")
    synthesizer_spec: SynthesizerSpec = Field(
        default_factory=SynthesizerSpec,
        description="Synthesizer configuration",
    )
    profile_filter: ProfileFilterSpec = Field(
        default_factory=ProfileFilterSpec,
        description="Profile filtering and slicing configuration",
    )
    model_cache_dir: Path | None = Field(
        default=None,
        description="Optional directory to save and load trained SDV model checkpoints (.pkl)",
    )
    evaluate_metrics: bool = Field(default=True, description="Compute statistical and discrepancy metrics")
    plot_results: bool = Field(default=True, description="Generate diagnostic plots")

    @field_validator("model_dir", "profile_dir", "output_dir", "model_cache_dir", mode="after")
    @classmethod
    def resolve_paths(cls, v: Path | None) -> Path | None:
        """Resolve paths to absolute paths."""
        if v is not None:
            return v.expanduser().resolve()
        return None

    @model_validator(mode="after")
    def validate_io_targets(self) -> "ComponentParameters":
        """Validate input directory exists and output configuration is valid."""
        if not self.model_dir.exists():
            raise ValueError(f"model_dir does not exist: {self.model_dir}")

        master_path = self.model_dir / self.master_file
        if not master_path.exists():
            # Check case-insensitive alternative
            matches = [f for f in self.model_dir.iterdir() if f.name.lower() == self.master_file.lower()]
            if matches:
                self.master_file = matches[0].name
            else:
                raise ValueError(f"Master file '{self.master_file}' not found in '{self.model_dir}'")

        if self.in_place and self.output_dir is not None:
            raise ValueError("Cannot specify both in_place=True and output_dir simultaneously")

        return self

    @classmethod
    def generate_json_schema(cls, target_path: Path) -> Path:
        """Generate schema.json file from ComponentParameters.

        Args:
            target_path: Path to write schema.json.

        Returns:
            Resolved Path of written schema.
        """
        target_path = target_path.resolve()
        target_path.parent.mkdir(parents=True, exist_ok=True)
        schema_dict = cls.model_json_schema()
        with open(target_path, "w", encoding="utf-8") as f:
            json.dump(schema_dict, f, indent=2)
            f.write("\n")
        return target_path


# Alias for backward compatibility
ProfilerConfig = ComponentParameters


class ProfileStats(BaseModel):
    """Statistical summary of a time-series profile channel.

    Attributes:
        count: Number of points.
        mean: Arithmetic mean.
        std: Standard deviation.
        min: Minimum observed value.
        max: Maximum observed value.
        median: 50th percentile (median).
        p5: 5th percentile.
        p95: 95th percentile.
    """

    count: int
    mean: float
    std: float
    min: float
    max: float
    median: float
    p5: float
    p95: float


class MetricResult(BaseModel):
    """Comparison metric result between real and synthetic profile.

    Attributes:
        profile_name: Name of the profile or loadshape.
        real_stats: Summary statistics of historical/real data.
        synth_stats: Summary statistics of synthetic data.
        wasserstein_distance: Earth Mover's Distance between distributions.
        ks_statistic: Kolmogorov-Smirnov test statistic.
        mmd: Maximum Mean Discrepancy (if computed).
    """

    profile_name: str
    real_stats: ProfileStats
    synth_stats: ProfileStats
    wasserstein_distance: float | None = None
    ks_statistic: float | None = None
    mmd: float | None = None


class SynthesizedProfileResult(BaseModel):
    """Result summary for an individual synthesized profile.

    Attributes:
        profile_name: Name of the profile or loadshape.
        original_file: Source CSV file path.
        synth_file: Output CSV file path.
        points_count: Total time points in the generated profile.
        metrics: Comparison metric results.
    """

    profile_name: str
    original_file: str
    synth_file: str
    points_count: int
    metrics: MetricResult | None = None


class ProfilerSummary(BaseModel):
    """Summary of the full SDV profiler preprocessing run.

    Attributes:
        success: True if extraction, synthesis, and output creation succeeded.
        model_dir: Source OpenDSS model directory.
        output_directory: Output directory for modified model and profiles.
        synthesized_profiles: List of synthesized profile results.
        generated_files: List of all written DSS, CSV, and plot files.
        metrics_summary: List of comparison metrics for synthesized profiles.
        message: Optional diagnostic or status message.
    """

    success: bool
    model_dir: str
    output_directory: str | None = None
    synthesized_profiles: list[SynthesizedProfileResult] = Field(default_factory=list)
    generated_files: list[str] = Field(default_factory=list)
    metrics_summary: list[MetricResult] = Field(default_factory=list)
    message: str | None = None
