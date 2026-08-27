"""SDV sequential and tabular synthesizer engine for power profile generation."""

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sdv.metadata import Metadata
from sdv.sequential import PARSynthesizer
from sdv.single_table import CTGANSynthesizer, GaussianCopulaSynthesizer, TVAESynthesizer

from .schemas import SynthesizerSpec

logger = logging.getLogger(__name__)


class ProfileSynthesizer:
    """Manages SDV dataset preparation, model training, checkpoint caching, and synthetic profile sampling."""

    def __init__(
        self,
        spec: SynthesizerSpec,
        cache_dir: Path | None = None,
    ) -> None:
        """Initialize ProfileSynthesizer with hyperparameters and cache location.

        Args:
            spec: SynthesizerSpec instance.
            cache_dir: Optional directory to store or load trained model checkpoints.
        """
        self.spec = spec
        self.cache_dir = cache_dir.resolve() if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def prepare_sequential_dataset(
        self,
        series: pd.Series,
        seq_len: int,
    ) -> tuple[pd.DataFrame, int, Metadata]:
        """Convert a 1D time series into multi-sequence DataFrame for PARSynthesizer.

        Args:
            series: Input profile Series.
            seq_len: Window length for each sequence (e.g. 96 for 15-min daily).

        Returns:
            Tuple of (formatted_dataframe, num_sequences, sdv_metadata).
        """
        vals = series.to_numpy(dtype=float)
        total_len = len(vals)

        # Pad with last value if shorter than seq_len
        if total_len < seq_len:
            pad_len = seq_len - total_len
            vals = np.pad(vals, (0, pad_len), mode="edge")
            total_len = len(vals)

        num_seq = max(1, total_len // seq_len)
        usable_len = num_seq * seq_len
        truncated_vals = vals[:usable_len]

        seq_ids: list[int] = []
        steps: list[int] = []
        values: list[float] = []

        for seq_i in range(num_seq):
            start = seq_i * seq_len
            end = start + seq_len
            slice_vals = truncated_vals[start:end]
            for step_i, val in enumerate(slice_vals):
                seq_ids.append(seq_i)
                steps.append(step_i)
                values.append(float(val))

        df = pd.DataFrame({"seq_id": seq_ids, "step": steps, "value": values})

        # Define SDV Metadata
        meta = Metadata.detect_from_dataframe(data=df, table_name="timeseries")
        meta.update_column("seq_id", sdtype="id")
        meta.set_sequence_key(table_name="timeseries", column_name="seq_id")
        meta.set_sequence_index(table_name="timeseries", column_name="step")

        return df, num_seq, meta

    def prepare_tabular_dataset(
        self,
        series: pd.Series,
        seq_len: int,
    ) -> tuple[pd.DataFrame, int, Metadata]:
        """Convert a 1D time series into wide tabular DataFrame for single-table synthesizers.

        Args:
            series: Input profile Series.
            seq_len: Number of columns per row.

        Returns:
            Tuple of (wide_dataframe, num_rows, sdv_metadata).
        """
        vals = series.to_numpy(dtype=float)
        total_len = len(vals)

        if total_len < seq_len:
            pad_len = seq_len - total_len
            vals = np.pad(vals, (0, pad_len), mode="edge")
            total_len = len(vals)

        num_rows = max(1, total_len // seq_len)
        usable_len = num_rows * seq_len
        reshaped = vals[:usable_len].reshape((num_rows, seq_len))

        columns = [f"step_{i}" for i in range(seq_len)]
        df = pd.DataFrame(reshaped, columns=columns)
        meta = Metadata.detect_from_dataframe(data=df, table_name="tabular_profiles")
        return df, num_rows, meta

    def _create_synthesizer(self, metadata: Metadata) -> Any:
        """Instantiate SDV synthesizer based on spec.synthesizer_type.

        Args:
            metadata: SDV Metadata instance.

        Returns:
            Synthesizer instance.
        """
        model_type = self.spec.synthesizer_type

        if model_type == "PARSynthesizer":
            return PARSynthesizer(
                metadata,
                epochs=self.spec.epochs,
                enforce_min_max_values=self.spec.enforce_min_max_values,
                verbose=self.spec.verbose,
                cuda=self.spec.cuda,
            )
        if model_type == "GaussianCopulaSynthesizer":
            return GaussianCopulaSynthesizer(
                metadata,
                enforce_min_max_values=self.spec.enforce_min_max_values,
            )
        if model_type == "CTGANSynthesizer":
            return CTGANSynthesizer(
                metadata,
                epochs=self.spec.epochs,
                enforce_min_max_values=self.spec.enforce_min_max_values,
                verbose=self.spec.verbose,
                cuda=self.spec.cuda,
            )
        if model_type == "TVAESynthesizer":
            return TVAESynthesizer(
                metadata,
                epochs=self.spec.epochs,
                enforce_min_max_values=self.spec.enforce_min_max_values,
                cuda=self.spec.cuda,
            )

        raise ValueError(f"Unsupported synthesizer type: {model_type}")

    def fit_and_sample(
        self,
        profile_name: str,
        series: pd.Series,
        scaling_factor: float = 1.0,
        clip_negative: bool = True,
        target_points: int | None = None,
    ) -> tuple[pd.Series, Any]:
        """Train or load SDV synthesizer and sample synthetic profile series.

        Args:
            profile_name: Identifier name for profile (used for logging & caching).
            series: Historical/raw profile Series.
            scaling_factor: Multiplier for synthesized profile values.
            clip_negative: Clamp negative values to zero.
            target_points: Total points to generate (defaults to len(series)).

        Returns:
            Tuple of (synthetic_pd_series, trained_synthesizer_instance).
        """
        seq_len = self.spec.sequence_length
        total_target_points = target_points if target_points is not None else len(series)
        model_type = self.spec.synthesizer_type

        model_file: Path | None = None
        if self.cache_dir:
            model_file = self.cache_dir / f"{profile_name}_{model_type}.pkl"

        if model_type == "PARSynthesizer":
            if model_file and model_file.exists():
                logger.info("Loading cached synthesizer model from %s", model_file)
                synth = PARSynthesizer.load(filepath=str(model_file))
            else:
                df, num_seq, meta = self.prepare_sequential_dataset(series, seq_len)
                synth = self._create_synthesizer(meta)
                logger.info(
                    "Fitting %s on profile '%s' (%d sequences of length %d, %d epochs)...",
                    model_type,
                    profile_name,
                    num_seq,
                    seq_len,
                    self.spec.epochs,
                )
                synth.fit(df)
                if model_file:
                    synth.save(filepath=str(model_file))
                    logger.info("Saved trained synthesizer model to %s", model_file)

            # Determine sample sequences needed
            needed_seqs = max(1, int(np.ceil(total_target_points / seq_len)))
            sample_count = self.spec.num_sequences if self.spec.num_sequences is not None else needed_seqs

            sampled_df = synth.sample(num_sequences=sample_count)
            # Flatten sampled values in sequential step order
            sorted_df = sampled_df.sort_values(by=["seq_id", "step"])
            synth_values = sorted_df["value"].to_numpy(dtype=float)

        else:
            # Tabular synthesizers
            synth_cls_map = {
                "GaussianCopulaSynthesizer": GaussianCopulaSynthesizer,
                "CTGANSynthesizer": CTGANSynthesizer,
                "TVAESynthesizer": TVAESynthesizer,
            }
            synth_cls = synth_cls_map.get(model_type, GaussianCopulaSynthesizer)

            if model_file and model_file.exists():
                logger.info("Loading cached synthesizer model from %s", model_file)
                synth = synth_cls.load(filepath=str(model_file))
            else:
                df_tab, num_rows, meta_tab = self.prepare_tabular_dataset(series, seq_len)
                synth = self._create_synthesizer(meta_tab)
                logger.info(
                    "Fitting %s on profile '%s' (%d rows x %d steps)...",
                    model_type,
                    profile_name,
                    num_rows,
                    seq_len,
                )
                synth.fit(df_tab)
                if model_file:
                    synth.save(filepath=str(model_file))
                    logger.info("Saved trained synthesizer model to %s", model_file)

            needed_rows = max(1, int(np.ceil(total_target_points / seq_len)))
            sampled_tab = synth.sample(num_rows=needed_rows)
            synth_values = sampled_tab.to_numpy(dtype=float).flatten()

        # Trim or extend to target points
        if len(synth_values) > total_target_points:
            synth_values = synth_values[:total_target_points]
        elif len(synth_values) < total_target_points:
            repeat_factor = int(np.ceil(total_target_points / len(synth_values)))
            synth_values = np.tile(synth_values, repeat_factor)[:total_target_points]

        # Post-processing
        if scaling_factor != 1.0:
            synth_values = synth_values * scaling_factor

        if clip_negative:
            synth_values = np.clip(synth_values, a_min=0.0, a_max=None)

        if self.spec.enforce_min_max_values:
            orig_min = float(series.min())
            orig_max = float(series.max()) * scaling_factor
            synth_values = np.clip(synth_values, a_min=orig_min, a_max=orig_max)

        synth_series = pd.Series(synth_values, name="synthetic_mult")
        return synth_series, synth
