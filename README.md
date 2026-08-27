# PNNL Profiler SDV

A preprocessing component for power distribution network models that inspects OpenDSS circuits, extracts load and generation profiles (such as SMART-DS profiles), trains generative time-series synthesizers using Synthetic Data Vault (SDV), and writes updated model profiles with statistical validation and diagnostic plots.

---

## Features

- **OpenDSS Model Inspection**: Automatically discovers `LoadShape`, `Load`, and `PVSystem` components, their multiplier arrays, and referenced CSV profile files.
- **SDV Sequential & Tabular Synthesis**: Supports `PARSynthesizer` (Probabilistic AutoRegressive time-series generation), `GaussianCopulaSynthesizer`, `CTGANSynthesizer`, and `TVAESynthesizer`.
- **Model Checkpointing & Caching**: Save and load trained synthesizer checkpoints (`.pkl`) to avoid redundant training.
- **Fidelity & Discrepancy Evaluation**: Computes summary statistics, Wasserstein distance (Earth Mover's Distance), Kolmogorov-Smirnov test statistics, and Maximum Mean Discrepancy (MMD).
- **Automated Visualization**: Generates time-series overlays (real vs synthetic), empirical CDFs, probability density histograms, and metrics summary charts.
- **OEDISI Preprocessing Standard**: Fully aligned with OEDISI component blueprints with strict declarative configuration via Pydantic (`schema.json` and `component_definition.json`).

---

## Installation

Using `uv`:
```bash
git clone https://github.com/openEDI/pnnl-profiler-sdv.git
cd pnnl-profiler-sdv
uv sync
```

Or using `pip`:
```bash
pip install -e .
```

---

## Usage

### 1. Run via CLI
Execute profile extraction and synthetic generation on an OpenDSS model using a scenario configuration file:

```bash
uv run pnnl-profiler-sdv scenarios/control_feeder_profiler.json
```

Or using the installed console script:
```bash
pnnl-profiler-sdv -c path/to/config.json --log-level INFO
```

### 2. Export / Update JSON Schema
Export the JSON Schema definition matching `ComponentParameters`:

```bash
uv run pnnl-profiler-sdv --generate-schema schema.json
```

---

## Configuration Schema

Below is an example configuration JSON file (`scenarios/control_feeder_profiler.json`):

```json
{
  "name": "control_feeder_sdv_profiling",
  "model_dir": "/path/to/opendss",
  "master_file": "Master.dss",
  "profile_dir": "/path/to/profiles",
  "output_dir": "outputs/control_feeder_synthetic",
  "in_place": false,
  "synthesizer_spec": {
    "synthesizer_type": "PARSynthesizer",
    "epochs": 50,
    "sequence_length": 96,
    "enforce_min_max_values": true
  },
  "profile_filter": {
    "group_by": "loadshape",
    "selected_profiles": [
      "res_kw_5356_pu",
      "com_kw_19494_pu"
    ],
    "scaling_factor": 1.0,
    "clip_negative": true,
    "sample_start_idx": 0,
    "sample_length": 672
  },
  "evaluate_metrics": true,
  "plot_results": true
}
```

### Parameter Reference

| Field | Type | Default | Description |
|---|---|---|---|
| `model_dir` | `string` | *(required)* | Path to directory containing OpenDSS model files. |
| `master_file` | `string` | `"master.dss"` | Master OpenDSS file name. |
| `profile_dir` | `string` | `null` | Optional explicit directory where CSV profiles reside. |
| `output_dir` | `string` | `null` | Destination directory for modified OpenDSS model, profiles, and plots. |
| `in_place` | `boolean` | `false` | Modify OpenDSS model and profiles in place (mutually exclusive with `output_dir`). |
| `synthesizer_spec` | `object` | `{}` | SDV model hyperparameters (`synthesizer_type`, `epochs`, `sequence_length`, `cuda`). |
| `profile_filter` | `object` | `{}` | Profile slicing and selection (`selected_profiles`, `scaling_factor`, `sample_length`). |
| `model_cache_dir` | `string` | `null` | Directory to save and reuse trained `.pkl` model checkpoints. |
| `evaluate_metrics`| `boolean` | `true` | Compute distribution discrepancy metrics (Wasserstein, KS, MMD). |
| `plot_results` | `boolean` | `true` | Generate diagnostic PNG plots. |

---

## Testing

Run all unit and integration tests using `pytest`:

```bash
uv run pytest
```

Run only unit tests:
```bash
uv run pytest tests/unit/
```

Run integration test against SMART-DS `control_feeder`:
```bash
uv run pytest tests/integration/
```

Check code style and linting:
```bash
uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy src
```
