# RansomGuard Early (`ransomware-early-detection`)

A behaviour-based crypto-ransomware early-warning research core for Windows PCs. It monitors per-process API and system activity and targets the behavioral window **strictly before** the first destructive file operation (`te`).

> **Status:** Stages 1–9 (Research Core + Product Layer) complete and unit-tested on synthetic traces. No real-dataset experiments or metrics exist in `results/` yet.

## Pipeline Architecture

```mermaid
flowchart LR
    A["Data Acquisition (Sandbox Reports / API Sequences)"] --> B["Preprocessing (Normalize Schema & te Labelling)"]
    B --> C["Sequence Construction (Pre-te Sliding Windows & Splits)"]
    C --> D["LSTM Training (Train-Only Vocab, Weights & Fit)"]
    D --> E["Early-Warning Evaluation (PR-AUC, Latency & False Positives)"]
    E --> F["Response Analysis (Simulated Alert / Suspend Policy)"]
```

## Non-Negotiable Engineering Rules

1. **No leakage:** vocabularies, scalers, class weights, and oversampling are fitted on `train` only. Splits are seeded and saved as JSON.
2. **Pre-encryption rule:** ransomware windows use only events strictly before `te`. Any window at or after `te` is excluded and enforced by unit tests.
3. **Matched window lengths:** benign and ransomware windows maintain matching length distributions.
4. **Simulated containment:** containment in research code is simulated (log/flag only); never write, modify, or execute live ransomware.
5. **Reproducibility:** config-driven via `configs/*.yaml`, seeded, logged, and `data/` + `models/` are gitignored.

## Repository Layout

- `configs/` — YAML configurations (`data.yaml`, `windows.yaml`, `splits.yaml`, `baselines.yaml`, `lstm.yaml`, `response.yaml`)
- `data/` — local raw, interim, processed, and split artifacts (gitignored)
- `models/` — saved model checkpoints (gitignored)
- `src/` — modular research packages (`ingest`, `preprocess`, `windows`, `splits`, `models`, `train`, `evaluate`, `streaming`, `response`)
- `tests/` — unit and invariant test suite (`pytest`)
- `results/` — generated metrics, figures, and tables
- `docs/` — project decisions (`DECISIONS.md`)
- `notebooks/`, `scripts/` — exploratory analysis and utility scripts

## Setup & Tests

```bash
# Using Make (Linux / macOS / Git Bash / Windows with GNU Make)
make setup
make test

# Or directly with Python (Windows PowerShell)
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m pytest
```
