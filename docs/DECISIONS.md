# Architecture & Project Decisions

## Decisions to Confirm Before Stage 2

| Decision | Default | Your answer |
|---|---|---|
| Target OS | Windows | |
| Data source | Option A: existing Cuckoo/CAPE sandbox reports | |
| Fallback | Option B: sequence-only dataset with a documented proxy for `te` | |
| Live ransomware execution | **No** (only with supervisor approval, in an isolated, network-disconnected VM with snapshots and no real data) | |
| Benign workloads | office, browsers, backup agents, archivers, installers, updaters, compilers, system services | |

## Stage Log

- **Stage 1 (Scaffold):** Repository layout, YAML config stubs, CI workflow, `Makefile`, `pyproject.toml`, `.gitignore` (`data/` and `models/` excluded), and scaffold smoke tests created. No model or ingestion code implemented yet.
- **Stage 2 (`src/ingest`):** Implemented Cuckoo/CAPE JSON and CSV API sequence parsers, config-driven `TeDetector` (Rule 1 primary crypto-then-user-doc-destructive, Rule 2 fallback consecutive writes), and Markdown/JSON data-quality reporting (`results/tables/data_quality_report.md`, `results/metrics/data_quality_report.json`). Both Option A and Option B parsers are supported.
- **Stage 3 (`src/preprocess`, `src/windows`):** Implemented train-only `ApiVocabulary`, strict pre-`te` event slicing (`event_index < te_index`), sliding windows for `W in [25, 50, 100, 200]`, and seeded benign/ransomware length-distribution matching.
- **Stage 4 (`src/splits`):** Implemented deterministic `random`, `family_disjoint`, and `chronological` split strategies with JSON persistence (`save_splits_json` / `load_splits_json`).
- **Stage 5 (Baselines):** Implemented `TabularBaseline` (`logistic_regression`, `random_forest` with train-only TF-IDF), `CNN1DClassifier`, and `train_torch_classifier` with train-only class weighting.
- **Stages 6–8 (Research Core Complete):** Implemented `SequenceClassifier` (LSTM/GRU), early-warning evaluation metrics (`compute_pr_auc`, `compute_early_warning_latency`, `evaluate_per_family`, `evaluate_benign_false_positives`), `ResponsePolicy` (simulated log/alert/suspend), and `replay_trace` streaming engine.
- **Stage 9 (Product Layer):** Implemented `HashAllowlist`, `CanaryMonitor`, `SupervisorHandler` (timeout-to-block default, plain-language evidence, decision logging), and `LiveAgent`.
