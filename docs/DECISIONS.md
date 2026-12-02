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
