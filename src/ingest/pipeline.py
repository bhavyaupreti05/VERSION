"""End-to-end ingestion pipeline for Stage 2."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.ingest.parsers import parse_csv_sequence, parse_cuckoo_cape_json
from src.ingest.quality_report import build_quality_report, write_quality_report
from src.ingest.schema import EVENT_COLUMNS, METADATA_COLUMNS
from src.ingest.te_detector import TeDetector

logger = logging.getLogger(__name__)


def load_config(config_path: Path) -> dict[str, Any]:
    """Load YAML configuration from disk."""
    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected dict in config {config_path}")
    return data


def run_ingestion(config_path: Path, base_dir: Path | None = None) -> dict[str, Any]:
    """Ingest raw JSON/CSV traces, detect te boundaries, and emit quality reports."""
    cfg = load_config(config_path)
    root = base_dir if base_dir is not None else Path.cwd()
    paths_cfg = cfg["paths"]

    raw_dir = root / paths_cfg["raw_dir"]
    events_out = root / paths_cfg["events_file"]
    meta_out = root / paths_cfg["metadata_file"]
    report_md = root / paths_cfg["quality_report_md"]
    report_json = root / paths_cfg["quality_report_json"]

    detector = TeDetector(cfg.get("te_detection", {}))

    event_frames: list[pd.DataFrame] = []
    meta_rows: list[dict[str, Any]] = []

    if raw_dir.exists():
        for json_file in sorted(raw_dir.rglob("*.json")):
            ev_df, meta = parse_cuckoo_cape_json(json_file)
            if not ev_df.empty:
                event_frames.append(ev_df)
            meta_rows.append(meta)

        for csv_file in sorted(raw_dir.rglob("*.csv")):
            ev_df, metas = parse_csv_sequence(csv_file)
            if not ev_df.empty:
                event_frames.append(ev_df)
            meta_rows.extend(metas)

    events_df = (
        pd.concat(event_frames, ignore_index=True)
        if event_frames
        else pd.DataFrame(columns=list(EVENT_COLUMNS))
    )

    enriched_meta: list[dict[str, Any]] = []
    for meta in meta_rows:
        sample_id = meta["sample_id"]
        sample_events = events_df[events_df["sample_id"] == sample_id]
        te_res = detector.detect(sample_events)
        logger.info(
            "sample_id=%s label=%s te_found=%s te_index=%s te_rule=%s",
            sample_id,
            meta["label"],
            te_res.te_found,
            te_res.te_index,
            te_res.te_rule_fired,
        )
        enriched_meta.append(
            {
                **meta,
                "te_index": te_res.te_index,
                "te_rule_fired": te_res.te_rule_fired,
                "te_found": te_res.te_found,
            }
        )

    metadata_df = (
        pd.DataFrame(enriched_meta, columns=list(METADATA_COLUMNS))
        if enriched_meta
        else pd.DataFrame(columns=list(METADATA_COLUMNS))
    )

    events_out.parent.mkdir(parents=True, exist_ok=True)
    meta_out.parent.mkdir(parents=True, exist_ok=True)
    events_df.to_parquet(events_out, index=False)
    metadata_df.to_parquet(meta_out, index=False)

    report = build_quality_report(events_df, metadata_df)
    write_quality_report(report, report_md, report_json)
    return report
