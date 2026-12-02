"""Stage 2 ingestion and te-detection unit tests using synthetic fake traces only."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml

from src.ingest.parsers import parse_csv_sequence, parse_cuckoo_cape_json
from src.ingest.pipeline import run_ingestion
from src.ingest.schema import EVENT_COLUMNS
from src.ingest.te_detector import TeDetector

DEFAULT_TE_CFG = {
    "enable_primary_rule": True,
    "enable_fallback_rule": True,
    "fallback_consecutive_writes": 3,
    "crypto_apis": ["CryptEncrypt", "BCryptEncrypt"],
    "destructive_file_apis": ["WriteFile", "MoveFileW", "DeleteFileW"],
    "file_write_apis": ["WriteFile", "NtWriteFile"],
    "user_doc_categories": ["user_document"],
}


def _make_events(rows: list[tuple[str, str]]) -> pd.DataFrame:
    """Build a synthetic normalized events DataFrame from (api_name, file_category) pairs."""
    records = [
        {
            "sample_id": "syn_001",
            "family": "syn_family",
            "label": 1,
            "timestamp": float(idx),
            "pid": 1234,
            "api_name": api,
            "return_value": "0",
            "file_category": cat,
            "source_dataset": "synthetic",
        }
        for idx, (api, cat) in enumerate(rows)
    ]
    return pd.DataFrame(records, columns=list(EVENT_COLUMNS))


def test_te_rule1_crypto_then_user_doc_destructive() -> None:
    """Rule 1 fires on first destructive user_document op after a crypto API."""
    detector = TeDetector(DEFAULT_TE_CFG)
    events = _make_events(
        [
            ("RegOpenKeyExW", "none"),
            ("WriteFile", "temp"),            # Before crypto: ignored by Rule 1
            ("CryptEncrypt", "none"),         # Crypto API seen
            ("WriteFile", "system"),          # System file: ignored by Rule 1
            ("MoveFileW", "user_document"),   # Index 4 -> Rule 1 fires here
        ]
    )
    res = detector.detect(events)
    assert res.te_found is True
    assert res.te_index == 4
    assert res.te_rule_fired == "rule1_crypto_then_user_doc_destructive"


def test_te_rule2_fallback_consecutive_writes() -> None:
    """Rule 2 fallback fires on N consecutive file writes when Rule 1 does not trigger."""
    detector = TeDetector(DEFAULT_TE_CFG)
    events = _make_events(
        [
            ("RegOpenKeyExW", "none"),
            ("WriteFile", "other"),
            ("WriteFile", "other"),
            ("WriteFile", "other"),  # 3 consecutive writes starting at index 1
        ]
    )
    res = detector.detect(events)
    assert res.te_found is True
    assert res.te_index == 1
    assert res.te_rule_fired == "rule2_fallback_consecutive_writes"


def test_te_not_found_flagged() -> None:
    """Samples without te are flagged with te_found=False and te_index=None."""
    detector = TeDetector(DEFAULT_TE_CFG)
    events = _make_events(
        [
            ("RegOpenKeyExW", "none"),
            ("CreateFileW", "user_document"),
            ("CloseHandle", "none"),
        ]
    )
    res = detector.detect(events)
    assert res.te_found is False
    assert res.te_index is None
    assert res.te_rule_fired == "none"


def test_parse_cuckoo_cape_json(tmp_path: Path) -> None:
    """Synthetic Cuckoo/CAPE JSON report normalizes to the expected event schema."""
    report = {
        "sample_id": "syn_json_1",
        "family": "lockbit_syn",
        "label": 1,
        "info": {"started": "2026-01-01"},
        "behavior": {
            "processes": [
                {
                    "pid": 400,
                    "calls": [
                        {
                            "timestamp": 1.0,
                            "api": "CryptEncrypt",
                            "return_value": "1",
                            "arguments": {},
                        },
                        {
                            "timestamp": 2.0,
                            "api": "WriteFile",
                            "return_value": "1",
                            "arguments": {"filepath": "C:\\Users\\alice\\Documents\\tax.docx"},
                        },
                    ],
                }
            ]
        },
    }
    json_path = tmp_path / "syn_json_1.json"
    json_path.write_text(json.dumps(report), encoding="utf-8")

    events_df, meta = parse_cuckoo_cape_json(json_path)
    assert list(events_df.columns) == list(EVENT_COLUMNS)
    assert len(events_df) == 2
    assert events_df.iloc[1]["file_category"] == "user_document"
    assert meta["sample_id"] == "syn_json_1"
    assert meta["label"] == 1


def test_parse_csv_sequence_and_end_to_end_pipeline(tmp_path: Path) -> None:
    """End-to-end ingestion on synthetic JSON + CSV writes parquet and quality reports."""
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True)

    # Synthetic benign CSV trace (no te)
    csv_path = raw_dir / "benign.csv"
    csv_path.write_text(
        "sample_id,family,label,timestamp,pid,api_name,return_value,file_category\n"
        "ben_1,office,0,0.1,100,CreateFileW,0,user_document\n"
        "ben_1,office,0,0.2,100,CloseHandle,0,none\n",
        encoding="utf-8",
    )

    # Synthetic ransomware JSON trace (Rule 1 te)
    ransom_json = raw_dir / "ransom.json"
    ransom_json.write_text(
        json.dumps(
            {
                "sample_id": "ran_1",
                "family": "syn_ransom",
                "label": 1,
                "behavior": {
                    "processes": [
                        {
                            "pid": 200,
                            "calls": [
                                {"timestamp": 0.1, "api": "CryptEncrypt", "return_value": "1"},
                                {
                                    "timestamp": 0.2,
                                    "api": "WriteFile",
                                    "return_value": "1",
                                    "file_category": "user_document",
                                },
                            ],
                        }
                    ]
                },
            }
        ),
        encoding="utf-8",
    )

    # Synthetic ransomware CSV trace with NO te (must be flagged/counted)
    no_te_csv = raw_dir / "no_te.csv"
    no_te_csv.write_text(
        "sample_id,family,label,timestamp,pid,api_name,return_value,file_category\n"
        "ran_no_te,syn_ransom,1,0.1,300,RegOpenKeyExW,0,none\n",
        encoding="utf-8",
    )

    cfg = {
        "seed": 42,
        "paths": {
            "raw_dir": "data/raw",
            "interim_dir": "data/interim",
            "processed_dir": "data/processed",
            "metadata_file": "data/interim/sample_metadata.parquet",
            "events_file": "data/interim/events.parquet",
            "quality_report_md": "results/tables/data_quality_report.md",
            "quality_report_json": "results/metrics/data_quality_report.json",
        },
        "te_detection": DEFAULT_TE_CFG,
    }
    cfg_path = tmp_path / "data.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    # Also verify direct CSV parser
    csv_df, csv_meta = parse_csv_sequence(csv_path)
    assert len(csv_df) == 2
    assert len(csv_meta) == 1

    report = run_ingestion(cfg_path, base_dir=tmp_path)
    assert report["total_samples"] == 3
    assert report["class_balance"]["benign"] == 1
    assert report["class_balance"]["ransomware"] == 2
    assert report["te_summary"]["te_found_ransomware"] == 1
    assert report["te_summary"]["excluded_no_te_ransomware_count"] == 1
    assert (tmp_path / "data/interim/events.parquet").is_file()
    assert (tmp_path / "data/interim/sample_metadata.parquet").is_file()
    assert (tmp_path / "results/tables/data_quality_report.md").is_file()
    assert (tmp_path / "results/metrics/data_quality_report.json").is_file()
