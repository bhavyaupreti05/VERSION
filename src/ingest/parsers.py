"""Parsers for Cuckoo/CAPE sandbox JSON reports and CSV API sequences."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.ingest.schema import EVENT_COLUMNS


def _categorize_path(path_value: str) -> str:
    """Classify a file path argument into a coarse file_category."""
    lower = path_value.lower()
    if any(token in lower for token in ("\\users\\", "\\documents\\", "\\desktop\\", "\\pictures\\")):
        return "user_document"
    if any(token in lower for token in ("\\windows\\", "\\system32\\", "\\program files")):
        return "system"
    if "\\temp\\" in lower or "\\appdata\\" in lower:
        return "temp"
    return "other"


def _extract_file_category(call: dict[str, Any]) -> str:
    """Extract file_category from a Cuckoo/CAPE API call dict."""
    if "file_category" in call and call["file_category"]:
        return str(call["file_category"])
    arguments = call.get("arguments", {})
    if isinstance(arguments, dict):
        for key in ("filepath", "file_name", "path", "target", "newfilepath"):
            if key in arguments and arguments[key]:
                return _categorize_path(str(arguments[key]))
    return "none"


def parse_cuckoo_cape_json(
    json_path: Path,
    source_dataset: str = "cuckoo_cape",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Parse a Cuckoo or CAPE JSON report into normalized event rows and metadata."""
    with json_path.open("r", encoding="utf-8") as handle:
        report = json.load(handle)

    info = report.get("info", {})
    sample_id = str(report.get("sample_id") or info.get("id") or json_path.stem)
    family = str(report.get("family") or info.get("family") or "unknown")
    label = int(report.get("label", 1 if family.lower() != "benign" else 0))
    first_seen_date = str(report.get("first_seen_date") or info.get("started") or "")

    rows: list[dict[str, Any]] = []
    processes = report.get("behavior", {}).get("processes", [])
    for proc in processes:
        pid = int(proc.get("pid", 0))
        for call in proc.get("calls", []):
            rows.append(
                {
                    "sample_id": sample_id,
                    "family": family,
                    "label": label,
                    "timestamp": float(call.get("timestamp", call.get("time", 0.0))),
                    "pid": pid,
                    "api_name": str(call.get("api", call.get("api_name", ""))),
                    "return_value": str(call.get("return_value", call.get("return", ""))),
                    "file_category": _extract_file_category(call),
                    "source_dataset": source_dataset,
                }
            )

    events_df = pd.DataFrame(rows, columns=list(EVENT_COLUMNS))
    if not events_df.empty:
        events_df = events_df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)

    meta = {
        "sample_id": sample_id,
        "family": family,
        "label": label,
        "first_seen_date": first_seen_date,
        "source_dataset": source_dataset,
    }
    return events_df, meta


def parse_csv_sequence(
    csv_path: Path,
    source_dataset: str = "csv_sequence",
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Parse a CSV API sequence file into normalized event rows and per-sample metadata."""
    df = pd.read_csv(csv_path)
    if df.empty:
        return pd.DataFrame(columns=list(EVENT_COLUMNS)), []

    defaults: dict[str, Any] = {
        "sample_id": csv_path.stem,
        "family": "unknown",
        "label": 0,
        "timestamp": 0.0,
        "pid": 0,
        "api_name": "",
        "return_value": "",
        "file_category": "none",
        "source_dataset": source_dataset,
    }
    for col, default_val in defaults.items():
        if col not in df.columns:
            df[col] = default_val

    df["sample_id"] = df["sample_id"].astype(str)
    df["family"] = df["family"].astype(str)
    df["label"] = df["label"].astype(int)
    df["timestamp"] = df["timestamp"].astype(float)
    df["pid"] = df["pid"].astype(int)
    df["api_name"] = df["api_name"].astype(str)
    df["return_value"] = df["return_value"].astype(str)
    df["file_category"] = df["file_category"].astype(str)
    df["source_dataset"] = df["source_dataset"].astype(str)

    events_df = df[list(EVENT_COLUMNS)].copy()
    events_df = events_df.sort_values(["sample_id", "timestamp"], kind="mergesort").reset_index(
        drop=True
    )

    metadata_list: list[dict[str, Any]] = []
    for sample_id, group in events_df.groupby("sample_id", sort=False):
        first_row = group.iloc[0]
        metadata_list.append(
            {
                "sample_id": str(sample_id),
                "family": str(first_row["family"]),
                "label": int(first_row["label"]),
                "first_seen_date": "",
                "source_dataset": str(first_row["source_dataset"]),
            }
        )
    return events_df, metadata_list
