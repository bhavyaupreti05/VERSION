"""Data-quality report generation (Markdown + JSON) for ingested traces."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def build_quality_report(
    events_df: pd.DataFrame,
    metadata_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compute summary statistics for ingested events and sample metadata."""
    total_samples = int(len(metadata_df))
    benign_count = int((metadata_df["label"] == 0).sum()) if total_samples else 0
    ransom_count = int((metadata_df["label"] == 1).sum()) if total_samples else 0

    ransom_df = metadata_df[metadata_df["label"] == 1]
    benign_df = metadata_df[metadata_df["label"] == 0]

    family_counts = {
        str(k): int(v) for k, v in ransom_df["family"].value_counts().to_dict().items()
    }
    benign_categories = {
        str(k): int(v) for k, v in benign_df["family"].value_counts().to_dict().items()
    }

    if events_df.empty:
        trace_stats = {"min": 0, "median": 0.0, "p95": 0.0, "max": 0}
    else:
        lengths = events_df.groupby("sample_id").size().to_numpy(dtype=float)
        trace_stats = {
            "min": int(np.min(lengths)),
            "median": float(np.median(lengths)),
            "p95": float(np.percentile(lengths, 95)),
            "max": int(np.max(lengths)),
        }

    te_found_total = int(metadata_df["te_found"].sum()) if total_samples else 0
    te_found_ransom = int(ransom_df["te_found"].sum()) if ransom_count else 0
    excluded_no_te_ransom = ransom_count - te_found_ransom

    rule_counts = {
        str(k): int(v)
        for k, v in metadata_df["te_rule_fired"].value_counts().to_dict().items()
    }

    return {
        "total_samples": total_samples,
        "total_events": int(len(events_df)),
        "class_balance": {
            "benign": benign_count,
            "ransomware": ransom_count,
            "benign_pct": round(100.0 * benign_count / total_samples, 2) if total_samples else 0.0,
            "ransomware_pct": round(100.0 * ransom_count / total_samples, 2) if total_samples else 0.0,
        },
        "ransomware_families": family_counts,
        "benign_app_categories": benign_categories,
        "trace_length_distribution": trace_stats,
        "te_summary": {
            "te_found_total": te_found_total,
            "te_found_rate_overall": round(te_found_total / total_samples, 4) if total_samples else 0.0,
            "te_found_ransomware": te_found_ransom,
            "te_found_rate_ransomware": round(te_found_ransom / ransom_count, 4) if ransom_count else 0.0,
            "excluded_no_te_ransomware_count": excluded_no_te_ransom,
            "rules_fired": rule_counts,
        },
    }


def write_quality_report(
    report: dict[str, Any],
    md_path: Path,
    json_path: Path,
) -> None:
    """Write the data-quality report to JSON and Markdown files."""
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)

    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    cb = report["class_balance"]
    tl = report["trace_length_distribution"]
    te = report["te_summary"]

    lines = [
        "# Data Quality Report",
        "",
        f"- **Total samples:** {report['total_samples']}",
        f"- **Total events:** {report['total_events']}",
        f"- **Class balance:** Benign = {cb['benign']} ({cb['benign_pct']}%), "
        f"Ransomware = {cb['ransomware']} ({cb['ransomware_pct']}%)",
        "",
        "## Trace Length Distribution (events per sample)",
        "",
        f"- Min: {tl['min']}",
        f"- Median: {tl['median']}",
        f"- P95: {tl['p95']}",
        f"- Max: {tl['max']}",
        "",
        "## Pre-Encryption (`te`) Detection Summary",
        "",
        f"- `te` found (overall): {te['te_found_total']} ({te['te_found_rate_overall']:.2%})",
        f"- `te` found (ransomware): {te['te_found_ransomware']} ({te['te_found_rate_ransomware']:.2%})",
        f"- Ransomware samples with no `te` (excluded from early-warning eval): "
        f"{te['excluded_no_te_ransomware_count']}",
        "",
        "### Rules Fired",
        "",
    ]
    for rule, count in te["rules_fired"].items():
        lines.append(f"- `{rule}`: {count}")

    lines.extend(["", "## Ransomware Families", ""])
    if report["ransomware_families"]:
        for fam, count in report["ransomware_families"].items():
            lines.append(f"- `{fam}`: {count}")
    else:
        lines.append("- None")

    lines.extend(["", "## Benign App Categories", ""])
    if report["benign_app_categories"]:
        for cat, count in report["benign_app_categories"].items():
            lines.append(f"- `{cat}`: {count}")
    else:
        lines.append("- None")

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
