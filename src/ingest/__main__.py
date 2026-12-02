"""CLI entry point for `python -m src.ingest`."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from src.ingest.pipeline import run_ingestion


def main() -> None:
    """Parse CLI arguments and run Stage 2 ingestion."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="Run Stage 2 data ingestion and te labelling.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/data.yaml"),
        help="Path to data ingestion YAML config.",
    )
    args = parser.parse_args()
    run_ingestion(args.config)


if __name__ == "__main__":
    main()
