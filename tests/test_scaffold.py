"""Stage 1 scaffold smoke tests."""

from __future__ import annotations

import importlib
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent

EXPECTED_DIRS: tuple[str, ...] = (
    "configs",
    "data/raw",
    "data/interim",
    "data/processed",
    "data/splits",
    "models",
    "src",
    "tests",
    "notebooks",
    "results/metrics",
    "results/figures",
    "results/tables",
    "docs",
    "scripts",
    ".github/workflows",
)

EXPECTED_CONFIGS: tuple[str, ...] = (
    "data.yaml",
    "windows.yaml",
    "splits.yaml",
    "baselines.yaml",
    "lstm.yaml",
    "response.yaml",
)

EXPECTED_PACKAGES: tuple[str, ...] = (
    "src",
    "src.ingest",
    "src.preprocess",
    "src.windows",
    "src.splits",
    "src.models",
    "src.train",
    "src.evaluate",
    "src.streaming",
    "src.response",
)


def test_expected_directories_exist() -> None:
    """Verify required Stage 1 directories are present."""
    for rel_dir in EXPECTED_DIRS:
        assert (REPO_ROOT / rel_dir).is_dir(), f"Missing directory: {rel_dir}"


def test_expected_root_files_exist() -> None:
    """Verify core repository files and documentation exist."""
    for rel_file in (
        "Makefile",
        "pyproject.toml",
        "README.md",
        ".gitignore",
        ".pre-commit-config.yaml",
        ".github/workflows/ci.yml",
        "docs/DECISIONS.md",
    ):
        assert (REPO_ROOT / rel_file).is_file(), f"Missing file: {rel_file}"


def test_configs_parse_with_seed() -> None:
    """Verify all YAML configs parse cleanly and define an integer seed."""
    for cfg_name in EXPECTED_CONFIGS:
        cfg_path = REPO_ROOT / "configs" / cfg_name
        assert cfg_path.is_file(), f"Missing config: {cfg_name}"
        with cfg_path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
        assert isinstance(data, dict), f"Config {cfg_name} must parse to a dict"
        assert isinstance(data.get("seed"), int), f"Config {cfg_name} missing integer seed"


def test_src_packages_importable() -> None:
    """Verify all scaffolded src packages import cleanly."""
    for pkg in EXPECTED_PACKAGES:
        module = importlib.import_module(pkg)
        assert module is not None


def test_gitignore_ignores_data_and_models() -> None:
    """Verify Rule 10: data/ and models/ are listed in .gitignore."""
    gitignore_lines = {
        line.strip()
        for line in (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    }
    assert "data/" in gitignore_lines
    assert "models/" in gitignore_lines
