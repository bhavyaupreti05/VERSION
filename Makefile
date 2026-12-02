PYTHON ?= python

.PHONY: setup test data train eval reproduce

setup:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -e ".[dev]"

test:
	$(PYTHON) -m pytest

data:
	$(PYTHON) -m src.ingest --config configs/data.yaml

train:
	@echo "Stages 5-6 (src/train) not implemented yet." && exit 1

eval:
	@echo "Stage 7 (src/evaluate) not implemented yet." && exit 1

reproduce:
	@echo "Full pipeline reproduction not implemented yet." && exit 1
