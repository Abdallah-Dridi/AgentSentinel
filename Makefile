PYTHON ?= .venv/bin/python
export OPENBLAS_NUM_THREADS = 1
export OMP_NUM_THREADS = 1
export MKL_NUM_THREADS = 1
.NOTPARALLEL:
.PHONY: download prepare eda train evaluate notebooks test reproduce

download:
	$(PYTHON) scripts/download_data.py

prepare:
	$(PYTHON) scripts/prepare_data.py

eda:
	$(PYTHON) scripts/eda.py

train:
	$(PYTHON) scripts/train.py

evaluate:
	$(PYTHON) scripts/evaluate.py
	$(PYTHON) scripts/plot_results.py

notebooks:
	$(PYTHON) scripts/execute_notebooks.py

test:
	$(PYTHON) -m pytest -q

reproduce: download prepare eda train evaluate notebooks test
