.DEFAULT_GOAL := help
PYTHON ?= python3
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1

.PHONY: help test check examples
help:
	@echo 'make test       Run the package tests'
	@echo 'make check      Verify the release inventory and documentation'
	@echo 'make examples   Run three small conjugate examples'
test:
	"$(PYTHON)" -m unittest discover -s tests
check:
	"$(PYTHON)" tools/check_release.py
examples:
	"$(PYTHON)" -m examples.conjugate
