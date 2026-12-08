.DEFAULT_GOAL := help
PYTHON ?= python3
OUT ?= $(CURDIR)/build/paper
BACKEND ?= local
ACCOUNT ?=
WORKERS ?= 16
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
export MPLBACKEND := Agg
export PYTHONDONTWRITEBYTECODE := 1

.PHONY: help figures test-clean reproduce reproduce-section5 reproduce-other
help:
	@echo 'make figures             Redraw the 15 released figures without refitting'
	@echo 'make test-clean          Fresh installation, small numerical checks, and all 15 redraws'
	@echo 'make reproduce-section5  Recompute Figs. 08–12 from observations/seeds'
	@echo 'make reproduce-other     Recompute Figs. 01–07 and S1 from seeds/formulas'
	@echo 'make reproduce           Run both numerical parts (not the historical timing table)'
	@echo 'Use allocated compute, or specify BACKEND=slurm ACCOUNT=...; see reproduction/README.md'
figures test-clean reproduce reproduce-section5 reproduce-other:
	"$(PYTHON)" reproduction/launch.py $@ --out "$(OUT)" --backend "$(BACKEND)" --account "$(ACCOUNT)" --workers "$(WORKERS)"
