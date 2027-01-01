PYTHON ?= python3
ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/../..)
OUT ?= $(SCRATCH)/qfo06-cross-species-pilot-20261217
HISTORY ?= $(SCRATCH)/qfo06-full-proteome-20261216
.PHONY: prepare pilot running
prepare:
	$(PYTHON) $(ROOT)/scripts/qfo06-cross-species/prepare_pilot.py --history $(HISTORY) --out $(OUT)
pilot: prepare
	@if squeue -u $$USER -h -o '%j' | grep -qx qfo06-cross-pilot; then echo 'Pilot already queued or running'; exit 1; fi
	cd $(ROOT) && sbatch --output=$(OUT)/slurm-%j.log scripts/qfo06-cross-species/run-pilot.sbatch $(OUT)
running:
	@squeue -u $$USER -n qfo06-cross-pilot -o '%.18i %.12T %.12M %R'
