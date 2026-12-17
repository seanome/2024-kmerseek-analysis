SPECIES ?= ecoli
RUN_ROOT := $(SCRATCH)/qfo06-full-proteome-20261216
.PHONY: watch status
status:
	@squeue -u $$USER -o '%.20i %.22j %.9T %.10M %.30R'
watch:
	@bash $(dir $(abspath $(lastword $(MAKEFILE_LIST))))watch.sh '$(SPECIES)'
