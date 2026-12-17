SHELL := /bin/bash
RUN ?= cys2-pilot
.PHONY: watch running
watch:
	@bash $(dir $(abspath $(lastword $(MAKEFILE_LIST))))watch.sh '$(RUN)'
running:
	@squeue -u $$USER -o '%.20i %.24j %.10T %.12M %.30R'
