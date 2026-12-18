PYTHON ?= python3
CLI = $(PYTHON) -B ops/control.py
MODE ?= plan
export RUN_ID STAGE MODE

.PHONY: test doctor verify-stage verify-all
test:
	@set -e; for d in ops inputs scoring endpoints audit; do $(PYTHON) -B -m unittest discover -s "$$d"; done
doctor:
	$(CLI) doctor
verify-stage:
	$(CLI) verify-stage "$$STAGE" --run-id "$$RUN_ID" --require-pass
verify-all:
	$(CLI) verify-all --require-pass
stage-%:
	@case "$$MODE" in plan) $(CLI) plan "$*" --run-id "$$RUN_ID" ;; guard) $(CLI) guard "$*" --run-id "$$RUN_ID" ;; *) echo "Only plan and guard are supported offline" >&2; exit 2 ;; esac
