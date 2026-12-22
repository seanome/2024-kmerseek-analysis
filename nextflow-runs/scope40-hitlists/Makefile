# SCOPe40 all-against-all with kept hit lists, for the leaderboard's SCOPe40 page.
#
#   make test                 score_hitlist.py against Foldseek's bench.noselfhit.awk (laptop is fine)
#   make lint                 nextflow lint, no run
#   make pdbstyle             on Sherlock: fetch the SCOPe 2.08 40% domain structures (login node)
#   make score-kmerseek       on Sherlock: list and score the existing kmerseek pair tables
#   make run-sbatch           on Sherlock: the searches, head job in tmux on a compute node
#   make watch / make stop    attach to the live table / stop the run cleanly
# Never `make run-sbatch` on the laptop: the searches are Sherlock-sized.
SHELL := /bin/bash
MAKEFILE_DIR := $(abspath $(dir $(firstword $(MAKEFILE_LIST))))

NEXTFLOW ?= nextflow
MAC_NEXTFLOW := /Users/olga/anaconda3/envs/nf-core-v2/bin/nextflow
LINT_NF := $(if $(wildcard $(MAC_NEXTFLOW)),NXF_JAVA_HOME=/Users/olga/anaconda3/envs/nf-core-v2/lib/jvm $(MAC_NEXTFLOW),$(NEXTFLOW))
MAC_PYTHON := /Users/olga/code/protein-function-annotation-leaderboard/.venv/bin/python
PYTHON ?= $(if $(wildcard $(MAC_PYTHON)),$(MAC_PYTHON),python3)

SCRATCH_DIR ?= $(if $(SCRATCH),$(SCRATCH),$(HOME)/data)
SCOPE_DIR   ?= $(SCRATCH_DIR)/scope
FASTA       ?= $(SCOPE_DIR)/astral-scopedom-seqres-gd-sel-gs-bib-40-2.08.fa
PDBSTYLE    ?= $(SCOPE_DIR)/pdbstyle-2.08
PDBSTYLE_URL := https://scop.berkeley.edu/downloads/pdbstyle/pdbstyle-sel-gs-bib-40-2.08.tgz
OUTDIR      ?= $(SCOPE_DIR)/results-scope40-hitlists
LAUNCH_DIR  ?= $(MAKEFILE_DIR)/runs/main
NF_ARGS     ?=

HEAD_ACCOUNT   ?= ayeletv
HEAD_PARTITION ?= hns
HEAD_QOS       ?= normal
HEAD_CPUS      ?= 2
HEAD_MEM       ?= 8G
HEAD_XMX       ?= 6g
HEAD_TIME      ?= 1-00:00:00
HEAD_SESSION   ?= scope40hits
HEAD_JOBNAME   ?= nfdrv-scope40-hits
export NXF_OPTS := -Xms1g -Xmx$(HEAD_XMX)

# -resume, single dash. Never piped through tee. TEA_ENV (set below) is passed on so that
# the folder `make tea-env` wrote and run-sbatch checks is the one teaConvert uses.
NF_RUN = $(NEXTFLOW) run $(MAKEFILE_DIR)/main.nf -profile sherlock -resume \
         --fasta $(FASTA) --pdbstyle $(PDBSTYLE) --outdir $(OUTDIR) --tea_env $(TEA_ENV) $(NF_ARGS)

.PHONY: test lint pdbstyle tea-env score-kmerseek curves-sbatch true-pairs-sbatch fp-per-query-sbatch fp-per-query-v060-sbatch fp-per-query-v060-sf-rule-sbatch merge-measured-sbatch run-sbatch watch stop

# tea_convert (github.com/PickyBinders/tea, pinned to the commit the commands were read from).
# TEA has no published container, and it cannot be installed on a bare Sherlock node: it needs
# bitsandbytes >= 0.48.2, whose only Linux build needs glibc 2.24 or newer, and Sherlock
# (CentOS 7) has glibc 2.17. So TEA is installed inside the official PyTorch image, into a
# virtual environment on scratch that only works inside that image. main.nf's teaConvert step
# runs in the same image on a GPU node. The image file is saved under the name Nextflow looks
# for, so the run does not pull it again.
# Writing the 3.7 GB image file needs memory: it crashed in a 16 GB job and worked in a 64 GB
# one (2026-12-04). If the file is missing, run `make tea-env` inside such a job, not on a login node.
TEA_ENV       ?= $(SCRATCH)/venvs/tea
TEA_COMMIT    := 8f95293
TEA_IMAGE_TAG := 2.8.0-cuda12.6-cudnn9-runtime
TEA_IMAGE     := $(SCRATCH)/apptainer-cache/docker.io-pytorch-pytorch-$(TEA_IMAGE_TAG).img
TEA_EXEC      := apptainer exec --bind $(SCRATCH) $(TEA_IMAGE)
tea-env:
	@test -n "$$SCRATCH" || { echo "run this on Sherlock"; exit 1; }
	@mkdir -p $(SCRATCH)/apptainer-cache/layers $(SCRATCH)/apptainer-tmp
	@test -s $(TEA_IMAGE) || APPTAINER_CACHEDIR=$(SCRATCH)/apptainer-cache/layers \
	  APPTAINER_TMPDIR=$(SCRATCH)/apptainer-tmp \
	  apptainer pull --name $(TEA_IMAGE) docker://pytorch/pytorch:$(TEA_IMAGE_TAG)
	$(TEA_EXEC) python -m venv --clear --system-site-packages $(TEA_ENV)
	$(TEA_EXEC) $(TEA_ENV)/bin/pip install --quiet \
	  https://github.com/PickyBinders/tea/archive/$(TEA_COMMIT).zip
	$(TEA_EXEC) $(TEA_ENV)/bin/tea_convert -h | head -3

test:
	$(PYTHON) $(MAKEFILE_DIR)/tests/test_score_hitlist.py
	$(PYTHON) $(MAKEFILE_DIR)/tests/test_scope40_curves.py
	$(PYTHON) $(MAKEFILE_DIR)/tests/test_scope40_merge_measured.py

lint:
	$(LINT_NF) lint $(MAKEFILE_DIR)/main.nf $(MAKEFILE_DIR)/nextflow.config

# 15,177 .ent files; the tarball's top folder is dropped so files land in 2-letter folders.
pdbstyle:
	@test -n "$$SCRATCH" || { echo "run this on Sherlock"; exit 1; }
	mkdir -p $(PDBSTYLE)
	curl -sfL $(PDBSTYLE_URL) | tar -xzf - --strip-components=1 -C $(PDBSTYLE)
	@n=$$(find $(PDBSTYLE) -name '*.ent' | wc -l); echo "$$n structures in $(PDBSTYLE)"; \
	 test "$$n" -eq 15177 || { echo "expected 15177"; exit 1; }

score-kmerseek:
	@test -n "$$SCRATCH" || { echo "run this on Sherlock"; exit 1; }
	bash $(MAKEFILE_DIR)/score_existing_kmerseek.sbatch
	n=$$(wc -l < $(OUTDIR)/kmerseek/tables.txt); \
	 cd $(MAKEFILE_DIR)/../.. && sbatch --array=0-$$((n - 1)) nextflow-runs/scope40-hitlists/score_existing_kmerseek.sbatch

# Per-query scores and precision-recall curves from the full hit lists (7 tools and each
# kmerseek 0.5.0 alphabet's best search at superfamily level): 30 small array tasks.
curves-sbatch:
	@test -n "$$SCRATCH" || { echo "run this on Sherlock"; exit 1; }
	mkdir -p $(OUTDIR)/curves/logs
	n=$$(wc -l < $(MAKEFILE_DIR)/curves/tasks.tsv); \
	 sbatch --array=1-$$n --export=ALL,HERE=$(MAKEFILE_DIR),OUT=$(OUTDIR) \
	   --output=$(OUTDIR)/curves/logs/%A_%a.log $(MAKEFILE_DIR)/curves/curves.sbatch

# The same job over curves/tasks_true_pairs.tsv (7 tools, and for kmerseek 0.5.0 every
# alphabet's best search at superfamily and at family level plus, for the hydrophobic-polar
# alphabets, the best search at each of the three next-best k: 55 tasks), also writing
# <name>.true_pairs.parquet: every true pair ranked above its query's first different-fold
# hit, for all 15,177 queries. Same resources as curves-sbatch: its largest input is also
# the largest here (dayhoff6.k6.c_max, 10.6 GB), and that run (array 55162554) peaked at
# 26 GB and 74 s per task.
true-pairs-sbatch:
	@test -n "$$SCRATCH" || { echo "run this on Sherlock"; exit 1; }
	mkdir -p $(OUTDIR)/curves/logs
	n=$$(wc -l < $(MAKEFILE_DIR)/curves/tasks_true_pairs.tsv); \
	 sbatch --array=1-$$n \
	   --export=ALL,HERE=$(MAKEFILE_DIR),OUT=$(OUTDIR),TASKS=$(MAKEFILE_DIR)/curves/tasks_true_pairs.tsv,EXTRA=--true-pairs-out \
	   --output=$(OUTDIR)/curves/logs/%A_%a.log $(MAKEFILE_DIR)/curves/curves.sbatch

# Relatives found against different-fold hits per query, and for kmerseek the reported
# E-value against that measured count (scope40_curves.py --fp-per-query --evalue-grid), over
# curves/tasks_fp_per_query.tsv: the 30 searches of curves-sbatch, protein20 k4 c_max, each
# kmerseek search ranked by region_ka_evalue and by region_run_evalue alone, and two searches
# ranked by seven other score columns. Files go to $(OUTDIR)/fp_per_query. Queries: the 5,713
# of the Foldseek paper's score file. Memory and time from array 55162554, which read the same
# largest table (dayhoff6.k6.c_max, 10.6 GB) and peaked at 26 GB and 74 s per task.
# FP_ARRAY picks tasks, for a pilot: make fp-per-query-sbatch FP_ARRAY=7,8,19
FP_ARRAY ?=
FP_EXTRA := --fp-per-query --only-new --queries $(MAKEFILE_DIR)/../../data/tea_scope40_rocx_files/foldseek.rocx
fp-per-query-sbatch:
	@test -n "$$SCRATCH" || { echo "run this on Sherlock"; exit 1; }
	mkdir -p $(OUTDIR)/fp_per_query/logs
	n=$$(wc -l < $(MAKEFILE_DIR)/curves/tasks_fp_per_query.tsv); \
	 HERE=$(MAKEFILE_DIR) OUT=$(OUTDIR) SUBDIR=fp_per_query EXTRA="$(FP_EXTRA)" \
	 TASKS=$(MAKEFILE_DIR)/curves/tasks_fp_per_query.tsv \
	 sbatch --array=$(if $(FP_ARRAY),$(FP_ARRAY),1-$$n) --mem=48G --time=30:00 --export=ALL \
	   --output=$(OUTDIR)/fp_per_query/logs/%A_%a.log $(MAKEFILE_DIR)/curves/curves.sbatch

# The same curves for the 31 kmerseek 0.6.0 pair tables. Files go to $(OUTDIR)/fp_per_query_v060.
# This target does not make the seven tools' curves. The collector
# (scripts/scope40_fp_per_query.py --version v060) needs them in the same folder, 38 names in
# all. Their hit lists did not change, so copy the files that fp-per-query-sbatch wrote:
#   cd $(OUTDIR) && for t in foldseek foldseek_tm 3di_sensitive 3di_exact tea_sensitive tea_exact mmseqs2; do \
#     cp -n fp_per_query/$$t.fp_per_query.tsv fp_per_query_v060/; done
FP_V060_TASKS := $(MAKEFILE_DIR)/curves/tasks_fp_per_query_v060.tsv
fp-per-query-v060-sbatch:
	@test -n "$$SCRATCH" || { echo "run this on Sherlock"; exit 1; }
	mkdir -p $(OUTDIR)/fp_per_query_v060/logs
	n=$$(wc -l < $(FP_V060_TASKS)); \
	 HERE=$(MAKEFILE_DIR) OUT=$(OUTDIR) SUBDIR=fp_per_query_v060 EXTRA="$(FP_EXTRA)" \
	 TASKS=$(FP_V060_TASKS) \
	 sbatch --array=$(if $(FP_ARRAY),$(FP_ARRAY),1-$$n) --mem=48G --time=30:00 --export=ALL \
	   --output=$(OUTDIR)/fp_per_query_v060/logs/%A_%a.log $(MAKEFILE_DIR)/curves/curves.sbatch

# The 38 lists again with a different-superfamily hit counted as false.
FP_SF_TASKS := $(MAKEFILE_DIR)/curves/tasks_fp_per_query_v060_sf_rule.tsv
FP_EXTRA_SF := $(FP_EXTRA) --fp-rule different-superfamily
fp-per-query-v060-sf-rule-sbatch:
	@test -n "$$SCRATCH" || { echo "run this on Sherlock"; exit 1; }
	mkdir -p $(OUTDIR)/fp_per_query_v060_sf_rule/logs
	n=$$(wc -l < $(FP_SF_TASKS)); \
	 HERE=$(MAKEFILE_DIR) OUT=$(OUTDIR) SUBDIR=fp_per_query_v060_sf_rule EXTRA="$(FP_EXTRA_SF)" \
	 TASKS=$(FP_SF_TASKS) \
	 sbatch --array=$(if $(FP_ARRAY),$(FP_ARRAY),1-$$n) --mem=48G --time=30:00 --export=ALL \
	   --output=$(OUTDIR)/fp_per_query_v060_sf_rule/logs/%A_%a.log $(MAKEFILE_DIR)/curves/curves.sbatch

# The draft's eight kmerseek searches merged into one list, by reported E-value and by
# measured different-fold hits per query (bin/scope40_merge_measured.py): one job, files in
# $(OUTDIR)/merged_measured.
V050_PAIRS ?= $(SCOPE_DIR)/results-scope40-alphabet-ksize-v050/pairs
merge-measured-sbatch:
	@test -n "$$SCRATCH" || { echo "run this on Sherlock"; exit 1; }
	mkdir -p $(OUTDIR)/merged_measured
	HERE=$(MAKEFILE_DIR) OUT=$(OUTDIR) PAIRS=$(V050_PAIRS) sbatch --export=ALL \
	  --output=$(OUTDIR)/merged_measured/%j.log $(MAKEFILE_DIR)/curves/merge_measured.sbatch

run-sbatch:
	@test -n "$$SCRATCH" || { echo "run this on Sherlock"; exit 1; }
	@test -d $(PDBSTYLE) || { echo "no $(PDBSTYLE): make pdbstyle first"; exit 1; }
	@case '$(NF_ARGS)' in *--tools*tea_*) need_tea=1 ;; *--tools*) need_tea=0 ;; *) need_tea=1 ;; esac; \
	 if [ $$need_tea = 1 ] && [ ! -e $(TEA_ENV)/bin/tea_convert ]; then \
	   echo "no $(TEA_ENV)/bin/tea_convert: make tea-env first, or pass NF_ARGS='--tools ...' without the tea tools"; exit 1; fi
	@if squeue -u $$USER -h -o '%j' 2>/dev/null | grep -qx '$(HEAD_JOBNAME)'; then \
	   echo "$(HEAD_JOBNAME) is already queued or running; make watch, or make stop"; exit 1; fi
	mkdir -p $(LAUNCH_DIR)
	cd $(LAUNCH_DIR) && HEAD_ACCOUNT=$(HEAD_ACCOUNT) HEAD_PARTITION=$(HEAD_PARTITION) \
	  HEAD_QOS=$(HEAD_QOS) HEAD_TIME=$(HEAD_TIME) HEAD_CPUS=$(HEAD_CPUS) HEAD_MEM=$(HEAD_MEM) \
	  HEAD_SESSION=$(HEAD_SESSION) HEAD_JOBNAME=$(HEAD_JOBNAME) \
	  HEAD_HINT_WATCH="make watch" HEAD_HINT_STOP="make stop" \
	  $(MAKEFILE_DIR)/tools/nf-head $(NF_RUN)

watch:
	@jid=$$(squeue -u $$USER -h -n $(HEAD_JOBNAME) -o "%i %T" | awk '$$2=="RUNNING"{print $$1; exit}'); \
	 test -n "$$jid" || { echo "no running driver named $(HEAD_JOBNAME)"; exit 1; }; \
	 exec srun --jobid=$$jid --overlap --pty tmux -S /tmp/nf-head-$$jid attach -r -t $(HEAD_SESSION)

stop:
	@jid=$$(squeue -u $$USER -h -n $(HEAD_JOBNAME) -o "%i" | head -1); \
	 test -n "$$jid" || { echo "no driver named $(HEAD_JOBNAME)"; exit 0; }; \
	 scancel --signal=TERM --batch $$jid && echo "asked driver $$jid to stop"
