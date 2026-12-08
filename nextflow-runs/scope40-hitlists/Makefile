# SCOPe40 all-against-all with kept hit lists, for the leaderboard's SCOPe40 page.
#
#   make test                 score_hitlist.py against Foldseek's bench.noselfhit.awk, reverse_fasta.py,
#                             and the control task list against its recipe (laptop is fine)
#   make lint                 nextflow lint, no run
#   make pdbstyle             on Sherlock: fetch the SCOPe 2.08 40% domain structures (login node)
#   make score-kmerseek       on Sherlock: list and score the existing kmerseek pair tables
#   make curves-sbatch        on Sherlock: per-query scores and precision-recall curves (30 tasks)
#   make true-pairs-sbatch    on Sherlock: the same plus each search's list of true pairs (55 tasks)
#   make ploop-counts-sbatch  on Sherlock: running counts of true and different-fold hits for
#                             the P-loop queries (superfamily c.37.1), 62 tasks
#   make run-sbatch           on Sherlock: the searches, head job in tmux on a compute node
#                             (NF_ARGS="--reverse true" adds the reversed queries)
#   make true-pairs-sbatch    on Sherlock: the true pairs each search finds
#   make true-pairs-controls-sbatch   the same for kmerseek 0.5.0 with shuffled and reversed queries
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

.PHONY: test lint pdbstyle tea-env score-kmerseek curves-sbatch true-pairs-sbatch \
        tasks-true-pairs-controls true-pairs-controls-sbatch ploop-counts-sbatch ploop-counts-hp-k20-30-sbatch run-sbatch watch stop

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
	$(PYTHON) $(MAKEFILE_DIR)/tests/test_reverse_fasta.py
	@$(CONTROL_TASKS_CMD) | diff - $(MAKEFILE_DIR)/curves/tasks_true_pairs_controls.tsv \
	  && echo "curves/tasks_true_pairs_controls.tsv matches its recipe" \
	  || { echo "curves/tasks_true_pairs_controls.tsv is stale: make tasks-true-pairs-controls"; exit 1; }
	$(PYTHON) $(MAKEFILE_DIR)/tests/test_score_hitlist.py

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

# Chance controls for the 48 kmerseek 0.5.0 searches of curves/tasks_true_pairs.tsv: the same
# searches with shuffled queries (dipeptide counts kept, k = 2, seed 1) and with reversed
# queries, each against the real targets. Those runs write pair tables with the same file
# names as the real run, in a folder of their own:
#   $(KMERSEEK_V050)-shuffled-k2-seed1/pairs/
#   $(KMERSEEK_V050)-reversed/pairs/
# curves/tasks_true_pairs_controls.tsv is made from tasks_true_pairs.tsv by
# `make tasks-true-pairs-controls`, never by hand: its 48 kmerseek rows twice (shuffled
# first, then reversed), with the folder swapped and the name changed from
# kmerseek.<alphabet>.k<k>.<setting> to kmerseek_shuffled.<same> or kmerseek_reversed.<same>.
# The query set is in the part before the first dot, where
# scripts/scope40_kmerseek050_only_pairs.py already looks for kmerseek_shuffled. `make test`
# fails if the committed list differs from what this recipe writes.
KMERSEEK_V050 := /scratch/users/olgabot/scope/results-scope40-alphabet-ksize-v050
CONTROL_TASKS ?= $(MAKEFILE_DIR)/curves/tasks_true_pairs_controls.tsv
CONTROLS_OUT  ?= $(OUTDIR)/curves-controls
define CONTROL_TASKS_CMD
for c in shuffled:-shuffled-k2-seed1 reversed:-reversed; do \
  awk -F'\t' -v OFS='\t' -v q="$${c%%:*}" -v real="$(KMERSEEK_V050)/pairs/" \
      -v control="$(KMERSEEK_V050)$${c##*:}/pairs/" \
    '$$1 ~ /^kmerseek\./ { \
       if (index($$2, real) != 1) { print "not under " real ": " $$2 > "/dev/stderr"; exit 1 } \
       sub(/^kmerseek/, "kmerseek_" q, $$1); $$2 = control substr($$2, length(real) + 1); print }' \
    $(MAKEFILE_DIR)/curves/tasks_true_pairs.tsv || exit 1; \
done
endef

tasks-true-pairs-controls:
	@$(CONTROL_TASKS_CMD) > $(MAKEFILE_DIR)/curves/tasks_true_pairs_controls.tsv
	@n=$$(wc -l < $(MAKEFILE_DIR)/curves/tasks_true_pairs_controls.tsv); \
	 k=$$(grep -c '^kmerseek\.' $(MAKEFILE_DIR)/curves/tasks_true_pairs.tsv); \
	 echo "$$n control tasks from $$k kmerseek searches"; test "$$n" -eq $$((2 * k))

# The true-pairs job over that list: <name>.true_pairs.parquet for each control search, into
# $(CONTROLS_OUT), a folder of its own, because scripts/scope40_roc_curves.py reads every
# file in $(OUTDIR)/curves and stops at a name it does not know. Nothing is submitted while
# any input pair table is missing or empty; the missing ones are listed. A table that exists
# but is still being written is not caught, so launch only after both control runs have ended.
# Same 96 G, 8 CPUs and 2 h as true-pairs-sbatch. That ask is sized from array 55162554
# (peak 26 GB and 74 s on the largest table, dayhoff6.k6.c_max, 10.6 GB). A control search
# is the same search with the same number of queries of the same lengths, and queries with
# no real relatives should give the same number of pair rows or fewer, so the ask is not
# raised. The sizes of the control tables are printed before submitting: if one is far
# above 10.6 GB, cancel the array and raise the memory.
true-pairs-controls-sbatch:
	@test -n "$$SCRATCH" || { echo "run this on Sherlock"; exit 1; }
	@test -s $(CONTROL_TASKS) || { echo "no $(CONTROL_TASKS): make tasks-true-pairs-controls"; exit 1; }
	@total=$$(wc -l < $(CONTROL_TASKS) | tr -d ' '); \
	 missing=$$(cut -f2 $(CONTROL_TASKS) | while read -r f; do [ -s "$$f" ] || echo "  $$f"; done); \
	 if [ -n "$$missing" ]; then \
	   echo "not submitted: $$(printf '%s\n' "$$missing" | wc -l | tr -d ' ') of $$total input pair tables are missing or empty:"; \
	   echo "$$missing"; \
	   echo "wait for the shuffled-query and reversed-query kmerseek 0.5.0 runs to finish, then run this again"; \
	   exit 1; fi
	@echo "largest input pair tables:"; cut -f2 $(CONTROL_TASKS) | xargs ls -lS | head -3 | awk '{printf "  %.1f GB  %s\n", $$5 / 1e9, $$NF}'
	mkdir -p $(CONTROLS_OUT)/logs
	n=$$(wc -l < $(CONTROL_TASKS) | tr -d ' '); \
	 sbatch --array=1-$$n \
	   --export=ALL,HERE=$(MAKEFILE_DIR),OUT=$(OUTDIR),CURVES_OUT=$(CONTROLS_OUT),TASKS=$(CONTROL_TASKS),EXTRA=--true-pairs-out \
	   --output=$(CONTROLS_OUT)/logs/%A_%a.log $(MAKEFILE_DIR)/curves/curves.sbatch

# The same job over curves/tasks_ploop_counts.tsv, keeping only the hits whose query is in
# one superfamily (QUERY_SF, default c.37.1, the P-loop NTP hydrolases: 344 domains) and
# writing only <name>.<QUERY_SF>.counts.tsv: how many true and different-fold hits the pooled,
# score-sorted list has passed, every 100 hits. scripts/scope40_ploop_equal_false_hits.py
# reads these on the laptop. 62 tasks: the 30 of curves/tasks.tsv, and the 32 kmerseek 0.4.0
# pair tables listed by score_existing_kmerseek.sbatch (16 searches, each with the real
# queries, kmerseek040.<setting>, and with dipeptide-shuffled queries,
# kmerseek040_shuffled.<setting>; same columns as the 0.5.0 tables, ranked by region_evalue).
# Same resources as curves-sbatch (8 CPUs, 96 G, 2 h): the largest input is the same file
# (0.5.0 dayhoff6.k6.c_max, 10.6 GB; the largest 0.4.0 table is 8.6 GB), and this job keeps
# 344 of 15,177 queries as it reads, where that run (array 55162554) loaded every row and
# peaked at 26 GB and 74 s per task.
QUERY_SF ?= c.37.1
# PLOOP_TASKS: the searches to count. ploop-counts-hp-k20-30-sbatch counts the hydrophobic-polar
# alphabets at k = 20 to 30 (even), setting c2, from the kmerseek 0.5.0 hit lists already on
# Sherlock (hp_lehninger_hpc3 stops at k 28: its k_max is 29), and the one shuffled-query
# search that exists at these k (hp_kyte_doolittle2 k 20).
PLOOP_TASKS ?= $(MAKEFILE_DIR)/curves/tasks_ploop_counts.tsv
ploop-counts-hp-k20-30-sbatch:
	$(MAKE) ploop-counts-sbatch PLOOP_TASKS=$(MAKEFILE_DIR)/curves/tasks_ploop_counts_hp_k20_30.tsv

ploop-counts-sbatch:
	@test -n "$$SCRATCH" || { echo "run this on Sherlock"; exit 1; }
	mkdir -p $(OUTDIR)/curves/logs
	n=$$(wc -l < $(PLOOP_TASKS)); \
	 sbatch --array=1-$$n \
	   --export=ALL,HERE=$(MAKEFILE_DIR),OUT=$(OUTDIR),TASKS=$(PLOOP_TASKS),QUERY_SF=$(QUERY_SF) \
	   --output=$(OUTDIR)/curves/logs/%A_%a.log $(MAKEFILE_DIR)/curves/curves.sbatch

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
