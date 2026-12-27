# SCOPe40 all-vs-all with kmerseek 0.4.0: 19 alphabets x their k_min..k_max (notebook 274)
# x six settings (exact, and extension at C = c_min, 1.1 c_min, c_opt, c_max, 2), scored by
# every output column as family, superfamily and fold sensitivity AUC.
#
#   make settings             rewrite assets/settings_per_alphabet.tsv from its sources
#   make plan                 print the pairs and searches, submit nothing
#   make measure-resources    write <launch dir>/resources_measured.tsv from every trace here
#   make stub                 wiring check, no data, no container
#   make run-sbatch           on Sherlock: the whole run, head job in tmux on a compute node
#   make watch / make stop    attach to the live table / stop the run cleanly
#   make run-below-kmin-sbatch  on Sherlock: the 162 searches at k_min-1 and k_min-2, with
#                               identity bands (notebook 277 follow-up)
#   make run-best-k-identity-sbatch  next: identity bands for each alphabet's best k and the
#                               HP k-sizes, four settings (~150 searches), same launch dir
#   make run-identity-sbatch    then every search again with identity bands, same launch dir
#   make watch-below-kmin / make stop-below-kmin
#   make run-shuffled-sbatch    chance control: the run-best-k-identity searches with each query
#                               shuffled (dipeptide counts kept), against the real database
#   make watch-shuffled / make stop-shuffled
#   make run-combine-sbatch     8 alphabets' best searches, then best of N, rank fusion and the
#                               union upper limit over them; run-combine-shuffled-sbatch: the
#                               same on shuffled queries (chance)
#   make run-combine-lowk-sbatch   the same with the eight best searches on FoldSeek's scale
#                               (below k_min), each query's hits cut at its first different-class
#                               hit; run-combine-lowk-shuffled-sbatch: on shuffled queries
#   make run-v050-all-sbatch    kmerseek 0.5.0: every search of the settings table, hit lists kept
#   make run-v050-controls-shuffled-sbatch   chance controls for 0.5.0: the 48 searches of
#   make run-v050-controls-reversed-sbatch   assets/v050_control_searches.txt with each query
#                               shuffled (dipeptide counts kept), or written backwards, against
#                               the real indexes of run-v050-all-sbatch; both can run at once
#   make watch-v050-controls-shuffled / stop-v050-controls-shuffled
#   make watch-v050-controls-reversed / stop-v050-controls-reversed
#   make run-v060-all-sbatch    kmerseek 0.6.0-rc1: every search of the settings table, hit lists
#   make run-v061-all-sbatch    the same with kmerseek 0.6.1, in results-scope40-alphabet-ksize-v061
#                               kept, Pr(same) counted by region-length-scaled
#   make run-v060-controls-shuffled-sbatch / run-v060-controls-reversed-sbatch   the 48 chance
#                               controls of v050, on run-v060-all-sbatch's indexes
#   make watch-v060-all / stop-v060-all, and watch-/stop-v060-controls-shuffled|reversed
SHELL := /bin/bash
MAKEFILE_DIR := $(abspath $(dir $(firstword $(MAKEFILE_LIST))))
REPO_DIR     := $(abspath $(MAKEFILE_DIR)/../..)

MAC_PYTHON := /Users/olga/anaconda3/envs/2025-kmerseek-analysis/bin/python3
PYTHON ?= $(if $(wildcard $(MAC_PYTHON)),$(MAC_PYTHON),python3)
MAC_NEXTFLOW := /Users/olga/anaconda3/envs/nf-core-v2/bin/nextflow
ifneq ($(wildcard $(MAC_NEXTFLOW)),)
NEXTFLOW ?= NXF_JAVA_HOME=/Users/olga/anaconda3/envs/nf-core-v2/lib/jvm $(MAC_NEXTFLOW)
PROFILE  ?= standard
else
NEXTFLOW ?= nextflow
PROFILE  ?= sherlock
endif

SCRATCH_DIR ?= $(if $(SCRATCH),$(SCRATCH),$(HOME)/data)
SCOPE_DIR   ?= $(SCRATCH_DIR)/scope
FASTA       ?= $(SCOPE_DIR)/astral-scopedom-seqres-gd-sel-gs-bib-40-2.08.fa
FASTA_URL   := https://scop.berkeley.edu/downloads/scopeseq-2.08/astral-scopedom-seqres-gd-sel-gs-bib-40-2.08.fa
# sha256 of the copy every earlier SCOPe40 notebook used (~/data/scope on the laptop).
FASTA_SHA256 := e6d3213b38225f617966686809fa5531f0de6a7d00d01692477476a1493ab037
OUTDIR      ?= $(SCOPE_DIR)/results-scope40-alphabet-ksize-v040
LAUNCH_DIR  ?= $(MAKEFILE_DIR)/runs/main
NF_ARGS     ?=

HEAD_ACCOUNT   ?= ayeletv
HEAD_PARTITION ?= hns
HEAD_QOS       ?= normal
HEAD_CPUS      ?= 2
HEAD_MEM       ?= 8G
HEAD_XMX       ?= 6g
HEAD_TIME      ?= 2-00:00:00
HEAD_SESSION   ?= scope40v040
HEAD_JOBNAME   ?= nfdrv-scope40-v040
export NXF_OPTS := -Xms1g -Xmx$(HEAD_XMX)

# -resume, single dash. Never piped through tee: the live task table is the point.
# The first asks the launch uses, measured from every trace. Written into the launch
# directory, not over the committed assets/resources_measured.tsv: on 2026-10-03 the
# rewritten copy in the Sherlock clone blocked `git pull`.
MEASURED    = $(LAUNCH_DIR)/resources_measured.tsv
RESOURCE_PREP ?= measure-resources
# Where measure-resources looks for earlier runs' traces, as well as in this clone's own runs
# folder. A second clone of the repo has few runs of its own: point this at the runs folder of
# the clone that did the earlier runs. If it is set and holds no trace, measure-resources stops.
TRACE_RUNS  ?= $(MAKEFILE_DIR)/runs
NF_RUN = $(NEXTFLOW) run $(MAKEFILE_DIR)/main.nf -profile $(PROFILE) -resume \
         --fasta $(FASTA) --outdir $(OUTDIR) --resources_measured $(MEASURED) $(NF_ARGS)

.PHONY: help settings plan fasta measure-resources stub run run-sbatch watch stop \
        run-below-kmin-sbatch run-best-k-identity-sbatch run-identity-sbatch \
        watch-below-kmin stop-below-kmin run-shuffled-sbatch watch-shuffled stop-shuffled \
        run-combine-sbatch run-combine-shuffled-sbatch watch-combine watch-combine-shuffled \
        run-combine-lowk-sbatch run-combine-lowk-shuffled-sbatch watch-combine-lowk watch-combine-lowk-shuffled \
        v050-control-searches-listed \
        run-v050-controls-shuffled-sbatch watch-v050-controls-shuffled stop-v050-controls-shuffled \
        run-v050-controls-reversed-sbatch watch-v050-controls-reversed stop-v050-controls-reversed \
        run-v060-all-sbatch watch-v060-all stop-v060-all \
        run-v060-controls-shuffled-sbatch watch-v060-controls-shuffled stop-v060-controls-shuffled \
        run-v060-controls-reversed-sbatch watch-v060-controls-reversed stop-v060-controls-reversed \
        run-v061-all-sbatch watch-v061-all stop-v061-all \
        run-v061-controls-shuffled-sbatch watch-v061-controls-shuffled stop-v061-controls-shuffled

# ---- follow-up of notebook 277: k below k_min, and every search split by identity --------
# The 16 alphabets whose best family or superfamily AUC (region_evalue; jaccard for exact)
# was at their lowest k in the 2026-10-10 run. Not funcgroups8, gbmr4 or hp_pbotc_1st_ed2:
# their best k was above k_min.
BELOW_KMIN_ALPHABETS := dayhoff6,gbmr7,hp_kyte_doolittle2,hp_lehninger2,hp_lehninger_c_nonpolar2,hp_lehninger_hpc3,hp_thomas_dill2,hp_thomas_dill_no_c2,hsdm17,mmseqs12,polarity4,protein20,sdm12,uniprot18,wass14,wwmj5
BELOW_OUTDIR  ?= $(SCOPE_DIR)/results-scope40-alphabet-ksize-v040-below-kmin
BELOW_LAUNCH  ?= $(MAKEFILE_DIR)/runs/below-kmin
BELOW_JOBNAME := nfdrv-scope40-lowk
# Two k-sizes under k_min, none under 15 bits per k-mer; indexes from the first run's
# folder, so the 229 already built are not built again.
BELOW_ARGS = --k_below 2 --k_below_alphabets $(BELOW_KMIN_ALPHABETS) --min_seed_bits 15 \
             --pair_identity $(MAKEFILE_DIR)/assets/scope40_pair_identity.tsv.gz \
             --index_dir $(OUTDIR)/indexes
BELOW_VARS = OUTDIR=$(BELOW_OUTDIR) LAUNCH_DIR=$(BELOW_LAUNCH) HEAD_JOBNAME=$(BELOW_JOBNAME) \
             HEAD_SESSION=scope40lowk

run-below-kmin-sbatch:
	$(MAKE) run-sbatch $(BELOW_VARS) NF_ARGS="$(BELOW_ARGS) --only_below_kmin true"

# Each alphabet's best family and superfamily k, and every HP alphabet at k_min to k_min + 2:
# the output of scripts/scope40_best_k_pairs.py on the first run's table. With exact, c_opt,
# c_max and C = 2 only: c_min and 1.1 x c_min ranked worst in notebook 277.
BEST_K_PAIRS := dayhoff6:8,dayhoff6:9,funcgroups8:8,funcgroups8:9,gbmr4:14,gbmr4:15,gbmr7:13,hp_kyte_doolittle2:19,hp_kyte_doolittle2:20,hp_kyte_doolittle2:21,hp_lehninger2:17,hp_lehninger2:18,hp_lehninger2:19,hp_lehninger_c_nonpolar2:17,hp_lehninger_c_nonpolar2:18,hp_lehninger_c_nonpolar2:19,hp_lehninger_hpc3:17,hp_lehninger_hpc3:18,hp_lehninger_hpc3:19,hp_pbotc_1st_ed2:17,hp_pbotc_1st_ed2:18,hp_pbotc_1st_ed2:19,hp_thomas_dill2:18,hp_thomas_dill2:19,hp_thomas_dill2:20,hp_thomas_dill_no_c2:18,hp_thomas_dill_no_c2:19,hp_thomas_dill_no_c2:20,hsdm17:5,hsdm17:6,mmseqs12:6,polarity4:11,polarity4:12,protein20:5,sdm12:7,uniprot18:5,wass14:5,wwmj5:9
BEST_K_SETTINGS := exact,c_opt,c_max,c2

run-best-k-identity-sbatch:
	$(MAKE) run-sbatch $(BELOW_VARS) NF_ARGS="$(BELOW_ARGS) --pairs $(BEST_K_PAIRS) --settings_only $(BEST_K_SETTINGS)"

run-identity-sbatch:
	$(MAKE) run-sbatch $(BELOW_VARS) HEAD_TIME=4-00:00:00 NF_ARGS="$(BELOW_ARGS)"

# ---- chance control: shuffled queries ------------------------------------------------------
# Same pairs and settings as run-best-k-identity-sbatch. SHUFFLE_K=1 keeps residue counts only.
SHUFFLE_K    ?= 2
SHUFFLE_SEED ?= 1
SHUF_VARS = OUTDIR=$(SCOPE_DIR)/results-scope40-alphabet-ksize-v040-shuffled-k$(SHUFFLE_K)-seed$(SHUFFLE_SEED) \
            LAUNCH_DIR=$(MAKEFILE_DIR)/runs/shuffled-k$(SHUFFLE_K)-seed$(SHUFFLE_SEED) \
            HEAD_JOBNAME=nfdrv-scope40-shuf HEAD_SESSION=scope40shuf

run-shuffled-sbatch:
	$(MAKE) run-sbatch $(SHUF_VARS) NF_ARGS="$(BELOW_ARGS) --pairs $(BEST_K_PAIRS) --settings_only $(BEST_K_SETTINGS) \
	  --shuffle_queries true --shuffle_k $(SHUFFLE_K) --shuffle_seed $(SHUFFLE_SEED)"

watch-shuffled:
	$(MAKE) watch $(SHUF_VARS)

stop-shuffled:
	$(MAKE) stop $(SHUF_VARS)

# ---- combining alphabets ---------------------------------------------------------------------
# Each alphabet's best family AUC on FoldSeek's scale (notebook 277 section 7, step 2): the seven
# best alphabets and the best hydrophobic-polar one. The combined scores are in
# scope40_v040_combined_auc.tsv; run the shuffled version for the false positives combining adds.
COMBINE_SEARCHES := hsdm17:5:c_max,mmseqs12:6:c_max,dayhoff6:8:c_max,sdm12:7:c_max,protein20:5:c_max,uniprot18:5:c_max,wwmj5:9:c_max,hp_thomas_dill2:18:c2
COMBINE_ARGS = --searches $(COMBINE_SEARCHES) --combine true \
               --pair_identity $(MAKEFILE_DIR)/assets/scope40_pair_identity.tsv.gz --index_dir $(OUTDIR)/indexes
COMB_VARS = OUTDIR=$(SCOPE_DIR)/results-scope40-alphabet-ksize-v040-combine \
            LAUNCH_DIR=$(MAKEFILE_DIR)/runs/combine HEAD_JOBNAME=nfdrv-scope40-comb HEAD_SESSION=scope40comb
COMB_SHUF_VARS = OUTDIR=$(SCOPE_DIR)/results-scope40-alphabet-ksize-v040-combine-shuffled-k$(SHUFFLE_K)-seed$(SHUFFLE_SEED) \
            LAUNCH_DIR=$(MAKEFILE_DIR)/runs/combine-shuffled-k$(SHUFFLE_K)-seed$(SHUFFLE_SEED) \
            HEAD_JOBNAME=nfdrv-scope40-combshuf HEAD_SESSION=scope40combshuf

run-combine-sbatch:
	$(MAKE) run-sbatch $(COMB_VARS) NF_ARGS="$(COMBINE_ARGS)"

run-combine-shuffled-sbatch:
	$(MAKE) run-sbatch $(COMB_SHUF_VARS) NF_ARGS="$(COMBINE_ARGS) --shuffle_queries true \
	  --shuffle_k $(SHUFFLE_K) --shuffle_seed $(SHUFFLE_SEED)"

# The same test with each alphabet's best search on FoldSeek's scale, which is below k_min for
# all of them (notebook 277 sections 6-7): the seven best alphabets and the best HP one. These
# report 22 to 132 million pairs each, so the combining step cuts each query's hits at its first
# different-class hit (combine_truncate) and asks for 128 GB.
COMBINE_LOWK_SEARCHES := hsdm17:4:c_max,sdm12:5:c_max,mmseqs12:5:c_max,protein20:4:c_max,dayhoff6:6:c_max,uniprot18:4:c_max,wass14:4:c_max,hp_thomas_dill2:16:c2
COMBINE_LOWK_ARGS = --k_below 2 --k_below_alphabets $(BELOW_KMIN_ALPHABETS) --min_seed_bits 15 \
                    --searches $(COMBINE_LOWK_SEARCHES) --combine true --combine_truncate true \
                    --combine_memory '128 GB' \
                    --pair_identity $(MAKEFILE_DIR)/assets/scope40_pair_identity.tsv.gz --index_dir $(OUTDIR)/indexes
COMB_LOWK_VARS = OUTDIR=$(SCOPE_DIR)/results-scope40-alphabet-ksize-v040-combine-lowk \
            LAUNCH_DIR=$(MAKEFILE_DIR)/runs/combine-lowk HEAD_JOBNAME=nfdrv-scope40-comblowk HEAD_SESSION=scope40comblowk
COMB_LOWK_SHUF_VARS = OUTDIR=$(SCOPE_DIR)/results-scope40-alphabet-ksize-v040-combine-lowk-shuffled-k$(SHUFFLE_K)-seed$(SHUFFLE_SEED) \
            LAUNCH_DIR=$(MAKEFILE_DIR)/runs/combine-lowk-shuffled-k$(SHUFFLE_K)-seed$(SHUFFLE_SEED) \
            HEAD_JOBNAME=nfdrv-scope40-comblowkshuf HEAD_SESSION=scope40comblowkshuf

run-combine-lowk-sbatch:
	$(MAKE) run-sbatch $(COMB_LOWK_VARS) NF_ARGS="$(COMBINE_LOWK_ARGS)"

run-combine-lowk-shuffled-sbatch:
	$(MAKE) run-sbatch $(COMB_LOWK_SHUF_VARS) NF_ARGS="$(COMBINE_LOWK_ARGS) --shuffle_queries true \
	  --shuffle_k $(SHUFFLE_K) --shuffle_seed $(SHUFFLE_SEED)"

watch-combine-lowk:
	$(MAKE) watch $(COMB_LOWK_VARS)

watch-combine-lowk-shuffled:
	$(MAKE) watch $(COMB_LOWK_SHUF_VARS)

watch-combine:
	$(MAKE) watch $(COMB_VARS)

watch-combine-shuffled:
	$(MAKE) watch $(COMB_SHUF_VARS)

watch-below-kmin:
	$(MAKE) watch $(BELOW_VARS)

stop-below-kmin:
	$(MAKE) stop $(BELOW_VARS)

# ---- kmerseek 0.5.0 rerun, in stages ---------------------------------------------------------
# The same searches as the 0.4.0 runs above with the 0.5.0 image, written to their own folders
# (results-scope40-alphabet-ksize-v050-*), so no 0.4.0 result is overwritten. 0.5.0 changed the
# index format, so every index is built again, in each stage's own folder: an index stores a
# fit only for the penalties of the searches it was built for.
#   stage 1  three of the eight combined searches, the three with the smallest 0.4.0 asks
#   stage 2  all eight, combined, with real and with shuffled queries
V050_IMAGE := docker.io/olgabot/kmerseek:0.5.0
# Every 0.5.0 search keeps its full hit list: <outdir>/pairs/<alphabet>.k<k>.<setting>.pairs.parquet,
# one row per query-target pair kmerseek reported, with every score column. The 0.4.0 runs kept
# only the scores, so a precision-recall curve or a class-level curve could not be drawn later.
# Size, from the 0.4.0 pair counts (9.0 billion pairs over 1,048 searches, 217 of them holding
# 89%): about 1 TB for the all-alphabets run. Not measured; check the first large search.
V050_KEEP_HITS := --publish_pairs true
V050_ARGS   = --kmerseek_image $(V050_IMAGE) --kmerseek_exact_flags true --results_tag v050 $(V050_KEEP_HITS) \
              --k_below 2 --k_below_alphabets $(BELOW_KMIN_ALPHABETS) --min_seed_bits 15 \
              --pair_identity $(MAKEFILE_DIR)/assets/scope40_pair_identity.tsv.gz
V050_STAGE1_SEARCHES := protein20:4:c_max,mmseqs12:5:c_max,hp_thomas_dill2:16:c2
V050_STAGE1_VARS = OUTDIR=$(SCOPE_DIR)/results-scope40-alphabet-ksize-v050-stage1 \
            LAUNCH_DIR=$(MAKEFILE_DIR)/runs/v050-stage1 HEAD_JOBNAME=nfdrv-scope40-v050-s1 HEAD_SESSION=scope40v050s1
V050_COMB_OUTDIR := $(SCOPE_DIR)/results-scope40-alphabet-ksize-v050-combine-lowk
V050_COMB_ARGS = $(V050_ARGS) --searches $(COMBINE_LOWK_SEARCHES) --combine true --combine_truncate true \
            --combine_memory '128 GB' --index_dir $(V050_COMB_OUTDIR)/indexes
V050_COMB_VARS = OUTDIR=$(V050_COMB_OUTDIR) \
            LAUNCH_DIR=$(MAKEFILE_DIR)/runs/v050-combine-lowk HEAD_JOBNAME=nfdrv-scope40-v050-comb HEAD_SESSION=scope40v050comb
V050_COMB_SHUF_VARS = OUTDIR=$(V050_COMB_OUTDIR)-shuffled-k$(SHUFFLE_K)-seed$(SHUFFLE_SEED) \
            LAUNCH_DIR=$(MAKEFILE_DIR)/runs/v050-combine-lowk-shuffled-k$(SHUFFLE_K)-seed$(SHUFFLE_SEED) \
            HEAD_JOBNAME=nfdrv-scope40-v050-combshuf HEAD_SESSION=scope40v050combshuf

# Every search of the settings table (23 alphabets), with identity bands: the 0.5.0 counterpart
# of run-identity-sbatch. k below k_min for the same 16 alphabets as the 0.4.0 run, plus the
# four alphabets 0.5.0 added, whose best k is not known yet.
V050_NEW_ALPHABETS := massspec18,aro_hyd_arg_chg_pol5,aro_hyd_chg_pol4,hp_pbotc_1st_ed_hpc3
V050_ALL_ARGS = --kmerseek_image $(V050_IMAGE) --kmerseek_exact_flags true --results_tag v050 $(V050_KEEP_HITS) \
            --k_below 2 --k_below_alphabets $(BELOW_KMIN_ALPHABETS),$(V050_NEW_ALPHABETS) --min_seed_bits 15 \
            --pair_identity $(MAKEFILE_DIR)/assets/scope40_pair_identity.tsv.gz
V050_ALL_VARS = OUTDIR=$(SCOPE_DIR)/results-scope40-alphabet-ksize-v050 \
            LAUNCH_DIR=$(MAKEFILE_DIR)/runs/v050-all HEAD_JOBNAME=nfdrv-scope40-v050 HEAD_SESSION=scope40v050 \
            HEAD_TIME=4-00:00:00

run-v050-all-sbatch:
	$(MAKE) run-sbatch $(V050_ALL_VARS) NF_ARGS="$(V050_ALL_ARGS)"

watch-v050-all:
	$(MAKE) watch $(V050_ALL_VARS)

stop-v050-all:
	$(MAKE) stop $(V050_ALL_VARS)

# ---- kmerseek 0.5.0 chance controls: shuffled and reversed queries -----------------------------
# How many hits a 0.5.0 search reports for queries that are not real proteins, for the 48
# searches whose true pairs are listed against FoldSeek, TEA and MMseqs2
# (assets/v050_control_searches.txt, one alphabet:k:setting per line). Two query sets, each in
# its own results folder with its own head job:
#   shuffled  each query shuffled on its own, dipeptide counts kept (SHUFFLE_K 2, SHUFFLE_SEED 1)
#   reversed  each query written backwards (bin/reverse_fasta.py)
# Targets are the real sequences: both read the indexes run-v050-all-sbatch built and build
# none (all 47 were there with their calibrated.C<penalty> files on 2026-12-08). A search whose
# penalty has no calibrated.C<penalty> file in its index fails and is listed as `failed`; it
# does not run without a fit.
# Same image and flags as run-v050-all-sbatch, so each search keeps its hit list in
# <outdir>/pairs/. The k_below flags stay: 27 of the 48 searches are below their alphabet's
# k_min, and without them --searches stops on those.
V050_CTRL_LIST := $(MAKEFILE_DIR)/assets/v050_control_searches.txt
V050_CTRL_SEARCHES := $(shell grep -E '^[a-z0-9_]+:[0-9]+:[a-z0-9_.]+$$' $(V050_CTRL_LIST) 2>/dev/null | paste -sd, -)
V050_CTRL_ARGS = $(V050_ALL_ARGS) --index_dir $(SCOPE_DIR)/results-scope40-alphabet-ksize-v050/indexes \
            --searches $(V050_CTRL_SEARCHES)
V050_CTRL_SHUF_VARS = OUTDIR=$(SCOPE_DIR)/results-scope40-alphabet-ksize-v050-shuffled-k$(SHUFFLE_K)-seed$(SHUFFLE_SEED) \
            LAUNCH_DIR=$(MAKEFILE_DIR)/runs/v050-controls-shuffled-k$(SHUFFLE_K)-seed$(SHUFFLE_SEED) \
            HEAD_JOBNAME=nfdrv-scope40-v050-ctlshuf HEAD_SESSION=scope40v050ctlshuf
V050_CTRL_REV_VARS = OUTDIR=$(SCOPE_DIR)/results-scope40-alphabet-ksize-v050-reversed \
            LAUNCH_DIR=$(MAKEFILE_DIR)/runs/v050-controls-reversed \
            HEAD_JOBNAME=nfdrv-scope40-v050-ctlrev HEAD_SESSION=scope40v050ctlrev

# An empty list would leave --searches with no value, and the run would not be these 48.
v050-control-searches-listed:
	@test -n "$(V050_CTRL_SEARCHES)" || { echo "no search read from $(V050_CTRL_LIST)"; exit 1; }

run-v050-controls-shuffled-sbatch: v050-control-searches-listed
	$(MAKE) run-sbatch $(V050_CTRL_SHUF_VARS) NF_ARGS="$(V050_CTRL_ARGS) --shuffle_queries true \
	  --shuffle_k $(SHUFFLE_K) --shuffle_seed $(SHUFFLE_SEED)"

run-v050-controls-reversed-sbatch: v050-control-searches-listed
	$(MAKE) run-sbatch $(V050_CTRL_REV_VARS) NF_ARGS="$(V050_CTRL_ARGS) --reverse_queries true"

watch-v050-controls-shuffled:
	$(MAKE) watch $(V050_CTRL_SHUF_VARS)

stop-v050-controls-shuffled:
	$(MAKE) stop $(V050_CTRL_SHUF_VARS)

watch-v050-controls-reversed:
	$(MAKE) watch $(V050_CTRL_REV_VARS)

stop-v050-controls-reversed:
	$(MAKE) stop $(V050_CTRL_REV_VARS)

# ---- kmerseek 0.6.0-rc1: every search, and the chance controls --------------------------------
# kmerseek 0.6.0 (seanome/kmerseek PRs 174 to 178) changes the E-value of a region with no
# Karlin-Altschul E-value to the run E-value times the step factor, (1 - Pr(same)) /
# ln(1 / Pr(same)) (region_evalue_source `run_step`), and counts Pr(same) by
# region-length-scaled. The image is built from PR 178 (7fc7174) before the release, with
# ../qfo-pfam-region-benchmark/Dockerfile so it has python3 and polars, as 0.5.0 does. Same
# searches and flags as run-v050-all-sbatch, in their own folders. The rule is in every index
# name (main.nf indexName), so no 0.5.x index is read even if index_dir points at an old folder.
V060_IMAGE := docker.io/olgabot/kmerseek:0.6.0-rc1-py
V060_PR_SAME_FROM := region-length-scaled
V060_ALL_ARGS = --kmerseek_image $(V060_IMAGE) --pr_same_from $(V060_PR_SAME_FROM) \
            --kmerseek_exact_flags true --results_tag v060 $(V050_KEEP_HITS) \
            --k_below 2 --k_below_alphabets $(BELOW_KMIN_ALPHABETS),$(V050_NEW_ALPHABETS) --min_seed_bits 15 \
            --pair_identity $(MAKEFILE_DIR)/assets/scope40_pair_identity.tsv.gz
V060_OUTDIR := $(SCOPE_DIR)/results-scope40-alphabet-ksize-v060
V060_ALL_VARS = OUTDIR=$(V060_OUTDIR) \
            LAUNCH_DIR=$(MAKEFILE_DIR)/runs/v060-all HEAD_JOBNAME=nfdrv-scope40-v060 HEAD_SESSION=scope40v060 \
            HEAD_TIME=4-00:00:00

run-v060-all-sbatch:
	$(MAKE) run-sbatch $(V060_ALL_VARS) NF_ARGS="$(V060_ALL_ARGS)"

watch-v060-all:
	$(MAKE) watch $(V060_ALL_VARS)

stop-v060-all:
	$(MAKE) stop $(V060_ALL_VARS)

# The v050 controls' 48 searches, on the indexes run-v060-all-sbatch built (run that first).
V060_CTRL_ARGS = $(V060_ALL_ARGS) --index_dir $(V060_OUTDIR)/indexes --searches $(V050_CTRL_SEARCHES)
V060_CTRL_SHUF_VARS = OUTDIR=$(V060_OUTDIR)-shuffled-k$(SHUFFLE_K)-seed$(SHUFFLE_SEED) \
            LAUNCH_DIR=$(MAKEFILE_DIR)/runs/v060-controls-shuffled-k$(SHUFFLE_K)-seed$(SHUFFLE_SEED) \
            HEAD_JOBNAME=nfdrv-scope40-v060-ctlshuf HEAD_SESSION=scope40v060ctlshuf
V060_CTRL_REV_VARS = OUTDIR=$(V060_OUTDIR)-reversed \
            LAUNCH_DIR=$(MAKEFILE_DIR)/runs/v060-controls-reversed \
            HEAD_JOBNAME=nfdrv-scope40-v060-ctlrev HEAD_SESSION=scope40v060ctlrev

run-v060-controls-shuffled-sbatch: v050-control-searches-listed
	$(MAKE) run-sbatch $(V060_CTRL_SHUF_VARS) NF_ARGS="$(V060_CTRL_ARGS) --shuffle_queries true \
	  --shuffle_k $(SHUFFLE_K) --shuffle_seed $(SHUFFLE_SEED)"

run-v060-controls-reversed-sbatch: v050-control-searches-listed
	$(MAKE) run-sbatch $(V060_CTRL_REV_VARS) NF_ARGS="$(V060_CTRL_ARGS) --reverse_queries true"

watch-v060-controls-shuffled:
	$(MAKE) watch $(V060_CTRL_SHUF_VARS)

stop-v060-controls-shuffled:
	$(MAKE) stop $(V060_CTRL_SHUF_VARS)

watch-v060-controls-reversed:
	$(MAKE) watch $(V060_CTRL_REV_VARS)

stop-v060-controls-reversed:
	$(MAKE) stop $(V060_CTRL_REV_VARS)

# ---- kmerseek 0.6.1: the v060 searches and shuffled control again, in their own folders -------
# The reversed control is not repeated.
# Same searches and flags as run-v060-*, with the released 0.6.1 (tag v0.6.1, 84cda78) built
# with ../qfo-pfam-region-benchmark/Dockerfile. Own OUTDIR, so own indexes folder: index names
# carry the Pr(same) rule but not the kmerseek version, and storeDir returns any index whose
# name it already holds, so pointing this at the v060 folders would reuse 0.6.0-rc1 indexes.
V061_IMAGE := docker.io/olgabot/kmerseek@sha256:84bdc40b2ff28328a53e3c5e81a52e9aeba2720b71b3dc37e0c389b56673ad77
V061_ALL_ARGS = $(subst --results_tag v060,--results_tag v061,$(subst $(V060_IMAGE),$(V061_IMAGE),$(V060_ALL_ARGS)))
V061_OUTDIR := $(SCOPE_DIR)/results-scope40-alphabet-ksize-v061
V061_ALL_VARS = OUTDIR=$(V061_OUTDIR) \
            LAUNCH_DIR=$(MAKEFILE_DIR)/runs/v061-all HEAD_JOBNAME=nfdrv-scope40-v061 HEAD_SESSION=scope40v061 \
            HEAD_TIME=4-00:00:00
V061_CTRL_ARGS = $(V061_ALL_ARGS) --index_dir $(V061_OUTDIR)/indexes --searches $(V050_CTRL_SEARCHES)
V061_CTRL_SHUF_VARS = OUTDIR=$(V061_OUTDIR)-shuffled-k$(SHUFFLE_K)-seed$(SHUFFLE_SEED) \
            LAUNCH_DIR=$(MAKEFILE_DIR)/runs/v061-controls-shuffled-k$(SHUFFLE_K)-seed$(SHUFFLE_SEED) \
            HEAD_JOBNAME=nfdrv-scope40-v061-ctlshuf HEAD_SESSION=scope40v061ctlshuf

run-v061-all-sbatch:
	$(MAKE) run-sbatch $(V061_ALL_VARS) NF_ARGS="$(V061_ALL_ARGS)"

watch-v061-all:
	$(MAKE) watch $(V061_ALL_VARS)

stop-v061-all:
	$(MAKE) stop $(V061_ALL_VARS)

# The v050 controls' 48 searches, on the indexes run-v061-all-sbatch built (run that first).
run-v061-controls-shuffled-sbatch: v050-control-searches-listed
	$(MAKE) run-sbatch $(V061_CTRL_SHUF_VARS) NF_ARGS="$(V061_CTRL_ARGS) --shuffle_queries true \
	  --shuffle_k $(SHUFFLE_K) --shuffle_seed $(SHUFFLE_SEED)"

watch-v061-controls-shuffled:
	$(MAKE) watch $(V061_CTRL_SHUF_VARS)

stop-v061-controls-shuffled:
	$(MAKE) stop $(V061_CTRL_SHUF_VARS)

# ---- masked cys2: pilot first, then five k-sizes in a separate output folder -----------------
# cys_hp3 is already included as hp_pbotc_1st_ed_hpc3. Only cys2 is missing.
# Mask all low-complexity k-mers in index and query; the unmasked C/non-C alphabet is unsafe.
# No c_opt/c_max without measured kappa. This experiment covers exact and C=2 only.
CYS2_KSIZES ?= 28
CYS2_RESOURCE_ASKS ?= $(MAKEFILE_DIR)/assets/resources_cys2_pilot.tsv
CYS2_PILOT_OUTDIR := $(SCOPE_DIR)/results-scope40-alphabet-ksize-v060-cys2-pilot
CYS2_OUTDIR := $(SCOPE_DIR)/results-scope40-alphabet-ksize-v060-cys2
CYS2_ARGS = --kmerseek_image $(V060_IMAGE) --pr_same_from $(V060_PR_SAME_FROM) \
            --kmerseek_exact_flags true --results_tag v060-cys2 $(V050_KEEP_HITS) \
            --settings $(MAKEFILE_DIR)/assets/settings_cys2.tsv --ksizes $(CYS2_KSIZES) \
            --settings_only exact,c2 --remove_low_complexity true \
            --cys2_resource_asks $(MEASURED) \
            --pair_identity $(MAKEFILE_DIR)/assets/scope40_pair_identity.tsv.gz
CYS2_PILOT_VARS = OUTDIR=$(CYS2_PILOT_OUTDIR) LAUNCH_DIR=$(MAKEFILE_DIR)/runs/v060-cys2-pilot \
            HEAD_JOBNAME=nfdrv-scope40-v060-cys2-pilot HEAD_SESSION=scope40v060cys2pilot
CYS2_VARS = OUTDIR=$(CYS2_OUTDIR) LAUNCH_DIR=$(MAKEFILE_DIR)/runs/v060-cys2 \
            HEAD_JOBNAME=nfdrv-scope40-v060-cys2 HEAD_SESSION=scope40v060cys2

.PHONY: run-v060-cys2-pilot-sbatch run-v060-cys2-sbatch measure-cys2-resources \
        watch-v060-cys2-pilot stop-v060-cys2-pilot watch-v060-cys2 stop-v060-cys2

# Recursive expansion inside the selected launch directory keeps resource paths correct.
run-v060-cys2-pilot-sbatch:
	$(MAKE) run-cys2-sbatch $(CYS2_PILOT_VARS) CYS2_KSIZES=28

# Review the completed pilot, then supply documented first asks for all five k-sizes.
# The pilot-only default asks file fails this preflight before a driver is submitted.
run-v060-cys2-sbatch:
	$(MAKE) run-cys2-sbatch $(CYS2_VARS) CYS2_KSIZES=12,16,20,24,28

.PHONY: run-cys2-sbatch
run-cys2-sbatch:
	$(MAKE) run-sbatch RESOURCE_PREP=measure-cys2-resources NF_ARGS="$(CYS2_ARGS)"

measure-cys2-resources:
	@mkdir -p $(LAUNCH_DIR)
	$(PYTHON) $(MAKEFILE_DIR)/tools/measure_cys2_resources.py \
	  --asks $(CYS2_RESOURCE_ASKS) --ksizes $(CYS2_KSIZES) --out $(MEASURED) \
	  $(if $(filter $(abspath $(TRACE_RUNS)),$(MAKEFILE_DIR)/runs),,--trace-runs $(TRACE_RUNS)) \
	  --optional-trace-runs $(MAKEFILE_DIR)/runs

watch-v060-cys2-pilot:
	$(MAKE) watch $(CYS2_PILOT_VARS)
stop-v060-cys2-pilot:
	$(MAKE) stop $(CYS2_PILOT_VARS)
watch-v060-cys2:
	$(MAKE) watch $(CYS2_VARS)
stop-v060-cys2:
	$(MAKE) stop $(CYS2_VARS)

# ---- kmerseek 0.5.1: protein20 only -----------------------------------------------------------
# 0.5.0 did not extend protein20 regions past their exact k-mer run (kmerseek PR 171), so no
# protein20 index got an E-value fit and every protein20 extension search of run-v050-all-sbatch
# was an exact search ranked by the run E-value. 0.5.1 fixes that and changes no other alphabet,
# so only protein20 is searched again: k 4 to 8, six settings each, 5 indexes and 30 searches.
# Own folder: the indexes are built again with 0.5.1, since the fit is stored in the index.
V051_IMAGE := docker.io/olgabot/kmerseek:0.5.1
V051_P20_ARGS = --kmerseek_image $(V051_IMAGE) --kmerseek_exact_flags true --results_tag v051 $(V050_KEEP_HITS) \
            --alphabets protein20 --k_below 2 --k_below_alphabets protein20 --min_seed_bits 15 \
            --pair_identity $(MAKEFILE_DIR)/assets/scope40_pair_identity.tsv.gz
V051_P20_VARS = OUTDIR=$(SCOPE_DIR)/results-scope40-alphabet-ksize-v051-protein20 \
            LAUNCH_DIR=$(MAKEFILE_DIR)/runs/v051-protein20 HEAD_JOBNAME=nfdrv-scope40-v051-p20 HEAD_SESSION=scope40v051p20

run-v051-protein20-sbatch:
	$(MAKE) run-sbatch $(V051_P20_VARS) NF_ARGS="$(V051_P20_ARGS)"

watch-v051-protein20:
	$(MAKE) watch $(V051_P20_VARS)

stop-v051-protein20:
	$(MAKE) stop $(V051_P20_VARS)

run-v050-stage1-sbatch:
	$(MAKE) run-sbatch $(V050_STAGE1_VARS) NF_ARGS="$(V050_ARGS) --searches $(V050_STAGE1_SEARCHES)"

watch-v050-stage1:
	$(MAKE) watch $(V050_STAGE1_VARS)

stop-v050-stage1:
	$(MAKE) stop $(V050_STAGE1_VARS)

run-v050-combine-lowk-sbatch:
	$(MAKE) run-sbatch $(V050_COMB_VARS) NF_ARGS="$(V050_COMB_ARGS)"

# After run-v050-combine-lowk-sbatch has built the eight indexes: this run reads them.
run-v050-combine-lowk-shuffled-sbatch:
	$(MAKE) run-sbatch $(V050_COMB_SHUF_VARS) NF_ARGS="$(V050_COMB_ARGS) --shuffle_queries true \
	  --shuffle_k $(SHUFFLE_K) --shuffle_seed $(SHUFFLE_SEED)"

watch-v050-combine-lowk:
	$(MAKE) watch $(V050_COMB_VARS)

watch-v050-combine-lowk-shuffled:
	$(MAKE) watch $(V050_COMB_SHUF_VARS)

help:
	@sed -n '1,12p' $(MAKEFILE_DIR)/Makefile

settings:
	$(PYTHON) $(REPO_DIR)/scripts/scope40_v040_settings.py

plan:
	$(NEXTFLOW) run $(MAKEFILE_DIR)/main.nf -profile stub -preview --fasta $(FASTA) $(NF_ARGS) 2>&1 \
	  | grep -E 'SCOPe40|ERROR|error'

# The FASTA, checked against the sha256 of the copy every earlier SCOPe40 notebook used.
fasta: $(FASTA)
$(FASTA):
	mkdir -p $(dir $@)
	curl -fL -C - --retry 5 --speed-limit 1000 --speed-time 60 -o $@.part $(FASTA_URL)
	echo "$(FASTA_SHA256)  $@.part" | { if command -v sha256sum >/dev/null; then sha256sum -c -; else shasum -a 256 -c -; fi; } && mv $@.part $@

# First asks for every task: the measured peak and run time of each process at each pair,
# from every trace this pipeline has written (laptop and Sherlock). run-sbatch runs this
# first, so a relaunch never repeats an ask an earlier run already outgrew.
measure-resources:
	@given=$$(ls $(TRACE_RUNS)/*/scope40_v040.*.trace.txt 2>/dev/null); \
	 if test -z "$$given" && test "$(abspath $(TRACE_RUNS))" != "$(MAKEFILE_DIR)/runs"; then \
	   echo "no trace files in TRACE_RUNS=$(TRACE_RUNS): check the path"; exit 1; fi; \
	 if test -z "$$given"; then \
	   echo "WARNING: no trace files in $(TRACE_RUNS). The first asks come only from the laptop traces in assets/traces. In a second clone, set TRACE_RUNS to the runs folder of the clone that did the earlier runs." >&2; fi; \
	 traces=$$(ls $(abspath $(TRACE_RUNS))/*/scope40_v040.*.trace.txt $(MAKEFILE_DIR)/runs/*/scope40_v040.*.trace.txt \
	             $(MAKEFILE_DIR)/assets/traces/*.trace.txt 2>/dev/null | sort -u); \
	 test -n "$$traces" || { echo "no trace files found"; exit 1; }; \
	 mkdir -p $(LAUNCH_DIR); \
	 $(PYTHON) $(MAKEFILE_DIR)/tools/measure_resources.py $(MEASURED) $$traces

stub:
	mkdir -p $(MAKEFILE_DIR)/runs/stub
	cd $(MAKEFILE_DIR)/runs/stub && $(NEXTFLOW) run $(MAKEFILE_DIR)/main.nf -profile stub -stub-run \
	  --outdir $(MAKEFILE_DIR)/runs/stub/out $(NF_ARGS)

run: $(FASTA) $(RESOURCE_PREP)
	mkdir -p $(LAUNCH_DIR)
	cd $(LAUNCH_DIR) && $(NF_RUN)

run-sbatch: $(FASTA) $(RESOURCE_PREP)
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
	 test -n "$$jid" || { echo "no running driver named $(HEAD_JOBNAME)"; squeue -u $$USER -n $(HEAD_JOBNAME); exit 1; }; \
	 exec srun --jobid=$$jid --overlap --pty tmux -S /tmp/nf-head-$$jid attach -r -t $(HEAD_SESSION)

# TERM to the batch script only: tools/nf-head turns it into Ctrl-C, and Nextflow then
# cancels its own tasks. Finished searches stay cached; run-sbatch resumes.
stop:
	@jid=$$(squeue -u $$USER -h -n $(HEAD_JOBNAME) -o "%i" | head -1); \
	 test -n "$$jid" || { echo "no driver named $(HEAD_JOBNAME)"; exit 0; }; \
	 scancel --signal=TERM --batch $$jid && echo "asked driver $$jid to stop"
