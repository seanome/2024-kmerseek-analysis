# SCOPe40 MMseqs2 baselines: every MMseqs2 setting we have, scored the same way.
# On Sherlock: make pilot, then make full. On the laptop: make compare (after make fetch).
W        := $(SCRATCH)/scope/results-scope40-mmseqs2-baselines
AWK_URL  := https://raw.githubusercontent.com/steineggerlab/foldseek-analysis/654100b11242e581f9e6d43798b07a778903862e/scopbenchmark/scripts/bench.noselfhit.awk
PY       ?= /Users/olga/anaconda3/envs/2025-kmerseek-analysis/bin/python3
HITS     ?= hits
DOMAINS  ?= $(HITS)/scope_domains.tsv

.PHONY: pilot full fetch compare
pilot:
	mkdir -p $(W)/pilot && cp run_mmseqs.sh pilot.sbatch $(W)/
	tail -n +2 ../../data/tea_scope40_rocx_files/foldseek.rocx | cut -f1 | sort | head -n 200 > $(W)/pilot/pilot_ids.txt
	sbatch $(W)/pilot.sbatch
full:
	mkdir -p $(W)/full && cp run_mmseqs.sh full.sbatch $(W)/
	tail -n +2 ../../data/tea_scope40_rocx_files/foldseek.rocx | cut -f1 | sort > $(W)/full/benchmark_query_ids.txt
	sbatch $(W)/full.sbatch

# Foldseek's scoring script, at a pinned commit (the repository has no license file, so it is
# downloaded, not copied in).
bench.noselfhit.awk:
	curl -fsSL -o $@ $(AWK_URL)

# Hit lists and the domain table from Sherlock into ./hits (not committed; no_prefilter is 169 MB).
# $SCRATCH is read over ssh first: scp in SFTP mode (OpenSSH >= 9.0) does not expand it remotely.
fetch:
	mkdir -p $(HITS)
	s=$$(ssh sherlock 'echo $$SCRATCH') && test -n "$$s" && \
	scp "sherlock:$$s/scope/results-scope40-mmseqs2-baselines/full/*.hits.tsv.gz" $(HITS)/ && \
	scp "sherlock:$$s/scope/results-scope40-hitlists/hits/mmseqs2_seqseq.s7.5.real.hits.tsv.gz" $(HITS)/ && \
	scp "sherlock:$$s/scope/results-scope40-hitlists/scope_domains.tsv" $(HITS)/

compare: bench.noselfhit.awk
	$(PY) compare_mmseqs2_runs.py --runs runs.tsv --domains $(DOMAINS) --awk bench.noselfhit.awk \
	    --queries-rocx ../../data/tea_scope40_rocx_files/foldseek.rocx --hits-dir $(HITS) --out-dir tables
