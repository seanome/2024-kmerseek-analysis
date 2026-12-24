`processed_at_th/`: from https://github.com/amoldwin/plm-zero-shot-remote-homology-evaluation/tree/main.
Its `th_40.tsv` is a smaller 40% list (14,280 domains, none of them multi-chain).

`scope_domains_2.08_astral40.tsv`: domain ID and SCOP ID of the 15,177 domains in SCOPe 2.08 ASTRAL
40%, classes a to g. These are the first two fields of each header in
https://scop.berkeley.edu/downloads/scopeseq-2.08/astral-scopedom-seqres-gd-sel-gs-bib-40-2.08.fa, in the
same order. This copy came from `docs/scope40-v060/scope_domains.tsv` at commit e7f1a4a3 (branch
`codex/scope40-06-figures`). Used by `scripts/scope40_benchmark_queries.py`.
