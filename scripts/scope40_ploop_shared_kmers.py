"""Where the shared k-mers fall in the P-loop pairs that only kmerseek finds (SCOPe40).

For each of the 844 pairs whose query is in superfamily c.37.1 (P-loop NTP hydrolases) in
tables/scope40_kmerseek_only_pairs_detail.tsv, and each kmerseek 0.4.0 setting that finds
the pair, both sequences are written in that setting's alphabet and every k-mer present in
both is located. This is NOT kmerseek's own region: its pair tables keep the region's
length but not its coordinates. It is the set of exact shared k-mers the region is built on.

The P-loop (Walker A) motif is PROSITE PS00017, [AG]-x(4)-G-K-[ST], found by pattern in
each sequence (first match).

Positions are 0-based starts in the SCOPe domain sequence.

Usage: scope40_ploop_shared_kmers.py --fasta astral-scopedom-seqres-gd-sel-gs-bib-40-2.08.fa
Outputs: tables/scope40_ploop_shared_kmers.tsv (one row per pair, setting and shared k-mer
position pair) and tables/scope40_ploop_pairs_summary.tsv (one row per pair).
"""
import argparse
import ast
import re
from pathlib import Path

import polars as pl

REPO = Path(__file__).resolve().parents[1]
WALKER_A = re.compile(r"[ag].{4}gk[st]")
MOTIF_LEN = 8


def alphabets():
    """The class lists in notebooks/241_alphabet_ranking_driver.py, plus the 20 amino acids."""
    tree = ast.parse((REPO / "notebooks" / "241_alphabet_ranking_driver.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            keys = [k.value for k in node.keys if isinstance(k, ast.Constant)]
            if "hsdm17" in keys and "mmseqs12" in keys:
                d = {}
                for key, val in zip(node.keys, node.values):
                    try:
                        d[key.value] = ast.literal_eval(val)
                    except ValueError:
                        pass  # an entry built by a function call, not a plain list
                d["protein20"] = list("ACDEFGHIKLMNPQRSTVWY")
                return d
    raise SystemExit("alphabet table not found")


def encoder(classes):
    m = {}
    for i, c in enumerate(classes):
        for aa in c:
            m[aa.lower()] = chr(ord("A") + i)
    return lambda s: "".join(m.get(ch, "?") for ch in s)


def kmer_positions(enc, k):
    pos = {}
    for i in range(len(enc) - k + 1):
        w = enc[i:i + k]
        if "?" not in w:
            pos.setdefault(w, []).append(i)
    return pos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fasta", type=Path, required=True)
    ap.add_argument("--pairs", type=Path, default=REPO / "tables" / "scope40_kmerseek_only_pairs_detail.tsv")
    ap.add_argument("--outdir", type=Path, default=REPO / "tables")
    ap.add_argument("--expected-count", type=int, default=844)
    a = ap.parse_args()
    seqs, name = {}, None
    for line in a.fasta.open():
        if line.startswith(">"):
            name = line[1:].split()[0]
            seqs[name] = []
        else:
            seqs[name].append(line.strip())
    seqs = {k: "".join(v).lower() for k, v in seqs.items()}
    alph = alphabets()
    pairs = pl.read_csv(a.pairs, separator="\t").filter(
        pl.col("superfamily") == "c.37.1")
    assert pairs.height == a.expected_count, pairs.height
    rows, summ = [], []
    for r in pairs.iter_rows(named=True):
        q, t = seqs[r["query"]], seqs[r["target"]]
        mq, mt = WALKER_A.search(q), WALKER_A.search(t)
        qw, tw = (mq.start() if mq else None), (mt.start() if mt else None)
        on_motif_both, n_shared, any_shared = False, 0, False
        for setting in r["settings"].split(";"):
            name_, k_, _ = setting.split(".")
            k = int(k_[1:])
            enc = encoder(alph[name_])
            pq, pt = kmer_positions(enc(q), k), kmer_positions(enc(t), k)
            for w in set(pq) & set(pt):
                for i in pq[w]:
                    for j in pt[w]:
                        oq = qw is not None and i < qw + MOTIF_LEN and i + k > qw
                        ot = tw is not None and j < tw + MOTIF_LEN and j + k > tw
                        rows.append(dict(query=r["query"], target=r["target"], label=r["label"], setting=setting,
                                         alphabet=name_, k=k, q_start=i, t_start=j, q_residues=q[i:i + k].upper(),
                                         t_residues=t[j:j + k].upper(), q_len=len(q), t_len=len(t),
                                         q_walker_a_start=qw, t_walker_a_start=tw,
                                         overlaps_walker_a_in_query=oq, overlaps_walker_a_in_target=ot))
                        n_shared += 1
                        any_shared = True
                        on_motif_both |= oq and ot
        summ.append(dict(query=r["query"], target=r["target"], label=r["label"], n_alphabets=r["n_alphabets"],
                         q_sccs=r["q_sccs"], t_sccs=r["t_sccs"], q_len=len(q), t_len=len(t),
                         q_walker_a_start=qw, t_walker_a_start=tw,
                         q_walker_a=q[qw:qw + MOTIF_LEN].upper() if qw is not None else None,
                         t_walker_a=t[tw:tw + MOTIF_LEN].upper() if tw is not None else None,
                         n_shared_kmer_position_pairs=n_shared, has_shared_kmer=any_shared,
                         shared_kmer_on_walker_a_in_both=on_motif_both, q_desc=r["q_desc"], t_desc=r["t_desc"]))
    k = pl.DataFrame(rows, infer_schema_length=None)
    s = pl.DataFrame(summ, infer_schema_length=None)
    k.write_csv(a.outdir / "scope40_ploop_shared_kmers.tsv", separator="\t")
    s.write_csv(a.outdir / "scope40_ploop_pairs_summary.tsv", separator="\t")
    n = s.height
    both_motif = s.filter(pl.col("q_walker_a_start").is_not_null() & pl.col("t_walker_a_start").is_not_null()).height
    print(f"pairs {n}; with a shared k-mer {s['has_shared_kmer'].sum()}; Walker A pattern in query "
          f"{s['q_walker_a_start'].is_not_null().sum()}, in target {s['t_walker_a_start'].is_not_null().sum()}, in both {both_motif}; "
          f"shared k-mer on the Walker A motif in both {s['shared_kmer_on_walker_a_in_both'].sum()}")
    print(s.group_by("n_alphabets").agg(pl.len(), pl.col("shared_kmer_on_walker_a_in_both").sum()).sort("n_alphabets"))
    # all domains of the superfamily, for the base rate of the pattern
    with pl.Config(tbl_rows=12, fmt_str_lengths=50, tbl_width_chars=220, tbl_cols=20):
        print(k.filter(pl.col("overlaps_walker_a_in_query") & pl.col("overlaps_walker_a_in_target"))
              .group_by("q_residues", "t_residues").len().sort("len", descending=True).head(12))
        off = k.filter(pl.col("q_walker_a_start").is_not_null()).with_columns((pl.col("q_start") - pl.col("q_walker_a_start")).alias("offset"))
        print(off.select(pl.col("offset").is_between(-4, 7).mean().alias("share of shared k-mer hits starting within the motif window"),
                         pl.col("offset").median()))


if __name__ == "__main__":
    main()
