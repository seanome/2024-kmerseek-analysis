"""Score CED-9 vs BCL2 the way the Pfam seed pairs are scored, for the arrow in Fig. 1b.

Neither protein pair is in the Pfam seed sample: BCL2_HUMAN is in no Pfam-A 38.2 seed
alignment, and CED9_CAEEL appears only in the BH4 seed (26 residues, below the
50-position cut). So both full sequences are aligned to the Pfam Bcl-2 model
(PF00452) with hmmalign, as Pfam aligns its seed members, the pair is projected with
scripts/pfam_seed_pair_alignments.project_pair, and it is scored with the same
pair_stats call and 24 alphabets as scripts/sf1_pfam_class_agreement.py.

    python scripts/sf1_ced9_bcl2_pfam_pair.py \
        --hmm /Users/olga/data/pfam/Pfam-A.hmm \
        --hmmer-bin /Users/olga/anaconda3/envs/hmmer/bin

Writes tables/sf1_ced9_bcl2_pfam_pair.csv and the alignment next to it.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import polars as pl

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "notebooks"))
import pfam_seed_pair_alignments as psa  # noqa: E402
import sf1_pfam_class_agreement as sf1  # noqa: E402

FASTA = REPO / "tables/sf1_ced9_bcl2.fasta"
OUT = REPO / "tables/sf1_ced9_bcl2_pfam_pair.csv"
ALN = REPO / "tables/sf1_ced9_bcl2_PF00452.sto"
FAMILY = "PF00452"


def read_stockholm(text: str) -> dict[str, str]:
    seqs: dict[str, list[str]] = {}
    for line in text.splitlines():
        if not line or line.startswith("#") or line.startswith("//"):
            continue
        name, aln = line.split()
        seqs.setdefault(name, []).append(aln)
    return {k: "".join(v) for k, v in seqs.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--hmm", required=True, help="Pfam-A.hmm (38.2)")
    ap.add_argument("--hmmer-bin", default="", help="folder with hmmfetch, hmmalign")
    a = ap.parse_args()
    b = Path(a.hmmer_bin) if a.hmmer_bin else Path()
    with tempfile.TemporaryDirectory() as d:
        model = Path(d) / f"{FAMILY}.hmm"
        # hmmfetch matches the versioned accession, so find it in the file first
        acc = next(
            line.split()[1]
            for line in open(a.hmm)
            if line.startswith("ACC") and line.split()[1].startswith(FAMILY + ".")
        )
        subprocess.run(
            [str(b / "hmmfetch"), "-o", str(model), a.hmm, acc],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        sto = subprocess.run(
            [str(b / "hmmalign"), "--trim", str(model), str(FASTA)],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    ALN.write_text(sto)
    seqs = read_stockholm(sto)
    sf1.check(set(seqs) == {"CED9_CAEEL", "BCL2_HUMAN"}, f"names {sorted(seqs)}")
    qa, ta, lali, nid = psa.project_pair(seqs["CED9_CAEEL"], seqs["BCL2_HUMAN"])
    names = sf1.register_alphabets()
    rows = sf1.hc.pair_stats(qa, ta, alphabets=names, n_shuffle=1)
    out = pl.DataFrame(
        [
            dict(
                family=acc,
                query="CED9_CAEEL",
                target="BCL2_HUMAN",
                lali=lali,
                seqid_ali=nid / lali,
                alphabet=r["alphabet"],
                n_cols=r["n_cols"],
                observed_agreement=r["agree"],
                chance_agreement=r["expected"],
                kappa=r["kappa"],
                longest_run=r["longest_run"],
            )
            for r in rows
        ]
    )
    out.write_csv(OUT)
    print(f"{acc}: {lali} aligned positions, identity {nid}/{lali} = {nid / lali:.3f}")
    print(
        out.select(
            "alphabet", "n_cols", "observed_agreement", "chance_agreement", "kappa"
        )
    )
    print(f"wrote {OUT} and {ALN}")


if __name__ == "__main__":
    main()
