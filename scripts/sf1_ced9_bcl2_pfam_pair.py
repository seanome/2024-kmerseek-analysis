"""Score CED-9 vs BCL2 the way the Pfam seed pairs are scored, for the κ-against-identity panel's stars (PR 255).

Neither protein pair is in the Pfam seed sample: BCL2_HUMAN is in no Pfam-A 38.2 seed
alignment, and CED9_CAEEL appears only in the BH4 seed (26 residues, below the
50-position cut). So both full sequences are aligned to the Pfam Bcl-2 model
(PF00452) with hmmalign (Pfam's seed alignments are curated by hand, so this is an
approximation of one, not the same procedure), the pair is projected with
scripts/pfam_seed_pair_alignments.project_pair, and it is scored with the same
pair_stats call and 24 alphabets as scripts/sf1_pfam_class_agreement.py.

    python scripts/sf1_ced9_bcl2_pfam_pair.py \
        --hmm /Users/olga/data/pfam/Pfam-A.hmm \
        --hmmer-bin /Users/olga/anaconda3/envs/hmmer/bin

Writes tables/sf1_ced9_bcl2_pfam_pair.csv and the alignment next to it.
"""

from __future__ import annotations

import argparse
import io
import subprocess
import sys
import tempfile
from pathlib import Path

import polars as pl
from Bio import AlignIO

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
    """Aligned rows by sequence name, read with Biopython."""
    aln = AlignIO.read(io.StringIO(text), "stockholm")
    return {r.id: str(r.seq) for r in aln}


def shared_insert_columns(a: str, b: str) -> int:
    """Columns where both rows hold an hmmalign insert residue (lowercase).

    Insert residues are not aligned to the model or to each other, so two of them in one
    column must not be scored as an aligned pair; project_pair would count them.
    """
    return sum(x.islower() and y.islower() for x, y in zip(a, b))


def find_accession(hmm: Path) -> str:
    """The versioned accession of FAMILY in an uncompressed Pfam-A.hmm."""
    if not hmm.exists():
        raise SystemExit(f"STOP: {hmm} does not exist")
    with open(hmm, "rb") as fh:
        gzipped = fh.read(2) == b"\x1f\x8b"
    if gzipped:
        raise SystemExit(f"STOP: {hmm} is gzipped; gunzip it first (hmmfetch needs it)")
    with open(hmm) as fh:
        for line in fh:
            if line.startswith("ACC") and line.split()[1].startswith(FAMILY + "."):
                return line.split()[1]
    raise SystemExit(
        f"STOP: no ACC {FAMILY}.* line in {hmm} (needs uncompressed Pfam-A.hmm)"
    )


def run(cmd: list[str]) -> str:
    """Run a HMMER command; on failure stop with its own error message."""
    try:
        r = subprocess.run(cmd, capture_output=True, text=True)
    except FileNotFoundError:
        raise SystemExit(f"STOP: {cmd[0]} not found; pass --hmmer-bin") from None
    if r.returncode != 0:
        raise SystemExit(f"STOP: {' '.join(cmd)} failed ({r.returncode}):\n{r.stderr}")
    return r.stdout


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--hmm", required=True, help="Pfam-A.hmm (38.2)")
    ap.add_argument("--hmmer-bin", default="", help="folder with hmmfetch, hmmalign")
    a = ap.parse_args()
    b = Path(a.hmmer_bin) if a.hmmer_bin else Path()
    with tempfile.TemporaryDirectory() as d:
        model = Path(d) / f"{FAMILY}.hmm"
        # hmmfetch matches the versioned accession, so find it in the file first
        acc = find_accession(Path(a.hmm))
        run([str(b / "hmmfetch"), "-o", str(model), a.hmm, acc])
        sto = run([str(b / "hmmalign"), "--trim", str(model), str(FASTA)])
    seqs = read_stockholm(sto)
    sf1.check(set(seqs) == {"CED9_CAEEL", "BCL2_HUMAN"}, f"names {sorted(seqs)}")
    shared = shared_insert_columns(seqs["CED9_CAEEL"], seqs["BCL2_HUMAN"])
    sf1.check(shared == 0, f"{shared} columns hold insert residues in both sequences")
    qa, ta, lali, nid = psa.project_pair(seqs["CED9_CAEEL"], seqs["BCL2_HUMAN"])
    names = sf1.register_alphabets()
    rows = sf1.hc.pair_stats(qa, ta, alphabets=names, n_shuffle=1)
    sf1.check(
        min(r["n_cols"] for r in rows) >= sf1.MIN_COLS,
        f"fewer than {sf1.MIN_COLS} aligned positions, below the Pfam pairs' filter",
    )
    # every check has passed: write the alignment and the table
    ALN.write_text(sto)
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
