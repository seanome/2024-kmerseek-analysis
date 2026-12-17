import csv, collections, gzip, hashlib, json
from pathlib import Path
import argparse

p = argparse.ArgumentParser()
p.add_argument("--v050", type=Path, required=True)
p.add_argument("--v060", type=Path, required=True)
p.add_argument("--fasta", type=Path, required=True)
a = p.parse_args()
base = Path(__file__).resolve().parents[1]
out = base / "docs/scope40-06-comparison"
out.mkdir(parents=True, exist_ok=True)
paths = {"0.5.0": a.v050, "0.6.0-rc1": a.v060}
rows = []
provenance = {}
for version, path in paths.items():
    provenance[version] = {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "source": (
            str(path)
            if version == "0.5.0"
            else "$SCRATCH/2024-kmerseek-analysis-k06-scope40/nextflow-runs/scope40-alphabet-ksize-v040/runs/v060-all/work/2e/8d6865aed6b7f2e5cac51f84c46d74/scope40_v060_auc.tsv"
        ),
    }
    for r in csv.DictReader(path.open(), delimiter="\t"):
        if r["level"] not in ["family", "superfamily", "fold"] or r["score"] != (
            "jaccard" if r["setting"] == "exact" else "region_evalue"
        ):
            continue
        assert r["n_queries_ref"] == "5713" and r["status"] in ["ok", "nofit"], r
        rows.append(
            {
                "version": version,
                **{
                    k: r[k]
                    for k in [
                        "alphabet",
                        "ksize",
                        "setting",
                        "score",
                        "level",
                        "status",
                        "n_queries_ref",
                        "n_ref_with_hits",
                        "auc_ref_db",
                        "auc_ref_db_optimistic",
                    ]
                },
            }
        )
with gzip.open(out / "settings.tsv.gz", "wt") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
    w.writeheader()
    w.writerows(rows)
fasta = a.fasta
dom = {s.split()[0][1:]: s.split()[1] for s in fasta.open() if s.startswith(">")}
counts = {
    n: collections.Counter(".".join(s.split(".")[:n]) for s in dom.values())
    for n in [2, 3, 4]
}
fpath = base / "data/tea_scope40_rocx_files/foldseek.rocx"
frows = []
count_mismatches = collections.Counter()
for r in csv.DictReader(fpath.open(), delimiter="\t"):
    scop = dom[r["NAME"]]
    c = [counts[n][".".join(scop.split(".")[:n])] for n in [4, 3, 2]]
    published = [int(r[x]) for x in ["FAMCNT", "SFAMCNT", "FOLDCNT"]]
    for level, a, b in zip(["family", "superfamily", "fold"], c, published):
        count_mismatches[level] += int(a != b)
    for level, col, published_den, den in [
        ("family", "FAM", published[0] - 1, c[0] - 1),
        ("superfamily", "SFAM", published[1] - published[0] + 1, c[1] - c[0]),
        ("fold", "FOLD", published[2] - published[1] + 1, c[2] - c[1]),
    ]:
        num = float(r[col]) * published_den
        assert abs(num - round(num)) < 0.001
        assert 0 <= round(num) <= den
        frows.append(
            dict(
                query=r["NAME"],
                level=level,
                tp_before_fp=round(num),
                database_positives=den,
                sensitivity=round(num) / den if den else 0,
                published_sensitivity=r[col],
            )
        )
with gzip.open(out / "foldseek_per_query.tsv.gz", "wt") as f:
    w = csv.DictWriter(f, fieldnames=list(frows[0]), delimiter="\t")
    w.writeheader()
    w.writerows(frows)
provenance["Foldseek"] = {
    "source": "data/tea_scope40_rocx_files/foldseek.rocx",
    "sha256": hashlib.sha256(fpath.read_bytes()).hexdigest(),
    "n_queries": 5713,
    "integer_reconstruction_max_error": 0.001,
    "published_count_mismatches": dict(count_mismatches),
    "limitation": "Published Foldseek search database differs from current 15177-domain database. Numerators reconstructed from published file; denominators use current database. Not a fresh matched-database search.",
}
provenance["database"] = {
    "source": fasta.name,
    "sha256": hashlib.sha256(fasta.read_bytes()).hexdigest(),
    "n_domains": len(dom),
}
(out / "sources.json").write_text(json.dumps(provenance, indent=2) + "\n")
print("Collected", len(rows), "settings/levels;", len(frows), "Foldseek query/levels")
