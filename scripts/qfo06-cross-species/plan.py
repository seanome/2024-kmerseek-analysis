"""Enumerate directed QfO pairs without within-species comparisons."""
import argparse
import csv
import json
from pathlib import Path

EXISTING_TARGETS = set("mouse chicken zebrafish ciona fly worm yeast arabidopsis ecoli".split())


def build_plan(registry, data):
    rows = list(csv.DictReader(Path(registry).open(), delimiter="\t"))
    rows = [r for r in rows if r["proteome"].startswith("UP")]
    if len({r["label"] for r in rows}) != len(rows):
        raise ValueError("Duplicate species labels")
    if len({r["proteome"] for r in rows}) != len(rows):
        raise ValueError("Duplicate proteomes")
    for r in rows:
        r["fasta"] = str(data / "qfo" / r["subdir"] / f"{r['proteome']}_{r['taxon']}.fasta")
        r["annotation"] = str(data / "annotations" / f"{r['label']}_pfam_domains.parquet")
    pairs = []
    for q in rows:
        for t in rows:
            if q["label"] == t["label"]:
                continue
            missing = [s["label"] for s in (q, t) if not Path(s["annotation"]).is_file()]
            pairs.append(dict(query=q["label"], target=t["label"],
                query_fasta=q["fasta"], target_fasta=t["fasta"],
                query_annotation=q["annotation"], target_annotation=t["annotation"],
                scoring_status="missing_truth:" + ",".join(missing) if missing else "ready",
                existing_human_run=q["label"] == "human" and t["label"] in EXISTING_TARGETS))
    return rows, pairs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--registry", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    rows, pairs = build_plan(a.registry, a.data)
    missing_fasta = [r["fasta"] for r in rows if not Path(r["fasta"]).is_file()]
    if missing_fasta:
        raise SystemExit("Missing FASTAs: " + ", ".join(missing_fasta))
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "pairs.tsv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(pairs[0]), delimiter="\t")
        w.writeheader()
        w.writerows(pairs)
    summary = dict(proteomes=len(rows), directed_pairs=len(pairs), self_pairs=0,
        scoring_ready=sum(p["scoring_status"] == "ready" for p in pairs),
        existing_human_pairs=sum(p["existing_human_run"] for p in pairs),
        declared_proteins=sum(int(r["n_proteins"]) for r in rows),
        note="Existing human runs require completion and provenance checks before reuse. Missing truth is not a zero score.")
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
