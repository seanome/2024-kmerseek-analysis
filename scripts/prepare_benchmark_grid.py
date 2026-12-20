"""Prepare the identical alphabet/k-size pairs for each benchmark workflow."""

import argparse
import csv
import io
import json
from pathlib import Path

from benchmark_grid import ROOT, load_grid

KINDS = ("qfo", "scope", "swissprot", "time-split", "toxins", "cysteine")


def table(rows, fields, delimiter):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fields, delimiter=delimiter, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def prepare(kind, out):
    pairs = load_grid()
    out.mkdir(parents=True, exist_ok=True)
    text = ",".join(f"{a}:{k}" for a, k in pairs)
    params = {}
    if kind in ("qfo", "swissprot"):
        params["kmerseek_combos" if kind == "qfo" else "kmerseek_alphabets"] = text
    else:
        with (ROOT / "data/kmerseek_benchmark_penalties.tsv").open() as stream:
            penalties = {
                r["alphabet"]: r for r in csv.DictReader(stream, delimiter="\t")
            }
        if kind == "scope":
            rows = []
            for a in sorted({a for a, _ in pairs}):
                ks = [k for b, k in pairs if b == a]
                r = dict(penalties.get(a, {}))
                r.update(
                    alphabet=a,
                    k_min=min(ks),
                    k_max=max(ks),
                    ksizes=",".join(map(str, ks)),
                )
                rows.append(r)
            fields = [
                "alphabet",
                "k_min",
                "k_max",
                "ksizes",
                "c_min",
                "c_min_x1.1",
                "c_opt",
                "c_max",
                "c2",
            ]
            params.update(
                pairs=text,
                alphabets="",
                ksizes="",
                searches="",
                k_below=0,
                only_below_kmin=False,
            )
            content = table(rows, fields, "\t")
            name = "settings.tsv"
        elif kind == "time-split":
            rows = [
                dict(alphabet=a, ksize=k, c_opt=penalties[a]["c_opt"] or "2")
                for a, k in pairs
            ]
            content = table(rows, ["alphabet", "ksize", "c_opt"], "\t")
            name = "settings.tsv"
            params.update(skip_settings="", only_alphabets="")
        else:
            rows = [
                dict(
                    alphabet=a,
                    ksize=k,
                    moltype=a,
                    scaled=1,
                    extend="false",
                    mask=str(a == "cys2").lower(),
                )
                for a, k in pairs
            ]
            content = table(
                rows, ["alphabet", "ksize", "moltype", "scaled", "extend", "mask"], ","
            )
            name = "settings.csv"
            params.update(drop_settings="", alphabet_batches=False)
        (out / name).write_text(content)
        params["settings"] = str((out / name).resolve())
    if kind == "swissprot":
        params.update(kmerseek_sweep=False, kmerseek_encodings="")
    if kind == "scope":
        params.update(settings_only="", remove_low_complexity=True)
    params["kmerseek_image"] = (
        "docker.io/olgabot/kmerseek@sha256:f7fc3df48e1cb434e41a8b67d5031c32e01c6f68435761937201bfb10371c7a2"
    )
    config = "".join(
        f"params.{key} = {json.dumps(value)}\n" for key, value in params.items()
    )
    (out / "grid.config").write_text(config)
    manifest = dict(
        workflow=kind,
        pairs=pairs,
        count=len(pairs),
        alphabets=len({a for a, _ in pairs}),
    )
    (out / "grid.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workflow", choices=KINDS, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = prepare(args.workflow, args.out)
    print(
        f"{result['workflow']}: {result['count']} pairs, {result['alphabets']} alphabets"
    )
