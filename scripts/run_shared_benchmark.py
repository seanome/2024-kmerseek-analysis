"""Launch any benchmark with the canonical alphabet/k-size pairs."""

import argparse
import json
import os
from pathlib import Path
import subprocess

from prepare_benchmark_grid import KINDS, prepare

GRID_OPTIONS = {
    "--kmerseek_sweep",
    "--kmerseek_encodings",
    "--pairs",
    "--alphabets",
    "--ksizes",
    "--searches",
    "--settings",
    "--settings_only",
    "--k_below",
    "--only_below_kmin",
    "--only_alphabets",
    "--skip_settings",
    "--drop_settings",
    "--kmerseek_combos",
    "--kmerseek_alphabets",
    "--alphabet_batches",
}


def command(kind, workflow, out, extra):
    conflicting = [arg for arg in extra if arg.split("=")[0] in GRID_OPTIONS]
    if conflicting:
        raise ValueError(f"Cannot override the shared grid: {conflicting}")
    prepare(kind, out)
    # Explicit parameters take precedence over workflow defaults and any -c config.
    parameters = []
    for line in (out / "grid.config").read_text().splitlines():
        key, value = line.split(" = ", 1)
        value = json.loads(value)
        parameters += [
            "--" + key.removeprefix("params."),
            str(value).lower() if isinstance(value, bool) else str(value),
        ]
    return ["nextflow", "run", str(workflow.resolve()), *extra, *parameters]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=KINDS, required=True)
    parser.add_argument("--workflow", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("nextflow_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    extra = args.nextflow_args
    if extra[:1] == ["--"]:
        extra = extra[1:]
    cmd = command(args.kind, args.workflow, args.out, extra)
    (args.out / "command.json").write_text(json.dumps(cmd, indent=2) + "\n")
    if args.execute:
        if not os.environ.get("SLURM_JOB_ID"):
            raise SystemExit("Execute only inside a measured Slurm allocation")
        subprocess.run(cmd, check=True)
    else:
        print(f'Prepared {args.out / "command.json"}; no tasks submitted')
