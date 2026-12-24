"""Show additional Swiss-Prot proteins removed at each broader taxonomic rank."""

import argparse
import json
import gzip
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo / "notebooks"))
    import pubfig as pf

    pf.use_style()
    data = json.loads(
        gzip.decompress(args.data.read_bytes())
        if args.data.suffix == ".gz"
        else args.data.read_text()
    )
    fig, axes = pf.figure(pf.TWO_COLUMN_MM, 95, ncols=3)
    for ax, key, title in zip(
        axes, ["mouse", "fly", "ecoli"], ["Mouse", "Fruit fly", "E. coli"]
    ):
        totals = data["cumulative_proteins_removed"][key]
        added = [totals[0]] + [b - a for a, b in zip(totals, totals[1:])]
        assert all(value > 0 for value in added)
        assert sum(added) == totals[-1]
        for i, value in enumerate(added):
            assert value == sum(data["additional_organism_records"][key][i].values())
        ax.scatter(
            added,
            range(5),
            color=pf.OKABE_ITO["blue"],
            s=12,
            label="Additional proteins removed at this step",
        )
        for i, value in enumerate(added):
            ax.annotate(
                f"{value:,}",
                (value, i),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
            )
        ax.set_xscale("log")
        ax.set_xlim(1, 400000)
        ax.xaxis.set_major_locator(FixedLocator([1, 100, 10000]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
        ax.minorticks_off()
        ax.set_yticks(
            range(5),
            [
                f"{r.capitalize()}\n{g}"
                for r, g in zip(data["ranks"], data["groups"][key])
            ],
        )
        ax.set_ylim(4.6, -0.6)
        ax.set_title(title)
        ax.set_xlabel("Additional proteins (log scale)")
        ax.grid(axis="y", color="#dddddd", linewidth=0.3)
        ax.set_axisbelow(True)
    pf.shared_legend(fig, ncol=1)
    # Checklist: one point per count, common axis, explicit log units, legend first,
    # all 15 values traced to the independently counted incremental organism records.
    pf.save(fig, args.output)
    from PIL import Image

    path = args.output.with_suffix(".png")
    with Image.open(path) as image:
        image.convert("RGB").quantize(colors=256).save(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
