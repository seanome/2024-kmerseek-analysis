"""Fmax of the kmerseek 0.5.0 exact pilot next to the August build, same settings.

Reads the two score tables copied from Sherlock (paths on the command line), writes
tables/midi_plus_05_exact_pilot_fmax.csv and figures/midi_plus_05_exact_pilot_fmax.{svg,png}.

    python scripts/plot_midi_plus_05_exact_pilot.py <pilot all_domain_metrics.csv> <dir of August metrics parquets>
"""

import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "notebooks"))
import pubfig as pf  # noqa: E402

OLD, NEW = pf.GREY, pf.OKABE_ITO["blue"]
SETTINGS = {
    "hp_thomas_dill2_k30_lcFalse": "hp_thomas_dill2, k = 30",
    "dayhoff6_k9_lcFalse": "dayhoff6, k = 9",
    "protein20_k5_lcFalse": "protein20, k = 5",
    "hp_thomas_dill2_k19_lcFalse": "hp_thomas_dill2, k = 19",
}


def overall(df, build):
    """Whole-query-set rows, every call kept (no removal of repeated calls)."""
    keep = (pl.col("stratum_axis") == "all") & (pl.col("split") == "all")
    if "dedup_transfers" in df.columns:
        keep = keep & ~pl.col("dedup_transfers")
    cols = ["variant", "species", "n_calls", "precision", "recall", "fmax"]
    return df.filter(keep).select(cols).with_columns(pl.lit(build).alias("build"))


def main(pilot_csv, august_dir):
    new = overall(pl.read_csv(pilot_csv, infer_schema_length=5000), "0.5.0 exact pilot")
    files = sorted(Path(august_dir).glob("*.parquet"))
    old = overall(
        pl.concat([pl.read_parquet(f) for f in files], how="diagonal_relaxed"), "August build"
    )
    table = pl.concat([old, new]).sort("species", "variant", "build")
    Path("tables").mkdir(exist_ok=True)
    table.write_csv("tables/midi_plus_05_exact_pilot_fmax.csv")

    pf.use_style()
    fig, axs = pf.figure(pf.TWO_COLUMN_MM * 0.75, 45, ncols=2, sharex=True, sharey=True)
    for ax, species in zip(axs, ["mouse", "zebrafish"]):
        for i, (variant, name) in enumerate(SETTINGS.items()):
            rows = table.filter((pl.col("species") == species) & (pl.col("variant") == variant))
            vals = dict(zip(rows["build"], rows["fmax"]))
            if len(vals) == 2:
                ax.plot(list(vals.values()), [i, i], color=pf.GREY, lw=0.6, zorder=1)
            for build, colour, marker in [
                ("August build", OLD, "s"),
                ("0.5.0 exact pilot", NEW, "o"),
            ]:
                if build in vals:
                    ax.plot(
                        vals[build],
                        i,
                        marker,
                        color=colour,
                        ms=4,
                        zorder=2,
                        label=build if i == 1 else None,
                    )
                    side = (
                        dict(ha="left", dx=0.02)
                        if build.startswith("0.5")
                        else dict(ha="right", dx=-0.02)
                    )
                    ax.text(
                        vals[build] + side["dx"],
                        i - 0.28,
                        f"{vals[build]:.2f}",
                        ha=side["ha"],
                        va="center",
                        fontsize=5,
                    )
        ax.axvline(0.10, color="black", lw=0.5, ls=(0, (2, 2)))
        ax.set_title(f"human queries against {species}", fontsize=7, loc="left")
        ax.set_xlabel("Fmax (higher is better)")
        ax.set_xlim(0, 0.75)
    axs[0].set_yticks(range(len(SETTINGS)), list(SETTINGS.values()))
    axs[0].set_ylim(len(SETTINGS) - 0.5, -0.6)
    axs[1].text(0.11, len(SETTINGS) - 0.62, "0.10 cut-off", fontsize=5, va="bottom")
    pf.shared_legend(fig)
    pf.save(fig, "figures/midi_plus_05_exact_pilot_fmax")
    print(table)


if __name__ == "__main__":
    main(*sys.argv[1:3])
