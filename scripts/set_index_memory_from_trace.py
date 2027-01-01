#!/usr/bin/env python3
"""Fill a settings table's `index_memory_gb` column from a Nextflow trace.

main.nf refuses a full cys-frameworks run whose settings carry no index memory, because
sizing an index from the k-size alone killed three of them: what an index holds follows how
many reference positions share each possible k-mer, and that depends on the alphabet's
letter count as much as on k. On a 209-million-residue reference a 2-letter alphabet at k16
has 65_536 possible k-mers, about 3_200 positions each, the shape of the unmasked cys2 k16
index that was killed at every ask up to 1.4 TB; a 20-letter alphabet at k6 has 64 million,
about 3 positions each, and is an ordinary index. The k-only rule in main.nf gives both the
same 4 GB per unit of reference_scale.

So the number comes from a measured `peak_rss`, here. Point this at the pilot's trace and
it writes, for each setting the pilot indexed, the pilot's peak times `--reference-scale`
times `--safety`, rounded up, with a floor of 32 GB. A setting the trace has no completed
index for keeps whatever ask the table already holds, so re-running this against a second
trace does not throw away what an earlier trace measured; a setting that has never been
measured stays empty, and main.nf then refuses to run it rather than guess. Pass
`--overwrite` to blank the settings this trace has no completed index for instead.

The two factors are assumptions, and the script prints both numbers so they can be checked:

* `--reference-scale` is how many times larger this run's reference is than the trace's.
  Linear is the right first guess for an unmasked alphabet: the pilot's cys_hp3 k9 peaked
  at 46 GB and a full-reference cys_hp3 k9 needed about 1.2 TB, and 46 x 25 = 1150.
  It is wrong by a lot for a masked one: pilot cys2 peaked at 14.4 to 27.1 GB, while a full
  cys2 k16 index peaked at 9.3 GB (Sherlock job 48247581), because the mask removes most of
  a 2-letter sequence. So re-measure against the full run's own trace with
  `--reference-scale 1` once one setting of it has finished, rather than trusting the scale.
* `--safety` is the margin over the predicted peak. 1.3 by default.

Usage:
    python3 scripts/set_index_memory_from_trace.py \\
        --trace pilot-alphabets/cys_frameworks.<date>.trace.txt \\
        --settings tables/cys_frameworks/settings_matched_bits.csv \\
        --reference-scale 25
"""

import argparse
import math
import re
from pathlib import Path

import polars as pl

#: `indexReference`'s tag is "<level>=<excluded> <alphabet> k<ksize>".
TAG = re.compile(r"^\S+=\S+\s+(?P<alphabet>\S+)\s+k(?P<ksize>\d+)$")

#: Nextflow writes peak_rss as a number and a unit, e.g. "9.3 GB", "72.1 MB", "1.2 TB".
RSS = re.compile(r"^(?P<value>[\d.]+)\s*(?P<unit>[KMGT]?B)$")
PER_GB = {"B": 1 / 1024**3, "KB": 1 / 1024**2, "MB": 1 / 1024, "GB": 1.0, "TB": 1024.0}

FLOOR_GB = 32


def peak_gb(text: str) -> float | None:
    match = RSS.match((text or "").strip())
    if not match:
        return None
    return float(match["value"]) * PER_GB[match["unit"]]


def measured(trace: Path) -> dict[tuple[str, int], float]:
    """The largest completed index peak_rss per setting, in GB."""
    rows = pl.read_csv(trace, separator="\t", infer_schema_length=None)
    peaks: dict[tuple[str, int], float] = {}
    for row in rows.iter_rows(named=True):
        if row.get("process") != "indexReference" or row.get("status") != "COMPLETED":
            continue
        tag = TAG.match((row.get("tag") or "").strip())
        gb = peak_gb(row.get("peak_rss"))
        if not tag or gb is None:
            continue
        key = (tag["alphabet"], int(tag["ksize"]))
        peaks[key] = max(peaks.get(key, 0.0), gb)
    return peaks


def existing_ask(row: dict) -> int | None:
    """The ask already in this row, or None where the cell is empty or absent."""
    value = row.get("index_memory_gb")
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    return int(float(value))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--settings", type=Path, required=True)
    parser.add_argument("--reference-scale", type=float, default=25.0)
    parser.add_argument("--safety", type=float, default=1.3)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="blank the settings this trace has no completed index for, instead of "
        "keeping the ask already in the table",
    )
    args = parser.parse_args()

    peaks = measured(args.trace)
    if not peaks:
        raise SystemExit(
            f"{args.trace} has no COMPLETED indexReference row with a peak_rss, so there is "
            "nothing to read. A killed index reports no peak: look at .command.err for "
            "'Killed' and give that setting more memory by hand."
        )

    settings = pl.read_csv(args.settings, infer_schema_length=None)
    asks, notes = [], []
    for row in settings.iter_rows(named=True):
        key = (row["alphabet"], int(row["ksize"]))
        gb = peaks.get(key)
        if gb is None:
            # A second trace, taken once one setting of the full run has finished, has a
            # completed index for that one setting only. Blanking the rest would throw
            # away what an earlier trace measured, and main.nf would then refuse the run.
            kept = None if args.overwrite else existing_ask(row)
            asks.append(kept)
            notes.append(
                "kept, not in this trace"
                if kept is not None
                else "no completed index in this trace"
            )
            continue
        ask = max(FLOOR_GB, math.ceil(gb * args.reference_scale * args.safety))
        asks.append(ask)
        notes.append(f"peak {gb:.1f} GB x {args.reference_scale:g} x {args.safety:g}")

    out = settings.with_columns(index_memory_gb=pl.Series(asks, dtype=pl.Int64))
    with pl.Config(tbl_rows=-1, fmt_str_lengths=60, tbl_hide_dataframe_shape=True):
        print(
            out.select("alphabet", "ksize", "index_memory_gb").with_columns(
                how=pl.Series(notes)
            )
        )
    filled = sum(a is not None for a in asks)
    from_trace = sum(note.startswith("peak ") for note in notes)
    print(
        f"\n{filled} of {out.height} settings have an ask ({from_trace} measured from this "
        f"trace, {filled - from_trace} kept from the table); "
        f"{out.height - filled} are empty and main.nf will refuse them on a full run."
    )
    if args.dry_run:
        print(f"\n--dry-run: {args.settings} not written")
        return
    out.write_csv(args.settings)
    print(f"\nwrote {args.settings}")


if __name__ == "__main__":
    main()
