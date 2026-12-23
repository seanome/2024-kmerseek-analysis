"""The parity comparator counts any change to or from inf or NaN as beyond float noise.

Added in the code review of PR 269 (2026-12-21): `fill_nan(0.0)` used to turn NaN-vs-number and
inf-vs-number into a difference of 0, so the parity gate could pass when it should fail.
"""
import sys
from pathlib import Path

import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis" / "figure1d-v7" / "bin"))
import compare_parity as cp  # noqa: E402


def frame(values):
    n = len(values)
    d = {k: [f"k{i}" for i in range(n)] if k.endswith("name") else [str(i) for i in range(n)]
         for k in cp.KEY}
    d["query_md5"] = ["m"] * n
    d["region_run_evalue"] = values
    return pl.DataFrame(d, schema={c: pl.Utf8 for c in d})


@pytest.mark.parametrize("rc1, release, beyond", [
    (["NaN"], ["0.5"], 1),
    (["inf"], ["1e300"], 1),
    (["inf"], ["-inf"], 1),
    (["0.001"], ["0.002"], 1),
    (["1.0"], [None], 1),
    (["inf", "NaN", None], ["inf", "NaN", None], 0),
    (["2.0"], ["2.0000000000000004"], 0),
    (["1.0"], ["1.00000000001"], 1),  # 1e-11 of its size: over the 1e-12 tolerance
    (["1.0"], ["1.0000000000005"], 0),  # 5e-13: under it
    (["1e-300"], ["1.00000000001e-300"], 1),  # relative, not absolute
])
def test_beyond_float_noise(rc1, release, beyond):
    out = cp.compare(frame(rc1), frame(release))
    field = out["fields"]["region_run_evalue"]
    assert field.get("n_beyond_tol", 0) == beyond
    assert ("region_run_evalue" in out["fields_differing_beyond_float_noise"]) == (beyond > 0)
