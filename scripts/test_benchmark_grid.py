import csv
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_grid import load_grid
from prepare_benchmark_grid import KINDS, prepare
from run_shared_benchmark import command


def test_every_workflow_receives_identical_pairs(tmp_path):
    expected = set(load_grid())
    assert len(expected) == 224
    assert len({a for a, _ in expected}) == 24
    assert {k for a, k in expected if a == "cys2"} == set(range(12, 29, 2))
    for kind in KINDS:
        out = tmp_path / kind
        prepare(kind, out)
        if kind in ("qfo", "swissprot"):
            value = json.loads(
                (out / "grid.config").read_text().splitlines()[0].split(" = ", 1)[1]
            )
            actual = {(a, int(k)) for a, k in (v.split(":") for v in value.split(","))}
        else:
            delim = "," if kind in ("toxins", "cysteine") else "\t"
            file = out / ("settings.csv" if delim == "," else "settings.tsv")
            rows = list(csv.DictReader(file.open(), delimiter=delim))
            if kind == "scope":
                actual = {
                    (r["alphabet"], int(k))
                    for r in rows
                    for k in r["ksizes"].split(",")
                }
            else:
                actual = {(r["alphabet"], int(r["ksize"])) for r in rows}
            if kind in ("toxins", "cysteine"):
                assert all(r["mask"] == "true" for r in rows if r["alphabet"] == "cys2")
        assert actual == expected, kind


@pytest.mark.parametrize(
    "override",
    [
        "--pairs=protein20:5",
        "--skip_settings",
        "--drop_settings=cys2:12",
        "--settings_only=c_opt",
    ],
)
def test_grid_overrides_are_refused(tmp_path, override):
    with pytest.raises(ValueError, match="Cannot override"):
        command("scope", Path("main.nf"), tmp_path, [override])


def test_cli_parameters_override_old_config(tmp_path):
    cmd = command(
        "time-split",
        Path("main.nf"),
        tmp_path,
        ["-profile", "sherlock", "-c", "old.config"],
    )
    assert cmd.index("--settings") > cmd.index("old.config")
    assert cmd[cmd.index("--skip_settings") + 1] == ""
