import csv
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import polars as pl
import pytest

ROOT = Path(__file__).resolve().parents[2]
BIN = ROOT / "nextflow-runs/qfo-pfam-region-benchmark/bin"
spec = importlib.util.spec_from_file_location("cross_plan", Path(__file__).with_name("plan.py"))
plan = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plan)


def test_real_registry_has_both_directions_and_no_self(tmp_path):
    registry = ROOT / "nextflow-runs/qfo-pfam-region-benchmark/assets/qfo_species.tsv"
    species, pairs = plan.build_plan(registry, tmp_path)
    assert len(species) == 78
    assert len(pairs) == 6006
    keys = {(p["query"], p["target"]) for p in pairs}
    assert len(keys) == 6006
    assert all(q != t and (t, q) in keys for q, t in keys)
    assert not any("botryllus" in key for key in keys)
    assert sum(p["existing_human_run"] for p in pairs) == 9
    assert all(p["scoring_status"].startswith("missing_truth:") for p in pairs)


def test_missing_truth_keeps_search_pair(tmp_path):
    ann = tmp_path / "annotations"
    ann.mkdir()
    registry = ROOT / "nextflow-runs/qfo-pfam-region-benchmark/assets/qfo_species.tsv"
    for r in csv.DictReader(registry.open(), delimiter="\t"):
        if r["label"] != "pnodorum":
            (ann / f"{r['label']}_pfam_domains.parquet").touch()
    _, pairs = plan.build_plan(registry, tmp_path)
    assert len(pairs) == 6006
    assert sum(p["scoring_status"] == "ready" for p in pairs) == 5852


def test_query_truth_and_human_target_are_not_swapped(tmp_path):
    ann = tmp_path / "annotations"
    ann.mkdir()
    for label, acc, family in [("human", "H1", "PF00001"), ("mouse", "M1", "PF00002"), ("ecoli", "E1", "PF00003")]:
        pl.DataFrame(dict(accession=[acc], pfam_id=[family], domain_start=[2],
            domain_end=[15], protein_length=[25], has_position=[True])).write_parquet(ann / f"{label}_pfam_domains.parquet")
    subprocess.run([sys.executable, str(BIN / "build_domain_truth.py"),
        "--annotations", str(ann), "--query-species", "mouse",
        "--truth-out", str(tmp_path / "truth.parquet"), "--map-outdir", str(tmp_path / "maps"),
        "--summary-out", str(tmp_path / "summary.json")], check=True, capture_output=True)
    assert pl.read_parquet(tmp_path / "truth.parquet")["accession"].to_list() == ["M1"]
    assert pl.read_parquet(tmp_path / "maps/human_domain_map.parquet")["accession"].to_list() == ["H1"]
    assert not (tmp_path / "maps/mouse_domain_map.parquet").exists()
    assert json.loads((tmp_path / "summary.json").read_text())["query_species"] == "mouse"


def test_missing_query_truth_fails(tmp_path):
    proc = subprocess.run([sys.executable, str(BIN / "build_domain_truth.py"),
        "--annotations", str(tmp_path), "--query-species", "mouse",
        "--truth-out", str(tmp_path / "truth"), "--map-outdir", str(tmp_path / "maps"),
        "--summary-out", str(tmp_path / "summary")], capture_output=True, text=True)
    assert proc.returncode != 0
    assert "missing query-side annotations" in proc.stderr
