"""Run pipeline helpers and render task commands; never execute a search locally."""

import base64
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import pytest

PIPELINE = Path(__file__).resolve().parents[1]
SOURCE = (PIPELINE / "main.nf").read_text()
PREFIX = SOURCE.split("// ---- processes ")[0]
sys.path.insert(0, str(PIPELINE / "tools"))
import measure_cys2_resources as resources


def literal(text):
    return (
        "new String('"
        + base64.b64encode(text.encode()).decode()
        + "'.decodeBase64(), 'UTF-8')"
    )


def groovy(code, overrides=None):
    java = os.environ.get(
        "JAVA_FOR_GROOVY", "/Users/olga/anaconda3/envs/nf-core-v2/lib/jvm/bin/java"
    )
    jar = os.environ.get(
        "GROOVY_TEST_JAR",
        "/Users/olga/.nextflow/framework/25.04.7/nextflow-25.04.7-one.jar",
    )
    if shutil.which("groovy"):
        command = ["groovy"]
    elif Path(java).exists() and Path(jar).exists():
        command = [java, "-cp", jar, "groovy.ui.GroovyMain"]
    else:
        pytest.skip("Groovy unavailable; set JAVA_FOR_GROOVY and GROOVY_TEST_JAR")
    setup = f"""def params = [:]
def projectDir = {json.dumps(str(PIPELINE))}
def binding = new Binding([params: params, projectDir: projectDir,
    file: {{ p -> new File(p.toString()) }},
    error: {{ m -> throw new IllegalArgumentException(m.toString()) }}])
def script = new GroovyShell(binding).parse({literal(PREFIX)})
script.run()
params.putAll(new groovy.json.JsonSlurper().parseText({json.dumps(json.dumps(overrides or {}))}))
{code}
"""
    # A real file avoids Groovy treating /dev/stdin as an empty script.
    with tempfile.NamedTemporaryFile(mode="w", suffix=".groovy") as handle:
        handle.write(setup)
        handle.flush()
        result = subprocess.run(command + [handle.name], text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    return result.stdout


def params(ksizes=""):
    return {
        "settings": str(PIPELINE / "assets/settings_cys2.tsv"),
        "ksizes": ksizes,
        "remove_low_complexity": True,
        "pr_same_from": "region-length-scaled",
        "cys2_resource_asks": str(PIPELINE / "assets/resources_cys2_pilot.tsv"),
    }


def test_resolve_actual_settings_and_preserve_default_grid():
    groovy(
        """def pairs = script.resolvePairs()
assert pairs.size() == 5
assert pairs*.getAt(1) == [12,16,20,24,28]
assert pairs.every { it[0] == 'cys2' && it[2] == [['exact',''],['c2','2.000']] }
""",
        params(),
    )
    groovy("""def pairs = script.resolvePairs()
assert pairs*.getAt(0).unique().size() == 23
assert !pairs.any { it[0] == 'cys2' }
assert pairs.any { it[0] == 'hp_pbotc_1st_ed_hpc3' }
assert script.lowComplexityFlag() == ''
assert script.indexName('protein20', 5) == 'scope40.protein20.k5.kmerseek.rocksdb'
""")


def test_mask_identity_and_first_asks():
    groovy(
        """assert script.resolvePairs().size() == 1
assert script.lowComplexityFlag() == '--remove-low-complexity true'
assert script.indexName('cys2',28).endsWith('.pr-same-from-region-length-scaled.nolowcomplexity.kmerseek.rocksdb')
assert script.askFor('kmerseekIndex','cys2',28,'peak_gb',8,1) == 64
assert script.timeFor('searchAndScore','cys2',28,1) == '4h'
assert script.askFor('searchAndScore','cys2',28,'peak_gb',4,10) == 500
try { script.cys2Ask('kmerseekIndex',12); assert false } catch (IllegalArgumentException expected) {}
params.remove_low_complexity = false
try { script.cys2Ask('kmerseekIndex',28); assert false } catch (IllegalArgumentException expected) {}
""",
        params("28"),
    )


def render_task(name, overrides):
    body = (
        SOURCE.split(f"process {name} {{", 1)[1]
        .split("    script:\n", 1)[1]
        .split("    stub:\n", 1)[0]
    )
    # Evaluate the exact script block as a method of the same script that owns the helpers.
    return groovy(f"""def block = {literal(body)}
def taskScript = new GroovyShell(binding).parse({literal(PREFIX)} + '\\ndef renderTask() {{\\n' + block + '\\n}}')
taskScript.run()
params.putAll(new groovy.json.JsonSlurper().parseText({json.dumps(json.dumps(overrides))}))
['alphabet':'cys2', 'ksize':28, 'penalties':['2.000'], 'penalty':'2.000',
 'setting':'c2', 'fasta':'scope.fa', 'index':'masked.rocksdb', 'domains':'domains.tsv',
 'ref_rocx':'foldseek.rocx', 'utils':'utils.py', 'identity':'identity.tsv'].each {{ k,v -> taskScript.setProperty(k,v) }}
print taskScript.renderTask()
""")


def test_actual_task_commands_apply_mask_to_index_and_search():
    index = render_task("kmerseekIndex", params("28"))
    search = render_task("searchAndScore", params("28"))
    assert "--remove-low-complexity --extend-mismatch-penalty" in index
    assert "--remove-low-complexity true" not in index
    assert "--remove-low-complexity true" in search
    assert "--ka-queries 500" in index
    assert "--extend-mismatch-penalty 2.000" in search
    assert ".nolowcomplexity.kmerseek.rocksdb" in index


def test_make_targets_generate_separate_commands():
    for target, ks, suffix in (
        ("run-v060-cys2-pilot-sbatch", "28", "-pilot"),
        ("run-v060-cys2-sbatch", "12,16,20,24,28", ""),
    ):
        result = subprocess.run(
            ["make", "-n", target, "SCOPE_DIR=/tmp/scope-cys2-test", "NEXTFLOW=echo"],
            cwd=PIPELINE,
            text=True,
            capture_output=True,
            check=True,
        )
        commands = result.stdout
        assert f"--ksizes {ks}" in commands
        assert "--remove_low_complexity true" in commands
        assert "measure_cys2_resources.py" in commands
        assert f"results-scope40-alphabet-ksize-v060-cys2{suffix}" in commands
        assert (
            f"--cys2_resource_asks {PIPELINE}/runs/v060-cys2{suffix}/resources_measured.tsv"
            in commands
        )
        assert "--settings_only exact,c2" in commands


def test_missing_full_asks_mask_and_ceiling_fail(tmp_path):
    base = PIPELINE / "assets/resources_cys2_pilot.tsv"
    with pytest.raises(ValueError, match="documented first asks"):
        resources.read_asks(base, {12, 16, 20, 24, 28})
    asks = resources.read_asks(base, {28})
    asks[("kmerseekIndex", 28)]["memory_gb"] = 501
    with pytest.raises(ValueError, match="ceiling"):
        resources.refresh(asks, [])
    path = tmp_path / "unmasked.tsv"
    path.write_text(base.read_text().replace("\ttrue\t", "\tfalse\t"))
    with pytest.raises(ValueError, match="masked cys2"):
        resources.read_asks(path, {28})


def test_refresh_reads_only_masked_cys2_and_raises_asks(tmp_path):
    trace = tmp_path / "trace.txt"
    with trace.open("w") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(
            [
                "process",
                "tag",
                "status",
                "exit",
                "peak_rss",
                "realtime",
                "memory",
                "time",
            ]
        )
        writer.writerow(
            [
                "searchAndScore",
                "cys2.k28.c2",
                "COMPLETED",
                "0",
                "450 GB",
                "20h",
                "500 GB",
                "24h",
            ]
        )
        writer.writerow(
            [
                "searchAndScore",
                "cys2.k28.nolowcomplexity.exact",
                "COMPLETED",
                "0",
                "50 GB",
                "4h",
                "64 GB",
                "8h",
            ]
        )
        writer.writerow(
            [
                "kmerseekIndex",
                "cys2.k28.nolowcomplexity",
                "FAILED",
                "137",
                "64 GB",
                "1h",
                "64 GB",
                "4h",
            ]
        )
    asks = resources.refresh(
        resources.read_asks(PIPELINE / "assets/resources_cys2_pilot.tsv", {28}), [trace]
    )
    assert asks[("searchAndScore", 28)]["memory_gb"] == 75
    assert asks[("searchAndScore", 28)]["time_h"] == 6
    assert asks[("kmerseekIndex", 28)]["memory_gb"] == 128


@pytest.mark.parametrize("exists", [False, True])
def test_explicit_missing_or_empty_history_fails_before_output(tmp_path, exists):
    history = tmp_path / "external-history"
    if exists:
        history.mkdir()
    out = tmp_path / "asks.tsv"
    result = subprocess.run(
        [
            sys.executable,
            str(PIPELINE / "tools/measure_cys2_resources.py"),
            "--asks",
            str(PIPELINE / "assets/resources_cys2_pilot.tsv"),
            "--ksizes",
            "28",
            "--out",
            str(out),
            "--trace-runs",
            str(history),
        ],
        text=True,
        capture_output=True,
    )
    assert result.returncode != 0
    assert "no trace files in explicit --trace-runs" in result.stderr
    assert not out.exists()


def test_new_local_history_can_be_empty(tmp_path):
    out = tmp_path / "asks.tsv"
    result = subprocess.run(
        [
            sys.executable,
            str(PIPELINE / "tools/measure_cys2_resources.py"),
            "--asks",
            str(PIPELINE / "assets/resources_cys2_pilot.tsv"),
            "--ksizes",
            "28",
            "--out",
            str(out),
            "--optional-trace-runs",
            str(tmp_path / "new-runs"),
        ],
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    assert out.exists()
    result = subprocess.run(
        ["make", "-n", "measure-cys2-resources", "TRACE_RUNS=/external/history"],
        cwd=PIPELINE,
        text=True,
        capture_output=True,
        check=True,
    )
    assert "--trace-runs /external/history" in result.stdout
    assert f"--optional-trace-runs {PIPELINE}/runs" in result.stdout


def write_resource_trace(path, rows):
    with path.open("w") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(
            [
                "process",
                "tag",
                "status",
                "exit",
                "peak_rss",
                "realtime",
                "memory",
                "time",
            ]
        )
        writer.writerows(rows)
    return path


@pytest.mark.parametrize("reverse_order", [False, True])
def test_larger_completed_ask_supersedes_memory_kill(tmp_path, reverse_order):
    rows = [
        [
            "searchAndScore",
            "cys2.k28.nolowcomplexity.c2",
            "FAILED",
            "137",
            "300 GB",
            "1h",
            "300 GB",
            "4h",
        ],
        [
            "searchAndScore",
            "cys2.k28.nolowcomplexity.c2",
            "COMPLETED",
            "0",
            "320 GB",
            "2h",
            "400 GB",
            "8h",
        ],
    ]
    if reverse_order:
        rows.reverse()
    trace = write_resource_trace(tmp_path / "trace.txt", rows)
    asks = resources.refresh(
        resources.read_asks(PIPELINE / "assets/resources_cys2_pilot.tsv", {28}), [trace]
    )
    assert asks[("searchAndScore", 28)]["memory_gb"] == 480
    # A successful exact search says nothing about the extension search's failed ask.
    rows[0 if reverse_order else 1][1] = "cys2.k28.nolowcomplexity.exact"
    write_resource_trace(trace, rows)
    with pytest.raises(ValueError, match="ceiling"):
        resources.refresh(
            resources.read_asks(PIPELINE / "assets/resources_cys2_pilot.tsv", {28}),
            [trace],
        )


def test_larger_completed_time_supersedes_time_limit(tmp_path):
    rows = [
        [
            "searchAndScore",
            "cys2.k28.nolowcomplexity.c2",
            "FAILED",
            "140",
            "30 GB",
            "30h",
            "64 GB",
            "30h",
        ],
        [
            "searchAndScore",
            "cys2.k28.nolowcomplexity.c2",
            "COMPLETED",
            "0",
            "30 GB",
            "31h",
            "64 GB",
            "40h",
        ],
    ]
    trace = write_resource_trace(tmp_path / "trace.txt", rows)
    asks = resources.refresh(
        resources.read_asks(PIPELINE / "assets/resources_cys2_pilot.tsv", {28}), [trace]
    )
    assert asks[("searchAndScore", 28)]["time_h"] == 46.5
    rows[1][1] = "cys2.k28.nolowcomplexity.exact"
    write_resource_trace(trace, rows)
    with pytest.raises(ValueError, match="ceiling"):
        resources.refresh(
            resources.read_asks(PIPELINE / "assets/resources_cys2_pilot.tsv", {28}),
            [trace],
        )
