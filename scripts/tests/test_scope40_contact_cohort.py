"""Run the structural control suite and check both-endpoint exclusion."""
import importlib.util
from pathlib import Path
import subprocess
import sys

BASE = Path(__file__).resolve().parents[1] / "scope40-mechanism"


def test_controls():
    subprocess.run([sys.executable, "-B", "-m", "unittest", "discover", "-s",
                    str(BASE)], check=True)


def test_filter_target_and_keep_all_eligible_query_targets():
    spec = importlib.util.spec_from_file_location("describe", BASE / "cohort/describe.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    labels = {"q": "c.1.1.1", "t": "c.1.2.1", "a": "c.1.1.1", "b": "c.1.1.2"}
    domains = [dict(domain_id=k, scop_id=v) for k, v in labels.items()]
    pairs = [dict(query=q, target=t, q_sccs=labels[q], t_sccs=labels[t], label=level)
             for q, t, level in [("q", "t", "fold"), ("t", "q", "fold"),
                                 ("a", "q", "family"), ("q", "b", "superfamily")]]
    summary, table = mod.summarize(domains, pairs, ["c.1.2"])
    assert summary["jointly_eligible_queries"] == 2
    assert summary["directed_from_eligible_queries"] == 3
    assert summary["retained_directed"] == 2
    assert summary["unordered"] == 3
    assert table == [("c.1.1", 2, 6, 1., 0.)]
