import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import temporal_audit as a


def lineage():
    return dict(exclude="4", aliases={"5": "4"}, queries={"q": "abc"},
                references=[dict(id=s, hash=h, lineage=l, resolved=True, families=[s])
                            for s, h, l in [("a", "x", ["1", "5"]), ("b", "y", ["2"]),
                                            ("c", "abc", ["3"]), ("d", "d", [])]],
                cleaned=["b"], index_reference_sha256=a.digest([("b", "y")]))


def timing():
    trial = dict(n=1, method="diamond", rep=1, job="A", query_hash=a.digest(["q"]),
                 protocol_hash="p", status="COMPLETED", cached=False, calls_hash="d",
                 elapsed=900, cores=4, environment="e", verified_caps=True, queue=12,
                 cpu=1300, rss="4GiB", rss_scope="parent", disk_bytes=100)
    return dict(queries={"q": 128}, environment="e", protocol_hash="p", cores=4,
                runs=[trial, dict(trial, method="ips6_pfam", job="B", calls_hash="i")],
                increments={"1/ips6_pfam/diamond": dict(hashes=["i", "d"],
                                                        new_confirmed_ids=["x", "y"])})


def evidence():
    row = dict.fromkeys(a.SCHEMA, "demo")
    row.update(available=True, eligible_ids=["x", "y"], recovered_ids=["y"],
               denominator=2, numerator=1, value=0.5, n_instances=2, target_mya_to_human=None)
    return dict(results=[row])


class Audit(unittest.TestCase):
    def test_lineage(self):
        qc = a.clade(lineage())
        self.assertEqual([r["reason"] for r in qc["lineage_qc"]],
                         ["excluded", "keep", "query_duplicate", "unknown"])
        self.assertEqual(sum(r["lost"] for r in qc["family_support"]), 3)

    def test_leak(self):
        with self.assertRaises(ValueError):
            a.clade(dict(lineage(), cleaned=["a", "b"]))
        with self.assertRaises(ValueError):
            a.clade(dict(lineage(), index_reference_sha256="stale"))

    def test_units(self):
        self.assertEqual(a.seconds("1-00:01:10"), 86470)
        self.assertEqual(a.memory("1.5GiB"), 3*2**29)
        self.assertEqual(a.memory("3MB"), 3000000)
        self.assertEqual(a.memory("2K"), 2048)

    def test_accounting(self):
        gain = a.cost(timing())["increments"][0]
        self.assertEqual(gain["combined_h"], 2)
        self.assertEqual(gain["confirmed_per_added_h"], 2)

    def test_exclusions(self):
        for change in [dict(cached=True), dict(status="FAILED"), dict(cores=17)]:
            data = timing()
            data["runs"][0].update(change)
            self.assertFalse(a.cost(data)["increments"])

    def test_replicates(self):
        data = timing()
        data["runs"].append(dict(data["runs"][0], rep=2, job="C", calls_hash="z"))
        with self.assertRaises(ValueError):
            a.cost(data)

    def test_collision(self):
        data = evidence()
        data["results"].append(dict(data["results"][0], variant="other"))
        out = a.integrity(data)
        self.assertFalse(out["results_long"])
        self.assertEqual(len(out["results_extended"]), 2)

    def test_missing(self):
        data = evidence()
        data["results"][0].update(available=False)
        with self.assertRaises(ValueError):
            a.integrity(data)

    def test_duplicate(self):
        data = evidence()
        data["results"][0]["eligible_ids"].append("x")
        with self.assertRaises(ValueError):
            a.integrity(data)

    def test_oracle(self):
        self.assertEqual(a.brute_match({"a": ["x", "y"], "b": ["x"]}), 2)

    def test_cli(self):
        with tempfile.TemporaryDirectory() as parent:
            src = Path(parent) / "input.json"
            for stage, data in [("09", lineage()), ("10", timing()), ("11", evidence())]:
                src.write_text(json.dumps(data))
                out = Path(parent) / stage
                result = subprocess.run([sys.executable, a.__file__, stage, str(src), str(out)],
                                        check=True, capture_output=True)
                for name, count in json.loads(result.stdout).items():
                    self.assertEqual(len((out / (name+".tsv")).read_text().splitlines()), count+1)


if __name__ == "__main__":
    unittest.main()
