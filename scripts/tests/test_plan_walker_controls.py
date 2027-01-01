import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scope40-v060"))
from plan_walker_controls import digest, inventory, search, settings


class Planner(unittest.TestCase):
    def test_protocol(self):
        self.assertEqual(len(settings()),31)
        self.assertEqual(search("gbmr7.k11.c_min_x1.1"),"gbmr7:11:c_min_x1.1")

    def test_inventory(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            file = root / "hits"
            file.write_text("header\n")
            names = settings()
            rows = [dict(setting=s,state="missing",audit="fixture",index="e"*64) for s in names]
            for r in rows[:16]:
                r.update(state="verified",path="hits",sha256=digest(file),completed_queries=15177)
            rows[16].update(state="running",job=123)
            data = dict(rows=rows,version="0.6.0",shuffle_k=2,seed=1,
                        image="a"*64,real_target="b"*64,shuffled_fasta="c"*64)
            self.assertEqual(inventory(names,data,root),sorted(map(search,names[17:])))
            for bad in ("", "A"*64):
                with self.assertRaisesRegex(ValueError,"image is missing or not a 64-character"):
                    inventory(names,dict(data,image=bad),root)
            rows[-1]["state"] = "unknown"
            with self.assertRaises(ValueError):
                inventory(names,data,root)
            rows[-1]["state"] = "missing"
            file.write_text("changed")
            with self.assertRaises(ValueError):
                inventory(names,data,root)
