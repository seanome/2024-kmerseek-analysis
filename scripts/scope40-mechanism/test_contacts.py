import random
import unittest

import contacts as c


def domain(distances):
    return {
        "assembly_verified": True,
        "residues": [{"xyz": [[x, 0, 0]], "segment": "A", "complete": True}
                     for x in distances],
        "ligands": [{"ccd": "ATP", "verified": True, "phosphate": ["P"],
                     "xyz": {"P": [0, 0, 0]}}],
    }


class Contacts(unittest.TestCase):
    def setUp(self):
        self.pair = dict(qid="q", tid="t", settings=["test.k2.a"], lengths=[3, 3],
                         fold="c.37", query_sf="c.37.1", target_sf="c.37.2")
        self.trace = dict(verified=True, seeds=[dict(q=0, t=0, k=2, setting="test.k2.a")])
        self.domains = {k: c.geometry(domain([4, 7, 7])) for k in ("q", "t")}

    def score(self):
        return c.score(self.pair, self.trace, self.domains)

    def test_offset(self):
        self.assertEqual(self.score()["scores"]["4.0"], [1, .25])
        self.assertEqual(self.score()["scores"]["3.5"], [0, 0])
        self.domains["t"] = c.geometry(domain([8, 4, 7]))
        self.assertEqual(self.score()["scores"]["4.0"], [0, .25])

    def test_duplicate_occurrence(self):
        first = self.score()
        self.trace["seeds"] *= 2
        self.assertEqual(first, self.score())

    def test_missing(self):
        self.trace["verified"] = False
        self.assertEqual(self.score()["status"], "missing_trace")
        self.trace["verified"] = True
        self.domains["q"][1] = None
        self.assertEqual(self.score()["status"], "unobservable_or_discontinuous_seed")

    def test_chain_break(self):
        self.domains["t"][1] = ("B", 4)
        self.assertEqual(self.score()["status"], "unobservable_or_discontinuous_seed")

    def test_fixed_eligibility(self):
        self.assertIsNotNone(c.geometry(domain([5])))
        self.assertIsNone(c.geometry(domain([5.1])))
        d = domain([4])
        d["ligands"][0]["ccd"] = "PO4"
        self.assertIsNone(c.geometry(d))
        d = domain([4])
        d["ligands"][0]["phosphate"].append("O")
        self.assertIsNone(c.geometry(d))

    def test_disallow_sole_placement(self):
        for side in self.domains.values():
            side[2] = None
        self.assertEqual(self.score()["status"], "no_alternative_placement")

    def test_exclusions(self):
        row = dict(self.pair, **self.score())
        for name in c.DOMINANT:
            row["target_sf"] = name
            self.assertFalse(c.summarize([row], 4.0, (name,))["available"])
        self.assertEqual(c.summarize([row], 4.0, ())["difference"], .75)
        self.assertIsNone(c.summarize([row], 4.0, ())["interval"])

    def test_large_product(self):
        a = c.sample_indices(10**24, random.Random(7))
        self.assertEqual(len(set(a)), 1000)
        self.assertEqual(a, c.sample_indices(10**24, random.Random(7)))

    def test_block_weights(self):
        row = dict(self.pair, **self.score())
        other = dict(row, fold="a.1", scores={"4.0": [0, .75]})
        result = c.summarize([row, row, other], 4.0, ())
        self.assertEqual(result["difference"], .25)
        self.assertEqual(result["interval"], [-.75, .75])
        self.assertEqual(result["replicates"], 2000)


if __name__ == "__main__":
    unittest.main()
