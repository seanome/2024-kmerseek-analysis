import unittest
from swissprot_plan import make_plan
from prepare import RANKS


class SwissProtTests(unittest.TestCase):
    def test_rank_override_and_unavailable_rank(self):
        source = {
            "mouse": {
                "annotate_query": True,
                "annotate_clade": "old",
                "staged_fasta": "original.fasta",
            }
        }
        rows = [
            dict(
                label="mouse",
                excluded_rank=rank,
                status="planned",
                excluded_taxid=str(i + 1),
                excluded_name=rank + " taxon",
            )
            for i, rank in enumerate(RANKS)
        ]
        rows[-1].update(status="unavailable_rank", excluded_taxid="", excluded_name="")
        plan = make_plan(source, rows)
        self.assertEqual(
            plan["order"]["registry"]["mouse"]["annotate_clade"], "order taxon"
        )
        self.assertEqual(
            plan["class"]["registry"]["mouse"]["staged_fasta"], "original.fasta"
        )
        self.assertFalse(plan["subphylum"]["registry"]["mouse"]["annotate_query"])
        self.assertEqual(plan["subphylum"]["unavailable"], ["mouse"])
        self.assertEqual(source["mouse"]["annotate_clade"], "old")
        with self.assertRaises(ValueError):
            make_plan(source, rows[:-1])
        with self.assertRaises(ValueError):
            make_plan(source, rows + [rows[0]])


if __name__ == "__main__":
    unittest.main()
