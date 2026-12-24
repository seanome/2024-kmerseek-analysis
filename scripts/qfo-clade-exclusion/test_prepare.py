import unittest
from prepare import RANKS, lineage, make_rows


class ExclusionTests(unittest.TestCase):
    def setUp(self):
        self.nodes = {
            11: (10, "strain"),
            10: (20, "species"),
            20: (30, "genus"),
            30: (40, "family"),
            40: (50, "order"),
            50: (60, "class"),
            60: (1, "subphylum"),
        }
        self.names = {n: f"taxon {n}" for n in self.nodes}
        self.registry = [
            dict(label="test", taxon="11", proteome="UP0001", subdir="Bacteria"),
            dict(label="botryllus", taxon="999", proteome="BOTSCH2026"),
        ]

    def test_strain_resolves_order_and_class(self):
        rows = make_rows(self.registry, self.nodes, self.names, expected=1)
        self.assertEqual([r["excluded_rank"] for r in rows], list(RANKS))
        self.assertEqual([r["excluded_taxid"] for r in rows], [40, 50, 60])
        self.assertEqual(rows[0]["query_fasta"], "Bacteria/UP0001_11.fasta")

    def test_missing_rank_is_not_replaced_by_a_neighbour(self):
        self.nodes[40] = (50, "no rank")
        rows = make_rows(self.registry, self.nodes, self.names, expected=1)
        self.assertEqual(rows[0]["status"], "unavailable_rank")
        self.assertEqual(rows[0]["excluded_taxid"], "")

    def test_shared_clade_reuses_model(self):
        self.nodes[12] = (20, "species")
        self.names[12] = "other species"
        self.registry.append(
            dict(label="other", taxon="12", proteome="UP0002", subdir="Bacteria")
        )
        rows = make_rows(self.registry, self.nodes, self.names, expected=2)
        self.assertEqual(rows[0]["model_key"], rows[3]["model_key"])
        self.assertEqual(rows[1]["model_key"], rows[4]["model_key"])

    def test_unknown_taxon_and_cycle_fail(self):
        with self.assertRaises(ValueError):
            lineage(999, self.nodes)
        self.nodes[50] = (11, "class")
        with self.assertRaises(ValueError):
            lineage(11, self.nodes)

    def test_merged_taxon_preserves_original_fasta_name(self):
        self.registry[0]["taxon"] = "99"
        rows = make_rows(
            self.registry, self.nodes, self.names, expected=1, merged={99: 11}
        )
        self.assertEqual(rows[0]["excluded_taxid"], 40)
        self.assertEqual(rows[0]["query_fasta"], "Bacteria/UP0001_99.fasta")
        with self.assertRaises(ValueError):
            lineage(99, self.nodes, {99: 98, 98: 99})

    def test_wrong_count_and_duplicate_fail(self):
        with self.assertRaises(ValueError):
            make_rows(self.registry, self.nodes, self.names)
        self.registry.append(self.registry[0])
        with self.assertRaises(ValueError):
            make_rows(self.registry, self.nodes, self.names, expected=2)


if __name__ == "__main__":
    unittest.main()
