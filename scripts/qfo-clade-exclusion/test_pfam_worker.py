import unittest
from pfam_worker import descendant, filter_family, parse_family


class PfamTests(unittest.TestCase):
    def setUp(self):
        self.family = parse_family("""# STOCKHOLM 1.0
#=GF AC PF00001.1
#=GS mouse/1-3 AC P00001.1
#=GS fly/1-3 AC P00002.1
mouse/1-3 AA
fly/1-3 AC
mouse/1-3 C
fly/1-3 D
//
""".splitlines(True))
        self.nodes = {10: 20, 20: 1, 30: 40, 40: 1}
        self.taxa = {"P00001.1": 10, "P00002.1": 30}

    def test_interleaved_alignment_and_exact_exclusion(self):
        acc, kept, removed = filter_family(self.family, self.taxa, 20, self.nodes, {})
        self.assertEqual(acc, "PF00001.1")
        self.assertEqual(kept, {"fly/1-3": "ACD"})
        self.assertEqual(removed, 1)

    def test_control_empty_family_and_unknown_mapping(self):
        self.assertEqual(
            len(filter_family(self.family, self.taxa, 0, self.nodes, {})[1]), 2
        )
        mouse_only = ("PF00001.1", {"mouse/1-3": "AAC"}, {"mouse/1-3": "P00001.1"})
        self.assertEqual(
            filter_family(mouse_only, self.taxa, 20, self.nodes, {})[1], {}
        )
        with self.assertRaises(KeyError):
            filter_family(self.family, {}, 20, self.nodes, {})
        with self.assertRaises(ValueError):
            descendant(999, 20, self.nodes, {})

    def test_broad_training_taxon_cannot_be_kept_as_outside_clade(self):
        broad = {"P00001.1": 20, "P00002.1": 30}
        with self.assertRaises(ValueError):
            filter_family(self.family, broad, 10, self.nodes, {})

    def test_merged_ids_and_cycles(self):
        self.assertTrue(descendant(99, 20, self.nodes, {99: 10}))
        with self.assertRaises(ValueError):
            descendant(99, 20, self.nodes, {99: 98, 98: 99})

    def test_incomplete_accession_annotation_fails(self):
        with self.assertRaises(ValueError):
            parse_family(["#=GF AC PF00001.1\n", "mouse AAC\n", "//\n"])


if __name__ == "__main__":
    unittest.main()
