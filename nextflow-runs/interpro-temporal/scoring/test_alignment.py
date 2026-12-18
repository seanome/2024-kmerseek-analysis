"""Exercise the pinned aligner used in the common projection."""
from importlib.util import find_spec
import unittest

import core


@unittest.skipUnless(find_spec("Bio"), "optional alignment dependency")
class AlignmentTest(unittest.TestCase):
    def test_target_to_query_local_offsets(self):
        hit = {"hits": [{"target": "t", "strength": 100}]}
        targets = {"t": {"sequence": "WWACDEFGHIKWW", "calls": [
            {"acc": "A", "fragments": [[2, 11]], "id": "1"},
            {"acc": "B", "fragments": [[0, 2]], "id": "2"},
        ]}}
        result = core.transfer(hit, targets, "ACDEFGHIK")
        self.assertEqual([c["fragments"] for c in result["calls"]], [[[0, 9]]])
        self.assertEqual(result["calls"][0]["mapped"], 9)
