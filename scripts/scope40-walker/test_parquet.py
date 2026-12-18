"""Check Parquet ingestion against an actual miniature hit list."""
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import walker


@unittest.skipUnless(find_spec("pyarrow"), "PyArrow is required for Parquet")
class TestParquet(unittest.TestCase):
    def test_parquet(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "fixture.parquet"
            pq.write_table(pa.table({
                "query_domain": ["q", "t", "t"],
                "target_domain": ["t", "q", "q"],
                "region_evalue": [None, 2., 1.],
            }), path, row_group_size=1)
            parts = walker.batches(path, {}, "region_evalue", {"q": 0, "t": 1})
            result = walker.matrix(parts, 2, False)
            self.assertEqual(result[1, 0], 1.)
            self.assertTrue(np.isinf(result[0, 1]))
            self.assertTrue(np.isnan(result[0, 0]))
