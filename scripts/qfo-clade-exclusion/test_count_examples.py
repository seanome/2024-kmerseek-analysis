import gzip
from pathlib import Path
import tempfile
import unittest

from count_examples import count


class CountTests(unittest.TestCase):
    def test_nested_exclusions_and_host_named_virus(self):
        records = (
            "OS   Mus musculus (Mouse).\n"
            "OC   Mammalia; Rodentia; Muridae; Mus.\n//\n"
            "OS   Mus caroli (Ryukyu mouse).\n"
            "OC   Mammalia; Rodentia; Muridae; Mus.\n//\n"
            "OS   Rattus norvegicus (Rat).\n"
            "OC   Mammalia; Rodentia; Muridae; Rattus.\n//\n"
            "OS   Drosophila melanogaster sigma virus.\n"
            "OC   Viruses; Rhabdoviridae.\n//\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.dat.gz"
            with gzip.open(path, "wt") as handle:
                handle.write(records)
            result = count(path)
        self.assertEqual(result["entries"], 4)
        self.assertEqual(
            result["cumulative_proteins_removed"]["mouse"], [1, 2, 3, 3, 3]
        )
        self.assertEqual(result["cumulative_proteins_removed"]["fly"], [0] * 5)
        self.assertEqual(sum(result["excluded_host_named_records"]["fly"].values()), 1)
        self.assertEqual(
            result["additional_organism_records"]["mouse"][1],
            {"Mus caroli (Ryukyu mouse)": 1},
        )


if __name__ == "__main__":
    unittest.main()
