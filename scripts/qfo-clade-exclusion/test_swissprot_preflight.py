import gzip
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import swissprot_preflight as preflight


class PreflightTests(unittest.TestCase):
    def test_duration_units(self):
        self.assertEqual(preflight.seconds("1d 2h 3m 4s"), 93784)
        self.assertAlmostEqual(preflight.seconds("250ms"), 0.25)

    def test_real_files_and_missing_clade_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "inputs"
            data.mkdir()
            source = root / "code/design/swissprot"
            source.mkdir(parents=True)
            qfo = root / "qfo-source"
            qfo.mkdir()
            (root / "nodes.dmp").write_text(
                "1 | 1 |\n10 | 1 |\n20 | 10 |\n30 | 20 |\n40 | 1 |\n"
            )
            (root / "merged.dmp").write_text("")
            for name, text in [
                (
                    "uniprot_sprot.dat.gz",
                    "ID   X Reviewed;\nOC   Bivalvia; Ostreida.\nOX   NCBI_TaxID=30;\n//\n",
                ),
                ("UP000005408_29159.fasta.gz", ">oyster\nAAA\n"),
            ]:
                with gzip.open(data / name, "wt") as out:
                    out.write(text)
            for rank in ("order", "class", "subphylum"):
                (source / f"registry.{rank}.json").write_text(
                    json.dumps(
                        {
                            "cgigas": {
                                "annotate_query": rank != "subphylum",
                                "annotate_excluded_taxid": (
                                    20 if rank == "order" else 10
                                ),
                                "annotate_clade": (
                                    "Ostreida" if rank == "order" else "Bivalvia"
                                ),
                            }
                        }
                    )
                )
            args = [
                "preflight",
                "--code",
                str(root / "code"),
                "--root",
                str(root),
                "--taxonomy",
                str(root),
                "--qfo",
                str(qfo),
                "--trace-root",
                str(root / "history"),
            ]
            hashes = [
                "9dbe6dee59163d4c47ff450e6923b71c5063f0f8d45503012846e1c439a71fd3",
                "9dab4d1e11d5cd2193f82ca071a3ff00fce72730b910dc6dd110dc3289252830",
                "query-hash",
                "nodes-hash",
                "merged-hash",
            ]
            with patch.object(sys, "argv", args), patch.object(
                preflight, "checksum", side_effect=hashes
            ), patch("builtins.print"):
                preflight.main()
            registry = json.loads((root / "order/registry.json").read_text())
            self.assertEqual(
                registry["cgigas"]["staged_fasta"], "inputs/UP000005408_29159.fasta"
            )
            self.assertEqual(registry["cgigas"]["annotate_clade_rank"], "order")
            self.assertEqual(
                json.loads((root / "preflight.json").read_text())["queries"]["cgigas"][
                    "proteins"
                ],
                1,
            )
            (source / "registry.order.json").write_text(
                json.dumps(
                    {
                        "cgigas": {
                            "annotate_query": True,
                            "annotate_clade": "Absent",
                            "annotate_excluded_taxid": 40,
                        }
                    }
                )
            )
            with patch.object(sys, "argv", args), patch.object(
                preflight, "checksum", side_effect=hashes
            ):
                with self.assertRaisesRegex(ValueError, "Clades absent"):
                    preflight.main()


if __name__ == "__main__":
    unittest.main()
