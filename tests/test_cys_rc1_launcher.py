"""Exercise the actual launcher with harmless commands, including on Bash 4.2."""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class LauncherTest(unittest.TestCase):
    def run_mode(self, mode, failure=0, resume=False):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            launch = root / "launch with spaces"
            launch.mkdir()
            binary = root / "bin"
            binary.mkdir()
            scratch = root / "scratch"
            image = (
                scratch / "apptainer-cache/docker.io-olgabot-kmerseek-0.6.0-rc1-py.img"
            )
            image.parent.mkdir(parents=True)
            image.write_text("test fixture, not a container")
            for name, body in {
                "module": "exit 0",
                "apptainer": "echo 'kmerseek 0.6.0'",
                "tmux": "exit 0",
                "nextflow-test": 'printf "%s\\0" "$@" > "$CAPTURE"; echo nextflow-test; exit "$NF_EXIT"',
            }.items():
                path = binary / name
                path.write_text("#!/bin/bash\n" + body + "\n")
                path.chmod(0o755)
            hits = launch / "results/kmerseek"
            hits.mkdir(parents=True)
            for k in (12, 16, 20, 24, 28):
                (hits / ("phylum.Cnidaria.cys2.k%s.hits.csv" % k)).write_text(
                    "region_evalue\n0.01\n"
                )
            env = dict(
                os.environ,
                PATH=str(binary) + os.pathsep + os.environ["PATH"],
                SCRATCH=str(scratch),
                NF_IN_TMUX="1",
                NF_SOCKET="unused",
                NF=str(binary / "nextflow-test"),
                NF_EXIT=str(failure),
                NF_RESUME="1" if resume else "0",
                CAPTURE=str(root / "arguments"),
            )
            result = subprocess.run(
                [
                    "/bin/bash",
                    str(ROOT / "scripts/cys-rc1/head.sh"),
                    str(ROOT),
                    str(launch),
                    mode,
                ],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            self.assertEqual(result.returncode, failure, result.stdout.decode())
            self.assertEqual(
                (launch / "workflow.exitcode").read_text().strip(), str(failure)
            )
            self.assertIn("nextflow-test", (launch / "workflow.log").read_text())
            return (root / "arguments").read_bytes().decode().rstrip("\0").split("\0")

    def test_full_has_no_optional_arguments(self):
        args = self.run_mode("cys2")
        self.assertNotIn("--only", args)
        self.assertNotIn("", args)
        self.assertTrue(args[-1].endswith("/launch with spaces/results"))

    def test_pilot_preserves_optional_arguments(self):
        args = self.run_mode("cys2-pilot")
        self.assertEqual(
            args[-6:],
            [
                "--only",
                "Cnidaria",
                "--sample_non_toxins",
                "20000",
                "--queries_per_framework",
                "10",
            ],
        )

    def test_resume_uses_nextflow_flag(self):
        args = self.run_mode("cys2", resume=True)
        self.assertEqual(args[-1], "-resume")
        self.assertNotIn("--resume", args)

    def test_workflow_failure_is_preserved(self):
        self.run_mode("cys2", failure=23)


if __name__ == "__main__":
    unittest.main()
