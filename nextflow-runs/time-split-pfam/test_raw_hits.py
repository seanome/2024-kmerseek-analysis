"""Exercise the actual shell fragment in main.nf with a fake search and the real AWK."""
import gzip
from pathlib import Path
import subprocess
import tempfile
import time
import unittest

HERE = Path(__file__).resolve().parent
HEADER = ("query_name,target_name,region_start,region_end,target_start,target_end,"
          "region_length,region_n_shared_kmers,region_poisson_score,region_tfidf,"
          "region_mean_idf,region_n_mismatches,region_ka_bits,region_evalue,"
          "query_poisson_pvalue\n")
DATA = HEADER + ("q,unlabeled,0,5,0,5,5,2,6,1,2,0,50,1e-8,0.01\n"
                 "q,labeled,0,5,0,5,5,2,4,1,2,0,30,1e-5,0.01\n")


class CaptureTest(unittest.TestCase):
    def check_capture(self, enabled, refused=False):
        source = (HERE / 'main.nf').read_text()
        body = source.split('    kmerseek search --alphabet', 1)[1]
        body = '| tee ' + body.split('| tee ', 1)[1].split('    sleep 1', 1)[0]
        substitutions = dict(capture='raw_hits.csv' if enabled else '', slug='unit',
                             domains='domains.tsv', compact_awk='compact.awk')
        for name, value in substitutions.items():
            body = body.replace('$' + '{' + name + '}', value)
        body = body.replace(chr(92)*2, chr(92)).replace(chr(92)+'$', '$')
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            (root/'compact.awk').write_bytes((HERE/'bin/compact_kmerseek.awk').read_bytes())
            (root/'domains.tsv').write_text('labeled\tPF1\t1\t5\n')
            (root/'unit.log').write_text('no Karlin-Altschul fit' if refused else '')
            producer = '(cat; exit 1)' if refused else 'cat'
            subprocess.run(['bash','-uc','set -o pipefail\n' + producer + ' ' + body],
                           cwd=root, input=DATA, text=True, check=True)
            output = root/'unit.raw.csv.gz'
            self.assertEqual(output.exists(), enabled and not refused)
            if output.exists():
                self.assertEqual(gzip.decompress(output.read_bytes()).decode(), DATA)
            # raw_rows counts data rows only, not the CSV header. The wc runs in a
            # process substitution, so wait for it to finish writing.
            raw_rows = root/'raw_rows.txt'
            for _ in range(50):
                if raw_rows.exists() and raw_rows.read_text().strip():
                    break
                time.sleep(0.1)
            self.assertEqual(raw_rows.read_text().strip(), str(DATA.count('\n') - 1))
            compact = gzip.decompress((root/'unit.transfers.tsv.gz').read_bytes()).decode()
            self.assertNotIn('unlabeled', compact)
            self.assertEqual('PF1' in compact, not refused)

    def test_capture(self):
        self.check_capture(True)

    def test_default(self):
        self.check_capture(False)

    def test_refused(self):
        self.check_capture(True, True)


if __name__ == '__main__':
    unittest.main()
