"""Exercise the standalone comparison on complete and malformed metric tables."""
import os
from pathlib import Path
import subprocess
import sys
import polars as pl

SCRIPT = Path(__file__).resolve().parents[3] / 'docs/midi06-pilot-validation/compare_truth.py'

def test_comparison_rejects_duplicate_and_missing_arm(tmp_path):
    root = tmp_path / '2024-kmerseek-analysis/nextflow-runs/qfo-pfam-region-benchmark/data/midi-plus'
    rows = [dict(species=sp, variant=v, dedup_transfers=d, split='all', stratum_axis='all',
                 truth_set='pfam', n_truth_instances=1, n_reachable_instances=1,
                 transfer_mode='projected', min_overlap=.5, point_semantics='x', interval_semantics='x', fmax=.5)
            for sp in ['mouse', 'zebrafish']
            for v in ['protein20_k5_lcFalse', 'dayhoff6_k9_lcFalse', 'hp_thomas_dill2_k19_lcFalse', 'hp_thomas_dill2_k30_lcFalse']
            for d in [False, True]]
    for version in ['0.5', '0.6']:
        dest = root / f'results-{version}-extend-pilot'
        (dest / 'truth').mkdir(parents=True)
        for name in ['human_domain_truth', 'mouse_domain_map', 'zebrafish_domain_map']:
            pl.DataFrame({'id': ['one']}).write_parquet(dest / 'truth' / f'{name}.parquet')
        pl.DataFrame(rows).write_parquet(dest / 'all_domain_metrics.parquet')
    env = dict(os.environ, SCRATCH=str(tmp_path))
    valid = subprocess.run([sys.executable, str(SCRIPT)], env=env, capture_output=True, text=True)
    assert valid.returncode == 0, valid.stderr
    assert 'MATCHED_COMPARISON_PASS 16' in valid.stdout
    for version in ['0.5', '0.6']:
        pl.DataFrame(rows[:-1] + [rows[0]]).write_parquet(root / f'results-{version}-extend-pilot/all_domain_metrics.parquet')
    bad = subprocess.run([sys.executable, str(SCRIPT)], env=env, capture_output=True, text=True)
    assert bad.returncode != 0
    assert 'duplicate metric keys' in bad.stderr
