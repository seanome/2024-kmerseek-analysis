import importlib.util
import json
from pathlib import Path
import pytest
from test_validation import valid, run

spec=importlib.util.spec_from_file_location('discard_regions',Path(__file__).with_name('discard_regions.py'))
cleanup=importlib.util.module_from_spec(spec);spec.loader.exec_module(cleanup)


def test_cleanup_retains_results_and_is_idempotent(valid):
    launch=valid[0];run(valid)
    saved=cleanup.discard(launch)
    assert saved['deleted'] and len(saved['files'])==2
    assert (launch/'results/all_domain_metrics.parquet').exists()
    assert not list((launch/'results/kmerseek').glob('*.regions.parquet'))
    assert cleanup.discard(launch)==saved


def test_changed_scores_prevent_deletion(valid):
    launch=valid[0];run(valid)
    (launch/'results/all_domain_metrics.parquet').write_text('changed')
    with pytest.raises(AssertionError):cleanup.discard(launch)
    assert len(list((launch/'results/kmerseek').glob('*.regions.parquet')))==2


def test_partial_cleanup_can_resume(valid):
    launch=valid[0];run(valid)
    saved=cleanup.discard(launch)
    # An interruption after all unlinks but before writing the completion marker.
    (launch/'region-retention.json').unlink()
    assert cleanup.discard(launch)==saved


def test_foreign_region_symlink_rejected(valid,tmp_path):
    launch=valid[0];run(valid)
    path=next((launch/'results/kmerseek').glob('*.regions.parquet'))
    foreign=tmp_path/'foreign.parquet';foreign.write_bytes(path.read_bytes())
    path.unlink();path.symlink_to(foreign)
    with pytest.raises(AssertionError):cleanup.discard(launch)
    assert foreign.exists()
