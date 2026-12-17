"""Discard only this completed run's region intermediates after checking retained outputs."""
import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def discard(launch):
    launch = launch.resolve()
    report = json.loads((launch / 'validation.json').read_text())
    assert report['passed'] and report['validator_version'] >= 2
    retained = report['retained_sha256']
    if report.get('scoring_status') == 'missing_truth':
        assert 'results/scoring-unavailable.json' in retained
        records = json.loads((launch / 'results/scoring-unavailable.json').read_text())
        assert len(records) == report['search_arms']
        assert all(r['scoring_status'] == 'missing_truth' and r['fmax'] is None for r in records)
    else:
        assert 'results/all_domain_metrics.parquet' in retained
    for relative, expected in retained.items():
        path = launch / relative
        assert path.resolve().is_relative_to(launch)
        assert digest(path) == expected, f'Retained output changed: {relative}'
    marker = launch / 'region-retention.json'
    if marker.exists():
        saved = json.loads(marker.read_text())
        assert saved['validation_sha256'] == digest(launch / 'validation.json')
        return saved
    audit = launch / 'region-retention-prepared.json'
    if audit.exists():
        saved = json.loads(audit.read_text())
        assert saved['validation_sha256'] == digest(launch / 'validation.json')
        entries = saved['files']
    else:
        paths = [launch / x for x in report['regions']]
        paths += [launch / x for x in report.get('call_intermediates', {})]
        # Compressed CSVs can remain in work after Parquets move to storeDir.
        paths += sorted((launch / 'work').glob('*/*/*.regions.csv.zst'))
        if report.get('call_intermediates'):
            paths += sorted((launch / 'work').glob('*/*/*.calls.parquet'))
        entries = []
        for path in paths:
            assert not path.is_symlink(), f'Refusing symlink deletion: {path}'
            assert path.resolve().is_relative_to(launch)
            assert path.name.endswith(('.regions.parquet', '.regions.csv.zst', '.calls.parquet'))
            entries.append(dict(path=str(path.relative_to(launch)), bytes=path.stat().st_size, sha256=digest(path)))
        assert len(report['regions']) == report['search_arms']
        saved = dict(validation_sha256=digest(launch / 'validation.json'), files=entries,
                     bytes=sum(x['bytes'] for x in entries), deleted=False)
        audit.write_text(json.dumps(saved, indent=2)+'\n')
    # Verify every remaining file before removing any. A saved preparation record
    # makes interrupted cleanup recoverable without rerunning the searches.
    for entry in entries:
        path = launch / entry['path']
        assert path.resolve().is_relative_to(launch) and not path.is_symlink()
        assert path.name.endswith(('.regions.parquet', '.regions.csv.zst', '.calls.parquet'))
        if path.exists():
            assert digest(path) == entry['sha256'], f"Region changed: {path}"
    for entry in entries:
        (launch / entry['path']).unlink(missing_ok=True)
    saved['deleted'] = True
    marker.write_text(json.dumps(saved, indent=2)+'\n')
    return saved


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('launch', type=Path)
    print(json.dumps(discard(p.parse_args().launch)))
