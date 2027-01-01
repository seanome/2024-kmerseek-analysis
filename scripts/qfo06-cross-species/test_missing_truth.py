import json
import pytest
from test_validation import valid, check
from test_retention import cleanup

@pytest.mark.parametrize('missing',['mouse','human','both'])
def test_unscored_searches_keep_null_scores(valid,missing):
    launch,data,registry=valid
    names=['mouse','human'] if missing=='both' else [missing]
    for name in names:(data/'annotations'/f'{name}_pfam_domains.parquet').unlink()
    prov=launch/'results/cross-species-inputs.json';p=json.loads(prov.read_text());p['scoring_status']='missing_truth'
    if 'mouse' in names:p['query_truth_sha256']=None
    if 'human' in names:p['targets'][0]['truth_sha256']=None
    prov.write_text(json.dumps(p))
    (launch/'results/all_domain_metrics.parquet').unlink()
    trace=launch/'test.trace.txt';trace.write_text('\n'.join(line.replace('kmerseekSearch', 'crossSpeciesUnscored:kmerseekSearch') for line in trace.read_text().splitlines() if not line.startswith('aggregateMetrics'))+'\n')
    report=check.validate(launch,'mouse','human',data,registry,unscored=True)
    assert report['scoring_status']=='missing_truth' and report['metric_rows']==0
    # A named search-only workflow has no tasks to emit after every storeDir hit.
    (launch/'resume.trace.txt').write_text(trace.read_text().splitlines()[0]+'\n')
    assert check.validate(launch,'mouse','human',data,registry,unscored=True)['passed']
    rows=json.loads((launch/'results/scoring-unavailable.json').read_text())
    assert len(rows)==2 and all(r['fmax'] is None and r['n_truth_instances'] is None for r in rows)
    assert cleanup.discard(launch)['deleted']
    assert (launch/'results/scoring-unavailable.json').exists()

def test_cannot_skip_available_truth(valid):
    launch,data,registry=valid
    with pytest.raises(AssertionError):check.validate(launch,'mouse','human',data,registry,unscored=True)
