"""Reject incomplete or duplicate matrix receipts before reporting completion."""
import hashlib
import json
import sys
from pathlib import Path

def summarize(plan,root):
    expected={(p['query'],p['target']):p for p in plan['pairs']}
    records=[json.loads(p.read_text()) for p in root.glob('pairs*/*/pair-receipt.json')]
    if not records:records=[json.loads(p.read_text()) for p in root.glob('pairs*/pair-receipt.json')]
    actual={(r['query'],r['target']):r for r in records}
    assert len(records)==len(actual)==len(expected) and set(actual)==set(expected)
    for key,r in actual.items():
        assert r['settings']==len(plan['settings']) and r['scoring_status']==expected[key]['scoring_status']
        assert sum(g['search_arms'] for g in r['groups'])==len(plan['settings'])
        for group in r['groups']:
            assert hashlib.sha256(Path(group['validation']).read_bytes()).hexdigest()==group['sha256']
    return dict(pairs=len(records),settings=len(plan['settings']),searches=sum(r['settings'] for r in records),
        scored_pairs=sum(r['scoring_status']=='ready' for r in records),
        unavailable_pairs=sum(r['scoring_status']!='ready' for r in records),passed=True)

if __name__=='__main__':
    plan,root,out=map(Path,sys.argv[1:]);out.write_text(json.dumps(summarize(json.loads(plan.read_text()),root),indent=2)+'\n')
