"""Prepare measured, bounded resources and every directed pair for the QfO matrix."""
import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
from pathlib import Path
from plan import build_plan
from prepare_pilot import gb, seconds
from size_full import estimate
from storage_gate import free_gb

IMAGE='docker.io/olgabot/kmerseek@sha256:f7fc3df48e1cb434e41a8b67d5031c32e01c6f68435761937201bfb10371c7a2'

def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

def gate(pilot, job):
    assert (pilot/'validation.status').read_text().strip()=='PASS'
    launch=pilot/'mouse_vs_human'
    report=json.loads((launch/'validation.json').read_text())
    assert report['passed'] and report['search_arms']==len(json.loads(Path(__file__).with_name('settings_scope.json').read_text())) and report['metric_rows']>0
    assert report['validation_job_id']==str(job)
    expected=json.loads((Path(__file__).with_name('settings_scope.json')).read_text())
    assert set(report['region_rows'])=={f'{a}:k{k}' for a,k in expected}
    assert (report['query'],report['target'])==('mouse','human')
    retention=json.loads((launch/'region-retention.json').read_text())
    assert retention['deleted'] and retention['validation_sha256']==sha(launch/'validation.json')
    for name,digest in report['retained_sha256'].items():
        path=launch/name
        assert path.resolve().is_relative_to(launch.resolve())
        assert sha(path)==digest, f'Pilot output changed: {name}'
    provenance=json.loads((launch/'results/cross-species-inputs.json').read_text())
    assert provenance['image']==IMAGE and provenance['pr_same_from']=='region-length-scaled'
    return sha(launch/'validation.json')


def prepare(repo,data,root,history,smoke=False,pilot=None,pilot_job=None,quota=None):
    registry=repo/'nextflow-runs/qfo-pfam-region-benchmark/assets/qfo_species.tsv'
    species,pairs=build_plan(registry,data)
    assert len(species)==78 and len(pairs)==6006
    assert sum(p['scoring_status']!='ready' for p in pairs)==154
    assert all(Path(s['fasta']).is_file() for s in species)
    settings=json.loads((repo/'scripts/qfo06-cross-species/settings_scope.json').read_text())
    pilot_hash=None if smoke else gate(pilot,pilot_job)
    if smoke:
        settings=[['protein20',7],['dayhoff6',11]]
        pairs=[p for p in pairs if (p['query'],p['target']) in
            [('mouse','human'),('mouse','pnodorum'),('pnodorum','mouse'),('pnodorum','human')]]
        assert len(pairs)==4
    stats=estimate(history, settings)
    sizes={s['label']:Path(s['fasta']).stat().st_size for s in species}
    anchor=sizes['mouse']*sizes['human']
    groups={a:[[b,k] for b,k in settings if b==a] for a,k in settings}
    measured=[r for r in history['tasks'] if r['status']=='COMPLETED']
    assert all(r['status'] in ('COMPLETED','CACHED') for r in history['tasks'])
    search_rows=[r for r in measured if r['process']=='kmerseekSearch']
    search_base=max(max(gb(r['memory']),2*gb(r['peak_rss'])) for r in search_rows)
    score_rows=[r for r in measured if r['process']=='scoreDomainCalls']
    score_base=max(max(gb(r['memory']),2*gb(r['peak_rss'])) for r in score_rows)
    query_index={s['label']:s for s in species}
    jobs=[]
    for pair in pairs:
        q,t=pair['query'],pair['target'];product=sizes[q]*sizes[t]
        search_gb=math.ceil(max(16,search_base*max(sizes[q]/sizes['mouse'],sizes[t]/sizes['human']))/8)*8
        score_gb=math.ceil(max(32,score_base*product/anchor)/8)*8 if pair['scoring_status']=='ready' else 16
        allocated=math.ceil((max(2*search_gb,search_gb+score_gb)+24)/8)*8
        total_seconds=sum(stats['rates'][f'{a}:{k}']['seconds_per_byte_product']*product for a,k in settings)
        # Two concurrent searches, 2x search margin, plus scoring/validation allowance.
        hours=math.ceil(max(2,total_seconds/3600*2+4))
        peak_bytes=max(sum(stats['rates'][f'{a}:{k}']['regions_per_byte_product']*product for a,k in subset) for subset in groups.values())*4
        assert allocated<=1400 and hours<=160, f'Outside available node/time limits: {q}/{t}: {allocated} GB {hours} h'
        task=dict(pair,search_gb=search_gb,score_gb=score_gb,memory_gb=allocated,
            cpus=max(16,math.ceil(allocated/26)),hours=hours,
            peak_disk_gb=math.ceil(peak_bytes/1e9),large=peak_bytes>128e9)
        if smoke:task.update(search_gb=40,score_gb=96,memory_gb=120,cpus=12,hours=4)
        jobs.append(task)
    targets=[]
    for label in sorted({p['target'] for p in pairs}):
        s=query_index[label]
        request=math.ceil(max(16,stats['history']['max_index_search_prior_ask_gb']*sizes[label]/sizes['human'])/8)*8
        if smoke:request=40
        targets.append(dict(label=label,fasta=s['fasta'],fasta_sha256=sha(s['fasta']),fasta_bytes=sizes[label],
            annotation_sha256=sha(s['annotation']) if Path(s['annotation']).exists() else None,
            memory_gb=request+8, index_gb=request, cpus=max(8,math.ceil((request+8)/26)),hours=6))
    # Limit the worst-case sum of predicted live intermediates, with space for indexes.
    max_large=max((j['peak_disk_gb'] for j in jobs if j['large']),default=1)
    index_reserve_gb = 0
    retained_reserve_gb = 0
    available_gb = None
    if not smoke:
        indexes = list((pilot / 'mouse_vs_human/indexes').glob('*.kmerseek.rocksdb'))
        assert len(indexes) == len(settings)
        measured_index_bytes = sum(f.stat().st_size for d in indexes for f in d.rglob('*') if f.is_file())
        index_reserve_gb = measured_index_bytes / 1e9 * sum(sizes.values()) / sizes['human'] * 2
        available_gb = free_gb(quota)
        results = pilot / 'mouse_vs_human/results'
        kept = [f for f in results.rglob('*') if f.is_file() and
                not f.name.endswith(('.regions.parquet', '.calls.parquet'))]
        truth_bytes = sum(f.stat().st_size for f in kept if 'truth' in f.relative_to(results).parts)
        other_bytes = sum(f.stat().st_size for f in kept if 'truth' not in f.relative_to(results).parts)
        # Truth is repeated in each alphabet launch. Other outputs partition by
        # settings; allow work copies and a second factor of two for extrapolation.
        scaling = sum(max(sizes[p['query']]/sizes['mouse'],sizes[p['target']]/sizes['human']) for p in pairs)
        retained_reserve_gb = max(1000, (truth_bytes*len(groups)*sum(p['scoring_status']=='ready' for p in pairs)+other_bytes*scaling)*4/1e9)
        disk_budget = min(50000, available_gb * .75 - index_reserve_gb - 8192 - retained_reserve_gb)
        assert disk_budget >= max_large, 'Insufficient quota for the largest pair plus retained outputs'
    else:
        disk_budget=50000
    large_slots=min(32,max(1,math.floor(disk_budget/max_large)))
    small_slots=64
    result=dict(code_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip(),repo=str(repo),data=str(data),root=str(root),image=IMAGE,
        image_file=str(Path(os.environ.get('SCRATCH','/missing'))/'apptainer-cache'/
            'docker.io-olgabot-kmerseek@sha256-f7fc3df48e1cb434e41a8b67d5031c32e01c6f68435761937201bfb10371c7a2.img'),
        settings=settings,targets=targets,pairs=jobs,smoke=smoke,
        pilot_validation_sha256=pilot_hash,registry_sha256=sha(registry),
        resource_summary=dict(history_tasks=len(measured),search_base_gb=search_base,score_base_gb=score_base,
            max_pair_gb=max(j['memory_gb'] for j in jobs),max_pair_hours=max(j['hours'] for j in jobs),
            large_slots=large_slots,small_slots=small_slots,
            intermediate_budget_gb=large_slots*max_large+small_slots*128,
            index_reserve_gb=index_reserve_gb,retained_reserve_gb=retained_reserve_gb,available_group_scratch_gb=available_gb,
            model='Largest successful ask or twice measured peak, scaled by FASTA sizes. Region disk estimate uses four times the largest alphabet group. Runtime uses twice serial search projection plus four hours.'))
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('repo','data','root','history','out'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--quota',type=Path);p.add_argument('--smoke',action='store_true');p.add_argument('--pilot',type=Path);p.add_argument('--pilot-job')
    a=p.parse_args()
    result=prepare(a.repo.resolve(),a.data.resolve(),a.root.resolve(),json.loads(a.history.read_text()),a.smoke,a.pilot,a.pilot_job,a.quota.read_text() if a.quota else None)
    a.out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result['resource_summary'],indent=2))
