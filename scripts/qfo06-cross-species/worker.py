"""Run one shared-index producer or one query-target pair inside a Slurm allocation."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

NF='/share/software/user/open/nextflow/25.04.7/bin/nextflow'

def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

def write_json(path,value):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)

def container(plan,args):
    binds=','.join(f'{os.environ[x]}:{os.environ[x]}' for x in ('SCRATCH','GROUP_SCRATCH') if os.environ.get(x))
    subprocess.run(['apptainer','exec','--bind',binds,plan['image_file'],'python3',*map(str,args)],check=True)

def config(path,meta,index=False):
    if index:
        mem=meta['index_gb'];allocated=meta['memory_gb']-4
        entries=f"withName: kmerseekIndex {{ cpus=4; memory='{mem} GB'; time='4h'; maxForks=1 }}"
    else:
        allocated=meta['memory_gb']-16
        entries=f"""withName: kmerseekSearch {{ cpus=4; memory='{meta['search_gb']} GB'; time='{meta['hours']}h'; maxForks=2 }}
withName: scoreDomainCalls {{ cpus=2; memory='{meta['score_gb']} GB'; time='{meta['hours']}h'; maxForks=1 }}
withName: domainIdentity {{ cpus=4 }}"""
    text=("process { executor='local'; clusterOptions=''; withName: '.*' { executor='local'; clusterOptions=''; errorStrategy='terminate' }\n"+entries+f"\n}}\nexecutor {{ name='local'; '$local' {{ cpus={max(4,meta['cpus']-4)}; memory='{allocated} GB' }} }}\n")
    # ConfigParserV1 miscompiles multiple selector blocks on compact lines.
    path.write_text(text.replace(';', '\n').replace('{ ', '{\n').replace(' }', '\n}'))

def run_nf(plan,launch,query,target,settings,index_root,meta,entry=None):
    launch.mkdir(parents=True,exist_ok=True)
    for trace in launch.glob('qfo_pfam_region.*.trace.txt'):
        shutil.copyfile(trace,launch/f'history-{time.time_ns()}-{trace.name}')
    cfg=launch/'allocation.config';config(cfg,meta,entry=='crossSpeciesIndexes')
    command=[NF,'run',str(Path(plan['repo'])/'nextflow-runs/qfo-pfam-region-benchmark/main.nf'),
        '-profile','sherlock','-c',str(cfg),'-resume',
        '--cross_species','true','--query_species',query,'--target_species',target,
        '--kmerseek_image',plan['image'],'--kmerseek_unmeasured_penalty','2','--kmerseek_combos',','.join(f'{a}:{k}' for a,k in settings),
        '--kmerseek_extend','true','--skip_baselines','true','--skip_multiqc','true','--skip_metapredict','true',
        '--run_hmmscan','false','--allow_dead_arms','true','--swissprot_dat',str(launch/'NO_SWISSPROT'),
        '--qfo_dir',str(Path(plan['data'])/'qfo'),'--annotations',str(Path(plan['data'])/'annotations'),
        '--structures',str(launch/'NO_STRUCTURES'),'--outdir',str(launch/'results'),
        '--db_cache',str(launch.parent/'cache'),'--kmerseek_index_cache',str(index_root),
        '--pr_same_from','region-length-scaled','--query_set_label',f'full {query} QfO proteome',
        '--cross_readonly_indexes','false' if entry=='crossSpeciesIndexes' else 'true']
    if entry:command+=['-entry',entry]
    env=dict(os.environ,NXF_OPTS='-Xms256m -Xmx3g -XX:ActiveProcessorCount=2',POLARS_MAX_THREADS='2',
        TMPDIR=os.environ.get('L_SCRATCH_JOB',str(launch)))
    subprocess.run(command,cwd=launch,env=env,check=True)

def verify_indexes(receipt,plan,meta):
    assert receipt['image']==plan['image'] and receipt['settings']==plan['settings']
    assert receipt['code_sha']==plan['code_sha']
    names=[Path(i['path']).name for i in receipt['indexes']]
    assert len(names)==len(set(names))
    for a,k in plan['settings']:
        assert sum(n.startswith(f"{meta['label']}.{a}.k{k}.lcfalse.ka-") for n in names)==1
    assert receipt['fasta_sha256']==sha(meta['fasta'])
    assert len(receipt['indexes'])==len(plan['settings'])
    for item in receipt['indexes']:
        path=Path(item['path']);current=(path/'CURRENT').read_text().strip()
        assert current==item['current'] and (path/current).is_file()
        assert (path/'timing.jsonl').is_file()
        assert sha(path.with_name(path.name+'.inputs.json'))==item['provenance_sha256']
        provenance=json.loads(path.with_name(path.name+'.inputs.json').read_text())
        assert provenance['target_sha256']==receipt['fasta_sha256'] and provenance['image']==plan['image']
        assert provenance['pr_same_from']=='region-length-scaled'

def index(plan,target):
    root=Path(plan['root']);meta=next(t for t in plan['targets'] if t['label']==target)
    launch=root/'producers'/target;launch.mkdir(parents=True,exist_ok=True)
    with (launch/'producer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        receipt=launch/'index-receipt.json'
        if receipt.exists():
            saved=json.loads(receipt.read_text());verify_indexes(saved,plan,meta)
        else:
            index_root=root/'indexes'/target
            run_nf(plan,launch,'mouse' if target=='human' else 'human',target,plan['settings'],index_root,meta,'crossSpeciesIndexes')
            dirs=sorted(index_root.glob('*.kmerseek.rocksdb'))
            assert len(dirs)==len(plan['settings'])
            saved=dict(code_sha=plan['code_sha'],target=target,image=plan['image'],settings=plan['settings'],fasta_sha256=sha(meta['fasta']),
                indexes=[dict(path=str(d),current=(d/'CURRENT').read_text().strip(),
                    provenance_sha256=sha(d.with_name(d.name+'.inputs.json'))) for d in dirs])
            verify_indexes(saved,plan,meta);write_json(receipt,saved)
        shutil.copyfile(receipt,Path.cwd()/'index-receipt.json')

def verify_retained(launch):
    report=json.loads((launch/'validation.json').read_text())
    assert report['passed']
    for relative,expected in report['retained_sha256'].items():
        path=launch/relative
        assert path.resolve().is_relative_to(launch.resolve()) and sha(path)==expected
    retention=json.loads((launch/'region-retention.json').read_text())
    assert retention['deleted'] and retention['validation_sha256']==sha(launch/'validation.json')
    return report

def pair(plan,query,target,receipt_path):
    meta=next(p for p in plan['pairs'] if (p['query'],p['target'])==(query,target))
    target_meta=next(t for t in plan['targets'] if t['label']==target)
    verify_indexes(json.loads(Path(receipt_path).read_text()),plan,target_meta)
    base=Path(plan['root'])/'pairs'/f'{query}_vs_{target}';base.mkdir(parents=True,exist_ok=True)
    scripts=Path(plan['repo'])/'scripts/qfo06-cross-species'
    groups={a:[[b,k] for b,k in plan['settings'] if b==a] for a,k in plan['settings']}
    reports=[]
    with (base/'pair.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        identity=dict(code_sha=plan['code_sha'],image=plan['image'],settings=plan['settings'],
            query_sha256=sha(meta['query_fasta']),target_sha256=sha(meta['target_fasta']),
            query_truth_sha256=sha(meta['query_annotation']) if Path(meta['query_annotation']).is_file() else None,
            target_truth_sha256=sha(meta['target_annotation']) if Path(meta['target_annotation']).is_file() else None)
        manifest=base/'pair-inputs.json'
        if manifest.exists():assert json.loads(manifest.read_text())==identity, 'Pair inputs changed'
        else:write_json(manifest,identity)
        for alphabet,settings in groups.items():
            launch=base/alphabet;launch.mkdir(parents=True,exist_ok=True)
            if not (launch/'region-retention.json').exists():
                if not (launch/'region-retention-prepared.json').exists():
                    unscored=meta['scoring_status']!='ready'
                    run_nf(plan,launch,query,target,settings,Path(plan['root'])/'indexes'/target,meta,
                        'crossSpeciesUnscored' if unscored else None)
                    settings_path=launch/'settings.json';write_json(settings_path,settings)
                    args=[scripts/'check_pair.py',launch,query,target,'--data',plan['data'],'--settings-json',settings_path,'--discard-call-intermediates']
                    if unscored:args+=['--unscored']
                    container(plan,args)
                container(plan,[scripts/'discard_regions.py',launch])
            report=verify_retained(launch)
            assert report['search_arms']==len(settings)
            reports.append(dict(alphabet=alphabet,validation=str(launch/'validation.json'),sha256=sha(launch/'validation.json'),
                search_arms=report['search_arms'],scoring_status=report['scoring_status']))
        assert sum(r['search_arms'] for r in reports)==len(plan['settings'])
        saved=dict(query=query,target=target,settings=len(plan['settings']),scoring_status=meta['scoring_status'],groups=reports)
        write_json(base/'pair-receipt.json',saved);write_json(Path.cwd()/'pair-receipt.json',saved)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['index','pair']);p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--target',required=True);p.add_argument('--query');p.add_argument('--receipt')
    a=p.parse_args();plan=json.loads(a.plan.read_text())
    if a.mode=='index':index(plan,a.target)
    else:pair(plan,a.query,a.target,a.receipt)
