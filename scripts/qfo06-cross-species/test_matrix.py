import importlib.util
import json
from pathlib import Path
import pytest
from test_validation import valid, check
from test_retention import cleanup
import worker


def test_consumers_never_request_index_build(tmp_path,monkeypatch):
    calls=[];monkeypatch.setattr(worker.subprocess,'run',lambda args,**kw:calls.append(args))
    plan=dict(repo='/repo',data='/data',image='image',root=str(tmp_path))
    meta=dict(memory_gb=120,search_gb=40,score_gb=96,cpus=12,hours=4)
    worker.run_nf(plan,tmp_path/'launch','mouse','human',[['protein20',7]],tmp_path/'indexes',meta)
    command=calls[0]
    assert command[command.index('--cross_readonly_indexes')+1]=='true'
    assert '-entry' not in command
    text=(tmp_path/'launch/allocation.config').read_text()
    assert "executor='local'" in text and "memory='104 GB'" in text


def test_call_intermediates_require_explicit_authorization(valid):
    import polars as pl
    launch,data,registry=valid
    (launch/'results/calls').mkdir()
    call=launch/'results/calls/test.calls.parquet';pl.DataFrame({'x':[1]}).write_parquet(call)
    report=check.validate(launch,'mouse','human',data,registry)
    assert 'results/calls/test.calls.parquet' in report['retained_sha256']
    report=check.validate(launch,'mouse','human',data,registry,discard_calls=True)
    assert report['call_intermediates']=={'results/calls/test.calls.parquet':1}
    assert 'results/calls/test.calls.parquet' not in report['retained_sha256']
    cleanup.discard(launch)
    assert not call.exists() and (launch/'results/all_domain_metrics.parquet').exists()


def test_index_receipt_rejects_settings_and_input_change(tmp_path):
    plan=dict(code_sha='a',image='image',settings=[['protein20',7]])
    fa=tmp_path/'target.fa';fa.write_text('>a\nACDE\n')
    meta=dict(fasta=str(fa),label='human')
    d=tmp_path/'human.protein20.k7.lcfalse.ka-c0.14.kmerseek.rocksdb';d.mkdir()
    (d/'CURRENT').write_text('MANIFEST-1\n');(d/'MANIFEST-1').write_text('manifest');(d/'timing.jsonl').write_text('{}')
    prov=d.with_name(d.name+'.inputs.json');prov.write_text(json.dumps(dict(target_sha256=worker.sha(fa),image='image',pr_same_from='region-length-scaled')))
    receipt=dict(code_sha='a',image='image',settings=plan['settings'],fasta_sha256=worker.sha(fa),
        indexes=[dict(path=str(d),current='MANIFEST-1',provenance_sha256=worker.sha(prov))])
    worker.verify_indexes(receipt,plan,meta)
    with pytest.raises(AssertionError):worker.verify_indexes(receipt,dict(plan,settings=[['protein20',8]]),meta)
    fa.write_text('>a\nACDF\n')
    with pytest.raises(AssertionError):worker.verify_indexes(receipt,plan,meta)


@pytest.mark.parametrize('damage',['missing_aggregate','corrupt_aggregate','missing_arm','corrupt_arm','missing_rows'])
def test_curves_required_before_cleanup(valid,damage):
    import polars as pl
    launch,data,registry=valid
    path=launch/'results/all_domain_curves.parquet'
    if damage.endswith('arm'):path=next((launch/'results/curves').glob('*.curve.parquet'))
    if damage.startswith('missing_') and damage!='missing_rows':path.unlink()
    elif damage.startswith('corrupt_'):path.write_text('broken parquet')
    else:pl.read_parquet(path).slice(1).write_parquet(path)
    with pytest.raises(Exception):check.validate(launch,'mouse','human',data,registry,discard_calls=True)
    assert list((launch/'results/kmerseek').glob('*.regions.parquet'))
    assert not (launch/'validation.json').exists()

def test_waves_cover_all_pairs_once():
    from waves import split
    targets=[dict(label=str(i),fasta_bytes=(i+1)*100) for i in range(78)]
    pairs=[dict(query=q['label'],target=t['label']) for q in targets for t in targets if q!=t]
    plan=dict(targets=targets,pairs=pairs,root='/run',settings=list(range(79)))
    waves=[split(plan,i) for i in range(4)]
    actual=[(p['query'],p['target']) for w in waves for p in w['pairs']]
    assert len(actual)==len(set(actual))==6006
    assert sum(len(w['pairs'])*len(w['settings']) for w in waves)==474474
    assert sum(p['query']=='77' or p['target']=='77' for w in waves for p in w['pairs'])==154
    assert [split(dict(plan,targets=list(reversed(targets))),i)['pairs'] for i in range(4)]==[w['pairs'] for w in waves]


def test_wave_resume_rejects_changed_truth():
    from waves import freeze
    plan=dict(code_sha='a',settings=[],registry_sha256='r',image='i',smoke=False,pilot_validation_sha256='p',
        targets=[dict(label='x',fasta_sha256='f',annotation_sha256='t')])
    freeze(plan,plan)
    import copy
    changed=copy.deepcopy(plan);changed['targets'][0]['annotation_sha256']='new'
    with pytest.raises(AssertionError,match='Pfam'):freeze(plan,changed)


def test_generated_config_parses_with_nextflow_parser(tmp_path):
    import os, subprocess
    java=Path('/opt/homebrew/opt/openjdk/bin/java')
    jar=Path.home()/'.nextflow/framework/25.04.7/nextflow-25.04.7-one.jar'
    if not java.exists() or not jar.exists():pytest.skip('Nextflow parser fixture is unavailable')
    script=tmp_path/'parse.groovy'
    script.write_text('import nextflow.config.parser.v1.ConfigParserV1\nfor (p in args) { new ConfigParserV1().parse(new File(p)) }\n')
    files=[]
    for index in (False,True):
        path=tmp_path/f'{index}.config'
        worker.config(path,dict(cpus=12,memory_gb=120,search_gb=40,score_gb=96,index_gb=40,hours=4),index)
        files.append(str(path))
    subprocess.run([str(java),'-cp',str(jar),'groovy.ui.GroovyMain',str(script),*files],check=True,capture_output=True,text=True)
