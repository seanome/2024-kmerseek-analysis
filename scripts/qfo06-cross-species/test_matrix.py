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
