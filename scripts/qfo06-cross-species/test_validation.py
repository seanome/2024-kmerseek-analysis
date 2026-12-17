import csv
import importlib.util
import json
from pathlib import Path
import polars as pl
import pytest

spec = importlib.util.spec_from_file_location('check_pair', Path(__file__).with_name('check_pair.py'))
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)


@pytest.fixture
def valid(tmp_path):
    data = tmp_path / 'data'
    fa = data / 'qfo/Eukaryota'
    fa.mkdir(parents=True)
    ann = data / 'annotations'
    ann.mkdir()
    registry = tmp_path / 'registry.tsv'
    registry.write_text('label\tproteome\ttaxon\tsubdir\nmouse\tUP1\t1\tEukaryota\nhuman\tUP2\t2\tEukaryota\n')
    for species, proteome, taxon, acc in [('mouse','UP1',1,'M'),('human','UP2',2,'H')]:
        (fa / f'{proteome}_{taxon}.fasta').write_text(f'>sp|{acc}1|one\nACDEFG\n>sp|{acc}2|two\nACDEFG\n')
        pl.DataFrame({'accession':[acc+'1',acc+'2']}).write_parquet(ann / f'{species}_pfam_domains.parquet')
    launch = tmp_path / 'launch'
    result = launch / 'results'
    (result / 'kmerseek').mkdir(parents=True)
    (result / 'truth').mkdir()
    qpath,tpath=fa/'UP1_1.fasta',fa/'UP2_2.fasta'
    provenance=dict(query_species='mouse',query_sha256=check.sha256(qpath),
        query_truth_sha256=check.sha256(ann/'mouse_pfam_domains.parquet'),
        targets=[dict(species='human',fasta_sha256=check.sha256(tpath),truth_sha256=check.sha256(ann/'human_pfam_domains.parquet'))])
    (result/'cross-species-inputs.json').write_text(json.dumps(provenance))
    (result/'truth/truth_summary.json').write_text(json.dumps(dict(query_species='mouse',
        mouse_truth=dict(n_domain_instances=2,splits={'selection':{'n_instances':1},'heldout':{'n_instances':1}}),
        human=dict(n_domain_instances=2))))
    pl.DataFrame({'accession':['M1','M2']}).write_parquet(result/'truth/human_domain_truth.parquet')
    pl.DataFrame({'accession':['H1','H2']}).write_parquet(result/'truth/human_domain_map.parquet')
    traces=[]; metrics=[]
    for alphabet,k in check.SETTINGS.items():
        stem=f'mouse_vs_human.{alphabet}.k{k}.lcfalse'
        pl.DataFrame(dict(query_name=['sp|M1|one'],target_name=['sp|H1|one'],region_start=[0],region_end=[3],target_start=[1],target_end=[4])).write_parquet(result/'kmerseek'/f'{stem}.regions.parquet')
        tag=f'human_{alphabet}_k{k}_lcfalse'
        (result/'kmerseek'/f'{stem}.timings.jsonl').write_text(json.dumps(dict(process='kmerseekSearch',tag=tag,n_queries_all=2,extension_fit_refused=False)))
        traces.append(dict(process='kmerseekSearch',tag=tag,status='COMPLETED',exit='0'))
        for split in ('all','selection','heldout'):
            for dedup in (False,True):
                metrics.append(dict(query_species='mouse',species='human',tool='kmerseek',truth_set='pfam',species_mya=None,
                    variant=f'{alphabet}_k{k}_lcFalse',split=split,dedup_transfers=dedup,stratum_axis='all',
                    n_truth_instances=2 if split=='all' else 1,n_target_map_instances=2))
    traces.append(dict(process='aggregateMetrics',tag='-',status='COMPLETED',exit='0'))
    with (launch/'test.trace.txt').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(traces[0]),delimiter='\t');w.writeheader();w.writerows(traces)
    pl.DataFrame(metrics).write_parquet(result/'all_domain_metrics.parquet')
    (result/'curves').mkdir()
    curves=[]
    for alphabet,k in check.SETTINGS.items():
        variant=f'{alphabet}_k{k}_lcFalse'
        for dedup in (False,True):
            frame=pl.DataFrame(metrics).filter((pl.col('variant')==variant)&(pl.col('dedup_transfers')==dedup)).select(
                'query_species','species','tool','truth_set','variant','dedup_transfers','split').with_columns(
                    pl.lit(1.).alias('score_threshold'),pl.lit(1).alias('n_calls'),
                    pl.lit(1.).alias('precision'),pl.lit(1.).alias('recall_reachable'),pl.lit(1.).alias('f1'))
            suffix='.dedup' if dedup else ''
            frame.write_parquet(result/'curves'/f'pfam.kmerseek.{variant}.human{suffix}.curve.parquet')
            curves.append(frame)
    pl.concat(curves).write_parquet(result/'all_domain_curves.parquet')
    return launch,data,registry


def run(paths):
    launch,data,registry=paths
    return check.validate(launch,'mouse','human',data,registry)


def test_valid_and_zero_hit_queries(valid):
    report=run(valid)
    assert report['searched_queries']==2 and report['region_rows']=={'protein20:k7':1,'dayhoff6:k11':1}


def test_empty_valid_parquet_is_allowed(valid):
    path=next((valid[0]/'results/kmerseek').glob('*.regions.parquet'))
    pl.read_parquet(path).head(0).write_parquet(path)
    assert run(valid)['passed']


@pytest.mark.parametrize('damage',['corrupt','wrong_query','wrong_target','bad_coordinates','wrong_query_count','missing_metric','missing_task'])
def test_reject_invalid_outputs_and_clear_old_pass(valid,damage):
    launch=valid[0]
    run(valid)
    path=next((launch/'results/kmerseek').glob('*.regions.parquet'))
    if damage=='corrupt':path.write_text('not parquet')
    elif damage in ('wrong_query','wrong_target','bad_coordinates'):
        column,value={'wrong_query':('query_name','WRONG'),'wrong_target':('target_name','WRONG'),'bad_coordinates':('region_end',100)}[damage]
        pl.read_parquet(path).with_columns(pl.lit(value).alias(column)).write_parquet(path)
    elif damage=='wrong_query_count':
        path=next((launch/'results/kmerseek').glob('*.timings.jsonl'))
        d=json.loads(path.read_text());d['n_queries_all']=1;path.write_text(json.dumps(d))
    elif damage=='missing_metric':
        path=launch/'results/all_domain_metrics.parquet';pl.read_parquet(path).slice(1).write_parquet(path)
    else:
        path=launch/'test.trace.txt';lines=path.read_text().splitlines();path.write_text('\n'.join([lines[0]]+lines[2:])+'\n')
    with pytest.raises(Exception):run(valid)
    assert not (launch/'validation.json').exists()


def test_store_dir_resume_uses_successful_trace_history(valid):
    launch=valid[0]
    original=launch/'test.trace.txt'
    lines=original.read_text().splitlines()
    (launch/'resume.trace.txt').write_text(lines[0]+'\n'+lines[-1]+'\n')
    assert run(valid)['passed']
    # Historical evidence cannot mask a failed current attempt.
    (launch/'resume.trace.txt').write_text(lines[0]+'\n'+lines[1].replace('COMPLETED','FAILED')+'\n'+lines[-1]+'\n')
    with pytest.raises(AssertionError):run(valid)
