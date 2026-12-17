import os,json
from pathlib import Path
import polars as pl
root=Path(os.environ['SCRATCH'])/'2024-kmerseek-analysis/nextflow-runs/qfo-pfam-region-benchmark/data/midi-plus'
for name in ['human_domain_truth.parquet','mouse_domain_map.parquet','zebrafish_domain_map.parquet']:
 a,b=[pl.read_parquet(root/f'results-{v}-extend-pilot'/'truth'/name) for v in ['0.5','0.6']]
 assert a.columns==b.columns,(name,a.columns,b.columns)
 same=a.sort(a.columns).equals(b.sort(b.columns))
 print(json.dumps({'file':name,'old_rows':a.height,'new_rows':b.height,'same_sorted_values':same}),flush=True)
 assert same,name
expected_keys = {(sp, variant, dedup)
                 for sp in ['mouse', 'zebrafish']
                 for variant in ['protein20_k5_lcFalse', 'dayhoff6_k9_lcFalse',
                                 'hp_thomas_dill2_k19_lcFalse', 'hp_thomas_dill2_k30_lcFalse']
                 for dedup in [False, True]}
frames=[]
for v in ['0.5','0.6']:
 d=root/f'results-{v}-extend-pilot'
 f=d/'all_domain_metrics.parquet'
 t=pl.read_parquet(f) if f.exists() else pl.concat([pl.read_parquet(p) for p in sorted((d/'metrics').glob('*.metrics.parquet'))],how='diagonal_relaxed')
 t=t.filter((pl.col('split')=='all') & (pl.col('stratum_axis')=='all'))
 assert t.height==16,(v,t.height)
 rows=t.to_dicts()
 keys=[(r['species'],r['variant'],r['dedup_transfers']) for r in rows]
 assert len(set(keys)) == len(keys), (v, 'duplicate metric keys', keys)
 assert set(keys) == expected_keys, (v, 'unexpected or missing metric keys', set(keys)^expected_keys)
 frames.append(dict(zip(keys, rows)))
a,b=frames
assert set(a)==set(b)
comparison=[]
for key in sorted(a):
 for col in ['truth_set','n_truth_instances','n_reachable_instances','transfer_mode','min_overlap','point_semantics','interval_semantics']:
  assert a[key][col]==b[key][col],(key,col,a[key][col],b[key][col])
 r={'species':key[0],'variant':key[1],'dedup_transfers':key[2],'fmax_05':a[key]['fmax'],'fmax_06':b[key]['fmax'],'fmax_delta':b[key]['fmax']-a[key]['fmax'],'n_truth_instances':b[key]['n_truth_instances']}
 comparison.append(r)
 print(json.dumps(r),flush=True)
(root/'results-0.6-extend-pilot'/'validation-metrics-2026-12-15.json').write_text(json.dumps(comparison,indent=2)+'\n')
print('MATCHED_COMPARISON_PASS',len(comparison),flush=True)
