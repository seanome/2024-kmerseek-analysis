import os, json, collections
from pathlib import Path
import pyarrow.parquet as pq
import pyarrow.compute as pc
root=Path(os.environ['SCRATCH'])/'2024-kmerseek-analysis/nextflow-runs/qfo-pfam-region-benchmark/data/midi-plus'
new=root/'results-0.6-extend-pilot'
expected={f'human_vs_{sp}.{a}.k{k}.lcfalse.regions.parquet' for sp in ['mouse','zebrafish'] for a,k in [('protein20',5),('dayhoff6',9),('hp_thomas_dill2',19),('hp_thomas_dill2',30)]}
files={p.name:p for p in (new/'kmerseek').glob('*.regions.parquet')}
assert set(files)==expected, (sorted(expected-set(files)),sorted(set(files)-expected))
summary=[]
for name,f in sorted(files.items()):
 p=pq.ParquetFile(f)
 counts={c:collections.Counter() for c in ['pr_same_from','region_evalue_source','run_n_queries']}
 rows=0
 for batch in p.iter_batches(batch_size=65536,columns=list(counts),use_threads=False):
  rows+=batch.num_rows
  for c in counts:
   for v in pc.value_counts(batch.column(c)).to_pylist(): counts[c][v['values']]+=v['counts']
 assert rows==p.metadata.num_rows and rows>0,(name,rows)
 assert set(counts['pr_same_from'])=={'region-length-scaled'},counts
 assert set(counts['region_evalue_source'])<= {'run_step','ka'},counts
 assert set(counts['run_n_queries'])=={998},counts
 result={'file':name,'rows':rows,'counts':counts}
 summary.append(result)
 print(json.dumps(result),flush=True)
print(json.dumps({'search_validation':'PASS','files':len(summary),'total_rows':sum(x['rows'] for x in summary)}),flush=True)

(new / "validation-searches-2026-12-15.json").write_text(json.dumps(summary, indent=2) + "\n")
