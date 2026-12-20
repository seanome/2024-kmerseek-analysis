import csv,os,json
from pathlib import Path
s=Path(os.environ['SCRATCH']); rows=[]; files=[]
roots=[s/'qfo06-shared-224-pilot-20261217',s/'qfo06-full-proteome-20261216',s/'qfo06-cross-species-pilot-20261217-attempt2',s/'qfo06-cross-species-79-pilot-20261217']
for root in roots:
 for f in sorted(root.glob('*/*.trace.txt')):
  files.append(str(f))
  for r in csv.DictReader(f.open(),delimiter='\t'):
   if r['process'] in ('kmerseekIndex','kmerseekSearch','scoreDomainCalls','domainIdentity','aggregateMetrics'):
    r={k:r.get(k) for k in ('process','name','tag','status','exit','memory','time','realtime','peak_rss','cpus','workdir')}
    r['run']=str(f.parent);rows.append(r)
repo=Path(__file__).resolve().parents[2]; base=s/'2024-kmerseek-analysis/nextflow-runs/qfo-pfam-region-benchmark/data'
species=list(csv.DictReader((repo/'nextflow-runs/qfo-pfam-region-benchmark/assets/qfo_species.tsv').open(),delimiter='\t'))
for r in species:
 f=base/'qfo'/r['subdir']/(r['proteome']+'_'+r['taxon']+'.fasta')
 r['fasta_bytes']=f.stat().st_size
for root in roots:
 if not root.exists(): continue
 for d in root.iterdir():
  if d.is_dir():
   parquets=list((d/'results/kmerseek').glob('*.regions.parquet'))
   for r in rows:
    if r['run']==str(d) and r['process']=='kmerseekSearch':
     tag=r['tag'];
     # Filename carries a target prefix plus alphabet and k.
     import re
     m=re.match(r'(.+?)_(.+)_k(\d+)_lc(false|true)$',tag)
     if m:
      target,alphabet,k,lc=m.groups()
      matches=[p for p in parquets if p.name.endswith(f'_vs_{target}.{alphabet}.k{k}.lc{lc}.regions.parquet')]
      if len(matches)==1:r['regions_bytes']=matches[0].stat().st_size
      elif (d/'region-retention.json').is_file():
       audit=json.loads((d/'region-retention.json').read_text())
       removed=[x for x in audit['files'] if x['path'].endswith(f'_vs_{target}.{alphabet}.k{k}.lc{lc}.regions.parquet')]
       if len(removed)==1:r['regions_bytes']=removed[0]['bytes']
print(json.dumps({'traces':files,'tasks':rows,'species':species}))
