#!/bin/bash
set -euo pipefail
: "${SCRATCH:?Run on Sherlock}"
repo=$(cd "$(dirname "$0")/../.." && pwd)
run=${1:?Run directory}
launch=${2:?Fresh analysis directory}
mkdir "$launch"
python3 - "$run" "$launch" <<'PY'
import pathlib,csv,sys,math,json,datetime
run,out=map(pathlib.Path,sys.argv[1:])
settings=list(csv.DictReader((run/'settings.csv').open()))
completed=set()
for trace in run.glob('*.trace.txt'):
 for r in csv.DictReader(trace.open(),delimiter='\t'):
  if r['process']=='alphabetBatch' and r['status'] in ('COMPLETED','CACHED'):
   clade,alphabet,batch=r['tag'].split()
   for setting in settings:
    if setting['alphabet']==alphabet and setting['batch']==batch.replace('batch',''):
     completed.add('phylum.%s.%s.k%s.hits.csv'%(clade.split('=')[1],alphabet,setting['ksize']))
files=[p for p in (run/'results/kmerseek').glob('*.hits.csv') if p.name in completed]
files+=list((run/'results/phmmer').glob('*.tbl'))
groups=[[] for _ in range(24)]; sizes=[0]*24
for p in sorted(files,key=lambda p:p.stat().st_size,reverse=True):
 i=min(range(24),key=lambda j:sizes[j]);groups[i].append(p);sizes[i]+=p.stat().st_size
with (out/'batches.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['batch','manifest','minutes'])
 for i,paths in enumerate(groups):
  if not paths:continue
  manifest=out/('files_%02d.txt'%i);manifest.write_text('\n'.join(p.name for p in paths)+'\n')
  minutes=max(30,math.ceil(sizes[i]/1024**3/12*3))
  w.writerow([i,str(manifest),minutes])
  print('batch',i,'GB',round(sizes[i]/1024**3,1),'memory 48 GB; CPUs 8; minutes',minutes)
(out/'snapshot.json').write_text(json.dumps(dict(created=datetime.datetime.now().isoformat(),run=str(run),expected=504,completed=len(completed),files=[dict(name=p.name,size=p.stat().st_size) for p in files]),indent=2)+'\n')
PY
cat > "$launch/summary.config" <<'CONFIG'
process.clusterOptions = ''
executor.queueSize = 8
executor.submitRateLimit = '8/1min'
process.queue = 'hns,normal'
trace.file = "${launchDir}/summary.trace.txt"
report.file = "${launchDir}/summary.report.html"
CONFIG
cat > "$launch/head.sh" <<'HEAD'
#!/bin/bash
set -euo pipefail
repo=$1
run=$2
launch=$3
cd "$launch"
module load biology nextflow/25.04.7
export NXF_OPTS='-Xms128m -Xmx3g'
/share/software/user/open/nextflow/25.04.7/bin/nextflow run "$repo/nextflow-runs/cys-frameworks/summarize_all.nf" -profile sherlock -c summary.config --run "$run" --batches "$launch/batches.csv" --outdir "$launch/results" --kmerseek_image "$SCRATCH/apptainer-cache/docker.io-olgabot-kmerseek-0.6.0-rc1-py.img"
HEAD
job=$(sbatch --parsable -p hns,normal --cpus-per-task=1 --mem=4G --time=6:00:00 --job-name=cys-all-k-summary --output="$launch/head.%j.log" "$launch/head.sh" "$repo" "$run" "$launch")
printf '%s\n' "$job" > "$launch/jobid"
printf 'All-k summary head: %s\n' "$job"
