#!/bin/bash
#SBATCH --job-name=qfo06-matrix-head
#SBATCH --partition=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=7-00:00:00
set -euo pipefail
repo=${SLURM_SUBMIT_DIR:?}
root=${1:?Run directory required}
pilot=${2:?Passed pilot directory required}
pilot_job=${3:?Pilot job ID required}
mode=${4:-full}
module load devel python/3.12.1 biology nextflow/25.04.7
export NXF_OPTS='-Xms512m -Xmx4g -XX:ActiveProcessorCount=2'
export TMPDIR="${L_SCRATCH_JOB:?}"
mkdir -p "$root"
exec 9>"$root/controller.lock"
flock -n 9
cd "$root"
base="$SCRATCH/2024-kmerseek-analysis/nextflow-runs/qfo-pfam-region-benchmark/data"
sh_quota > "$root/quota.txt"
python3 "$repo/scripts/qfo06-cross-species/collect_history.py" > "$root/history.json"
args=(--repo "$repo" --data "$base" --root "$root" --history "$root/history.json" --out "$root/plan.next.json")
profile=()
if [[ "$mode" == smoke ]]; then
    args+=(--smoke)
    profile=(-profile smoke)
elif [[ "$mode" == full ]]; then
    args+=(--pilot "$pilot" --pilot-job "$pilot_job" --quota "$root/quota.txt")
else
    echo "Unknown matrix mode: $mode" >&2
    exit 1
fi
python3 "$repo/scripts/qfo06-cross-species/full_plan.py" "${args[@]}"
python3 - "$root" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]);new=json.loads((root/'plan.next.json').read_text())
if (root/'plan.json').exists():
 old=json.loads((root/'plan.json').read_text())
 for key in ('code_sha','settings','registry_sha256','image','smoke','pilot_validation_sha256'):
  assert old[key]==new[key],f'Cannot resume with changed {key}'
(root/'plan.next.json').replace(root/'plan.json')
r=new['resource_summary']
(root/'slots.config').write_text("process { withName: runSmallPair { maxForks = %d }; withName: runLargePair { maxForks = %d } }\n"%(r['small_slots'],r['large_slots']))
PY
if [[ -f matrix.trace.txt ]]; then command cp matrix.trace.txt "matrix-${SLURM_JOB_ID}-previous.trace.txt"; fi
/share/software/user/open/nextflow/25.04.7/bin/nextflow run "$repo/nextflow-runs/qfo-cross-species-matrix/main.nf" \
    "${profile[@]}" -c "$root/slots.config" --plan "$root/plan.json" -resume
python3 - "$root/matrix-summary.json" <<'PY'
import json,sys
r=json.load(open(sys.argv[1]));assert r['passed'];print(r)
PY
