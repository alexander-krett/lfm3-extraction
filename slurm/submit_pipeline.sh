#!/usr/bin/env bash
set -euo pipefail

AFTER_V1_JOB="${1:-}"
PREFLIGHT_DATASET="${2:-lfm3-preflight-cfg-36}"
export PROJ="${PROJ:-/srv/slurm/projects/lfm3-run-$(date +%s)}"

"$(dirname "${BASH_SOURCE[0]}")/sync_to_slurm.sh"

submit_and_id() {
  local out
  out="$("$@" 2>&1)"
  echo "${out}" >&2
  [[ "$out" =~ Submitted\ batch\ job\ [0-9]+ ]] || return 1
  echo "${out}" | awk '/Submitted batch job/ {print $NF}'
}

if [[ "$AFTER_V1_JOB" == "recover" ]]; then
  AFTER_V1_JOB="$(submit_and_id gpu-submit --dataset "${HF_DATASET:?}" --sync-interval 60 --workdir "$PROJ" "$PROJ/slurm/02-eval-v1.sbatch" --job-name=lfm3-eval-v1)"
fi
DEP_03=()
if [[ -n "${AFTER_V1_JOB}" ]]; then
  DEP_03=("--dependency=afterok:${AFTER_V1_JOB}")
fi

J03="$(submit_and_id gpu-submit --dataset "${PREFLIGHT_DATASET}" --sync-interval 180 --workdir "${PROJ}" "${PROJ}/slurm/03-train-v2.sbatch" "${DEP_03[@]}")"
J04="$(submit_and_id gpu-submit --workdir "${PROJ}" "${PROJ}/slurm/04-convert-v2.sbatch" "--dependency=afterok:${J03}" "--export=ALL,UPSTREAM_JOB_ID=${J03}")"
J05="$(submit_and_id gpu-submit --workdir "${PROJ}" "${PROJ}/slurm/05-imatrix-and-quantize.sbatch" "--dependency=afterok:${J04}" "--export=ALL,UPSTREAM_JOB_ID=${J04}")"
J06="$(submit_and_id gpu-submit --sync-interval 60 --workdir "${PROJ}" "${PROJ}/slurm/06-eval-v2.sbatch" --job-name=lfm3-eval-v2 "--dependency=afterok:${J05}" "--export=ALL,UPSTREAM_JOB_ID=${J05}")"

echo ""
echo "Queued unattended pipeline:"
echo "  02-eval-v1:              ${AFTER_V1_JOB:-<none>}"
echo "  03-train-v2:             ${J03}"
echo "  04-convert-v2:           ${J04} (after ${J03})"
echo "  05-imatrix-and-quantize: ${J05} (after ${J04})"
echo "  06-eval-v2:              ${J06} (after ${J05})"

if [[ -n "${AFTER_V1_JOB}" ]]; then
  J07="$(submit_and_id gpu-submit --workdir "${PROJ}" "${PROJ}/slurm/07-compare-v1-v2.sbatch" "--dependency=afterok:${AFTER_V1_JOB}:${J06}" "--export=ALL,UPSTREAM_V1_JOB=${AFTER_V1_JOB},UPSTREAM_V2_JOB=${J06},UPSTREAM_TRAIN_JOB=${J03}")"
  echo "  07-compare-v1-v2:        ${J07} (after ${AFTER_V1_JOB} & ${J06})"
fi
python3 - "$PROJ" "$AFTER_V1_JOB" "$J03" "$J04" "$J05" "$J06" "${J07:-}" <<'PYMANIFEST'
import json,sys,hashlib
from pathlib import Path
project=Path(sys.argv[1])
jobs={}
for index,(stage,job) in enumerate(zip(["v1","train","convert","quantize","v2","compare"],sys.argv[2:])):
    if job:
        depends=[sys.argv[2],sys.argv[6]] if stage=="compare" else ([sys.argv[index+1]] if index and sys.argv[index+1] else [])
        jobs[stage]=dict(id=job, afterok=depends, outputs=f"/srv/slurm/outputs/{job}")
manifest=dict(source=hashlib.sha256((project/"source.sha256").read_bytes()).hexdigest(), jobs=jobs)
(project/"pipeline.json").write_text(json.dumps(manifest,indent=2))
print(project/"pipeline.json")
PYMANIFEST
