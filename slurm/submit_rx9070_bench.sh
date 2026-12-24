#!/usr/bin/env bash
set -euo pipefail

export PROJ="${PROJ:-/srv/slurm/projects/lfm3-rx9070-bench-$(date +%s)}"
RUN_HF="${RUN_HF:-1}"
SUBSET_PER_SPLIT="${SUBSET_PER_SPLIT:-50}"
DATASET_N="${DATASET_N:--1}"

"$(dirname "${BASH_SOURCE[0]}")/sync_to_slurm.sh"

submit_and_id() {
  local out
  out="$("$@" 2>&1)"
  echo "${out}" >&2
  [[ "$out" =~ Submitted\ batch\ job\ [0-9]+ ]] || return 1
  echo "${out}" | awk '/Submitted batch job/ {print $NF}'
}

J02="$(submit_and_id gpu-submit --sync-interval 60 --workdir "${PROJ}" "${PROJ}/slurm/02-eval-v1.sbatch" --job-name=lfm3-eval-v1 "--export=ALL,RUN_HF=${RUN_HF},DATASET_N=${DATASET_N}")"
J08="$(submit_and_id gpu-submit --workdir "${PROJ}" "${PROJ}/slurm/08-setup-llama-spec.sbatch" --job-name=lfm3-llama-spec)"
J09="$(submit_and_id gpu-submit --sync-interval 60 --workdir "${PROJ}" "${PROJ}/slurm/09-bench-rx9070-spec.sbatch" --job-name=lfm3-spec-rx9070 "--dependency=afterok:${J08}" "--export=ALL,SUBSET_PER_SPLIT=${SUBSET_PER_SPLIT}")"
J10="$(submit_and_id gpu-submit --sync-interval 60 --workdir "${PROJ}" "${PROJ}/slurm/10-eval-350m.sbatch" --job-name=lfm-eval-350m "--dependency=afterok:${J08}" "--export=ALL,DATASET_N=${DATASET_N}")"

echo ""
echo "Queued RX 9070 benchmark suite (project: ${PROJ}):"
echo "  02-eval-v1 (RUN_HF=${RUN_HF}):   ${J02} -> /srv/slurm/outputs/${J02}/eval_v1/"
echo "  08-setup-llama-spec:             ${J08} -> /srv/slurm/outputs/${J08}/llama_spec_probe.txt"
echo "  09-bench-rx9070-spec (after ${J08}): ${J09} -> /srv/slurm/outputs/${J09}/spec_rx9070/"
echo "  10-eval-350m (after ${J08}):         ${J10} -> /srv/slurm/outputs/${J10}/eval_350m/"

python3 - "${PROJ}" "${J02}" "${J08}" "${J09}" "${J10}" "${RUN_HF}" "${SUBSET_PER_SPLIT}" "${DATASET_N}" <<'PYMANIFEST'
import hashlib, json, sys
from pathlib import Path
proj = Path(sys.argv[1])
j02, j08, j09, j10 = sys.argv[2:6]
run_hf, subset_per_split, dataset_n = sys.argv[6:9]
manifest = {
    "source_sha256": hashlib.sha256((proj / "source.sha256").read_bytes()).hexdigest(),
    "params": {
        "run_hf": run_hf,
        "subset_per_split": int(subset_per_split),
        "dataset_n": int(dataset_n),
    },
    "jobs": {
        "eval_v1": {"id": j02, "afterok": [], "outputs": f"/srv/slurm/outputs/{j02}/eval_v1"},
        "setup_llama_spec": {"id": j08, "afterok": [], "outputs": f"/srv/slurm/outputs/{j08}"},
        "bench_rx9070_spec": {"id": j09, "afterok": [j08], "outputs": f"/srv/slurm/outputs/{j09}/spec_rx9070"},
        "eval_350m": {"id": j10, "afterok": [j08], "outputs": f"/srv/slurm/outputs/{j10}/eval_350m"},
    },
}
(proj / "rx9070_bench_pipeline.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(proj / "rx9070_bench_pipeline.json")
PYMANIFEST
