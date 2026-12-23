#!/usr/bin/env bash
#SBATCH --job-name=lfm3-train-v2
#SBATCH --partition=gpu
#SBATCH --gres=gpu:rx9070:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=12:00:00

set -euo pipefail
sha256sum --check --quiet source.sha256
cp source.sha256 "$GPU_OUTPUT_DIR/"

SIF="/scratch/containers/rocm-pytorch.sif"
PY="/scratch/envs/lfm3/bin/python"

EXTRA_ARGS=()
if [[ -n "${GPU_DATASET_DIR:-}" && -f "${GPU_DATASET_DIR}/preflight_config.json" ]]; then
  EXTRA_ARGS+=(--config "${GPU_DATASET_DIR}/preflight_config.json")
elif [[ -f "${PWD}/preflight_config.json" ]]; then
  EXTRA_ARGS+=(--config "${PWD}/preflight_config.json")
else
  echo "Required preflight config missing" >&2
  exit 1
fi

if [[ -n "${GPU_DATASET_DIR:-}" && -d "${GPU_DATASET_DIR}/resume_state/checkpoints" ]]; then
  echo "Restoring training checkpoints from ${GPU_DATASET_DIR}/resume_state/checkpoints..."
  mkdir -p "${GPU_OUTPUT_DIR}/checkpoints"
  rsync -a "${GPU_DATASET_DIR}/resume_state/checkpoints/" "${GPU_OUTPUT_DIR}/checkpoints/"
  EXTRA_ARGS+=(--resume)
fi

if [[ "${DISABLE_GATE_PROJ:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--disable-gate-proj)
fi

apptainer exec --rocm --bind /scratch:/scratch "${SIF}" "${PY}" "${PWD}/train_sft.py" \
  --output-dir "${GPU_OUTPUT_DIR}" \
  "${EXTRA_ARGS[@]}"

(cd "$GPU_OUTPUT_DIR/merged" && sha256sum *.* > ../weights.sha256)
mv "$GPU_OUTPUT_DIR/weights.sha256" "$GPU_OUTPUT_DIR/merged/weights.sha256"
(cd "$GPU_OUTPUT_DIR/calibration" && sha256sum imatrix_calibration.txt > calibration.sha256)
(cd "$GPU_OUTPUT_DIR/metrics" && sha256sum predictions/*.jsonl manifest_hf.json hf_eval_summary.json > scores.sha256)
