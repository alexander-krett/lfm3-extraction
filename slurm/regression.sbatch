#!/usr/bin/env bash
#SBATCH --job-name=lfm3-regression
#SBATCH --partition=gpu
#SBATCH --gres=gpu:rx9070:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:30:00
set -euo pipefail
sha256sum --check --quiet source.sha256
run=(apptainer exec --rocm --bind /scratch:/scratch /scratch/containers/rocm-pytorch.sif /scratch/envs/lfm3/bin/python)
"${run[@]}" -m unittest discover -s tests -v
"${run[@]}" verify_extraction.py --gguf-dir /scratch/hf-cache/v1_gguf --configs Q4_K_M \
  --output-dir "$GPU_OUTPUT_DIR/pilot" --splits test --example-ids-file tests/regression_ids.txt --retries 0
echo 'UTF-8 pilot passed'
if [[ -n "${GPU_DATASET_DIR:-}" ]]; then
  cp -r "$GPU_DATASET_DIR/resume_state" "$GPU_OUTPUT_DIR/legacy"
  "${run[@]}" eval_hf.py --model-id akrett/LFM3-1.7B-extraction \
    --revision a26500406a4eaabc2e0f373a1e55fc83a42708a4 --config-id v1-HF-BF16 \
    --output-dir "$GPU_OUTPUT_DIR/legacy" --resume
fi
