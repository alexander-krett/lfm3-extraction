#!/usr/bin/env bash
#SBATCH --job-name=lfm3-checkpoint
#SBATCH --partition=gpu
#SBATCH --gres=gpu:rx9070:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:30:00
set -euo pipefail
sha256sum --check --quiet source.sha256
run=(apptainer exec --rocm --bind /scratch:/scratch /scratch/containers/rocm-pytorch.sif /scratch/envs/lfm3/bin/python)
config="$GPU_DATASET_DIR/preflight_config.json"
temp="$PWD/trainer-test"
"${run[@]}" train_sft.py --config "$config" --output-dir "$temp" --regression
"${run[@]}" train_sft.py --config "$config" --output-dir "$temp" --regression --resume
cp "$temp/metrics/epoch_metrics.json" "$GPU_OUTPUT_DIR/"
echo "Checkpoint restore verified"
