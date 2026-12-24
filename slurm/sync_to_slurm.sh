#!/usr/bin/env bash
set -euo pipefail
src="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
dst="${PROJ:-/srv/slurm/projects/lfm-3-finetune}"
mkdir -p "$dst"
rsync -az --delete \
  --include='/slurm/' --include='/tests/' --include='/hf_cards/' \
  --include='/bench_rx9070/' --include='/bench_rx9070/*.py' \
  --include='/slurm/*.sh' --include='/slurm/*.sbatch' --include='/tests/*.py' \
  --include='/tests/*.txt' --include='/hf_cards/*.md' --include='/*.py' \
  --include='/requirements-slurm*.txt' --include='/convert_and_quantize.sh' \
  --exclude='*' "$src/" "$dst/"
(cd "$dst" && sha256sum *.py *.sh requirements-slurm*.txt slurm/* tests/* bench_rx9070/*.py > source.sha256)
echo "Synced $dst"
