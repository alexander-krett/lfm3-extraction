#!/usr/bin/env bash
#SBATCH --job-name=lfm3-spec-rx9070
#SBATCH --partition=gpu
#SBATCH --gres=gpu:rx9070:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=06:00:00

set -euo pipefail
sha256sum --check --quiet source.sha256
cp source.sha256 "$GPU_OUTPUT_DIR/"

SIF="/scratch/containers/rocm-pytorch.sif"
PY="/scratch/envs/lfm3/bin/python"
LLAMA_BIN="/scratch/tools/llama.cpp-spec/build/bin"
V1_GGUF_CACHE="/scratch/hf-cache/v1_gguf"
DRAFTERS_CACHE="/scratch/hf-cache/drafters"
SPEC_DIR="${GPU_OUTPUT_DIR}/spec_rx9070"
SUBSET_PER_SPLIT="${SUBSET_PER_SPLIT:-50}"

mkdir -p "${SPEC_DIR}" "${V1_GGUF_CACHE}" "${DRAFTERS_CACHE}"

# Ensure pinned v1.0 GGUFs are cached
apptainer exec --rocm --bind /scratch:/scratch "${SIF}" "${PY}" - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="akrett/LFM3-1.7B-extraction-GGUF",
    revision="ac0e1af355fe0a3ebb3b0643fd5fab18f2240f11",
    allow_patterns=["*.gguf"],
    local_dir="/scratch/hf-cache/v1_gguf",
)
PY

# Download base LFM3-1.7B-QAD-Q4_0 and official DFlash2/DSpark drafters (sizes verified from bench_uno_q)
download_verified() {
  local url="$1"
  local dest="$2"
  local expected_bytes="$3"
  if [[ -f "$dest" && "$(stat -c '%s' "$dest")" -eq "$expected_bytes" ]]; then
    echo "[ok] $(basename "$dest") cached ($expected_bytes bytes)"
    return 0
  fi
  echo "[dl] $(basename "$dest") ..."
  curl -fL --retry 3 --retry-delay 2 -C - -o "$dest" "$url"
  local actual
  actual="$(stat -c '%s' "$dest")"
  if [[ "$actual" -ne "$expected_bytes" ]]; then
    echo "[error] $(basename "$dest") size mismatch: got $actual, expected $expected_bytes" >&2
    exit 1
  fi
}

download_verified \
  "https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/resolve/main/LFM3-1.7B-QAD-Q4_0.gguf" \
  "${DRAFTERS_CACHE}/LFM3-1.7B-QAD-Q4_0.gguf" \
  1049615680
download_verified \
  "https://huggingface.co/LiquidAI/LFM3-1.7B-DFlash2-GGUF/resolve/main/LFM3-1.7B-DFlash2-Q4_0.gguf" \
  "${DRAFTERS_CACHE}/LFM3-1.7B-DFlash2-Q4_0.gguf" \
  231948000
download_verified \
  "https://huggingface.co/LiquidAI/LFM3-1.7B-DFlash2-GGUF/resolve/main/LFM3-1.7B-DFlash2-Q8_0.gguf" \
  "${DRAFTERS_CACHE}/LFM3-1.7B-DFlash2-Q8_0.gguf" \
  368525024
download_verified \
  "https://huggingface.co/LiquidAI/LFM3-1.7B-DSpark-GGUF/resolve/main/LFM3-1.7B-DSpark-Q4_0.gguf" \
  "${DRAFTERS_CACHE}/LFM3-1.7B-DSpark-Q4_0.gguf" \
  192662304
download_verified \
  "https://huggingface.co/LiquidAI/LFM3-1.7B-DSpark-GGUF/resolve/main/LFM3-1.7B-DSpark-Q8_0.gguf" \
  "${DRAFTERS_CACHE}/LFM3-1.7B-DSpark-Q8_0.gguf" \
  356502304

# Record environment & reproducible llama-bench throughput (pp512, tg128, -ngl 99 -r 5)
apptainer exec --rocm --bind /scratch:/scratch "${SIF}" bash -euo pipefail -c "
  export LD_LIBRARY_PATH='${LLAMA_BIN}':\"\${LD_LIBRARY_PATH:-}\"
  {
    echo '### host / date'
    hostname; date -u +'%Y-%m-%dT%H:%M:%SZ'
    echo '### amd-smi'
    amd-smi static --asic 2>&1 || true
    echo '### llama-bench version'
    '${LLAMA_BIN}/llama-bench' --version 2>&1 || true
  } > '${SPEC_DIR}/env.txt'

  '${LLAMA_BIN}/llama-bench' \
    -m '${V1_GGUF_CACHE}/LFM3-1.7B-extraction-f16.gguf' \
    -m '${V1_GGUF_CACHE}/LFM3-1.7B-extraction-Q8_0.gguf' \
    -m '${V1_GGUF_CACHE}/LFM3-1.7B-extraction-Q4_K_M.gguf' \
    -m '${DRAFTERS_CACHE}/LFM3-1.7B-QAD-Q4_0.gguf' \
    -ngl 99 -p 512 -n 128 -r 5 -o json > '${SPEC_DIR}/llama_bench.json'
"

python3 - "${SPEC_DIR}/llama_bench.json" "${SPEC_DIR}/llama_bench.md" <<'PYMD'
import json, sys
from pathlib import Path
rows = json.loads(Path(sys.argv[1]).read_text())
lines = [
    "# RX 9070 llama-bench (`pp512`, `tg128`, `-ngl 99 -r 5`)",
    "",
    "| Model | Size (MiB) | Test | Avg t/s | Std t/s |",
    "| :--- | :---: | :---: | :---: | :---: |",
]
for r in rows:
    name = Path(r.get("model_filename", "")).name
    size_mib = r.get("model_size", 0) / (1024 * 1024)
    if r.get("n_prompt", 0) > 0:
        test = f"pp{r['n_prompt']}"
    else:
        test = f"tg{r.get('n_gen', 0)}"
    lines.append(f"| `{name}` | {size_mib:.1f} | `{test}` | {r.get('avg_ts', 0):.1f} | {r.get('stddev_ts', 0):.1f} |")
Path(sys.argv[2]).write_text("\n".join(lines) + "\n", encoding="utf-8")
PYMD

# Run stratified n=100 DFlash2 / DSpark sweep + json_schema check
apptainer exec --rocm --bind /scratch:/scratch "${SIF}" "${PY}" "${PWD}/bench_rx9070/bench_spec_rx9070.py" \
  --llama-server "${LLAMA_BIN}/llama-server" \
  --v1-gguf-dir "${V1_GGUF_CACHE}" \
  --drafters-dir "${DRAFTERS_CACHE}" \
  --output-dir "${SPEC_DIR}" \
  --subset-per-split "${SUBSET_PER_SPLIT}" \
  --seed 42 \
  --ctx-size 4096 \
  --max-tokens 1024 \
  --ngl 99 \
  --ngld 99 \
  --warmup 2 \
  --retries 3 \
  --smoke \
  --resume

(cd "${SPEC_DIR}" && sha256sum llama_bench.json llama_bench.md subset_ids.json spec_summary.json spec_summary.md env.txt > scores.sha256)
