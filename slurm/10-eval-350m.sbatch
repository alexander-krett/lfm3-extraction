#!/usr/bin/env bash
#SBATCH --job-name=lfm-eval-350m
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
CACHE_350M="/scratch/hf-cache/350m_gguf"
OUT_350M="${GPU_OUTPUT_DIR}/eval_350m"
DATASET_N="${DATASET_N:--1}"
CTX_SIZE="${CTX_SIZE:-8192}"

mkdir -p "${CACHE_350M}" "${OUT_350M}"

# Resolve exact HF commit SHAs + filenames for LFM2.5-350M-GGUF and LFM2-350M-Extract-GGUF
apptainer exec --rocm --bind /scratch:/scratch "${SIF}" "${PY}" - "${CACHE_350M}" "${OUT_350M}/models_config_350m.json" <<'PY'
import json
import sys
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download

cache_root = Path(sys.argv[1])
out_cfg = Path(sys.argv[2])
api = HfApi()

def pick_files(repo_id: str, subdir: str):
    info = api.model_info(repo_id, files_metadata=True)
    rev = info.sha
    ggufs = sorted(s.rfilename for s in info.siblings if s.rfilename.endswith(".gguf"))
    print(f"{repo_id}@{rev}: {ggufs}")

    def find_match(patterns):
        for pat in patterns:
            for f in ggufs:
                if pat.lower() in f.lower():
                    return f
        return None

    q4 = find_match(["Q4_K_M.gguf", "QAD-Q4_0.gguf", "Q4_0.gguf"])
    hi = find_match(["Q8_0.gguf", "F16.gguf", "BF16.gguf"])
    if not q4 or not hi:
        raise RuntimeError(f"Could not resolve Q4/hi GGUFs for {repo_id}: {ggufs}")

    local_dir = cache_root / subdir
    local_dir.mkdir(parents=True, exist_ok=True)
    q4_path = hf_hub_download(repo_id=repo_id, filename=q4, revision=rev, local_dir=str(local_dir))
    hi_path = hf_hub_download(repo_id=repo_id, filename=hi, revision=rev, local_dir=str(local_dir))
    return rev, q4_path, hi_path, q4, hi

rev25, q4_25, hi_25, q4_25_name, hi_25_name = pick_files("LiquidAI/LFM2.5-350M-GGUF", "lfm25_350m")
rev2e, q4_2e, hi_2e, q4_2e_name, hi_2e_name = pick_files("LiquidAI/LFM2-350M-Extract-GGUF", "lfm2_350m_extract")

configs = [
    {"config_id": "lfm25_350m_q4__shared10", "repo_id": "LiquidAI/LFM2.5-350M-GGUF", "revision": rev25, "model_path": q4_25, "prompt_variant": "shared10", "constrained": False},
    {"config_id": "lfm25_350m_q4__shared10+schema", "repo_id": "LiquidAI/LFM2.5-350M-GGUF", "revision": rev25, "model_path": q4_25, "prompt_variant": "shared10", "constrained": True},
    {"config_id": "lfm25_350m_hi__shared10", "repo_id": "LiquidAI/LFM2.5-350M-GGUF", "revision": rev25, "model_path": hi_25, "prompt_variant": "shared10", "constrained": False},
    {"config_id": "lfm2_extract_350m_q4__shared10", "repo_id": "LiquidAI/LFM2-350M-Extract-GGUF", "revision": rev2e, "model_path": q4_2e, "prompt_variant": "shared10", "constrained": False},
    {"config_id": "lfm2_extract_350m_q4__shared10+schema", "repo_id": "LiquidAI/LFM2-350M-Extract-GGUF", "revision": rev2e, "model_path": q4_2e, "prompt_variant": "shared10", "constrained": True},
    {"config_id": "lfm2_extract_350m_hi__shared10", "repo_id": "LiquidAI/LFM2-350M-Extract-GGUF", "revision": rev2e, "model_path": hi_2e, "prompt_variant": "shared10", "constrained": False},
    {"config_id": "lfm2_extract_350m_q4__native", "repo_id": "LiquidAI/LFM2-350M-Extract-GGUF", "revision": rev2e, "model_path": q4_2e, "prompt_variant": "native_extract", "constrained": False},
    {"config_id": "lfm2_extract_350m_q4__native+schema", "repo_id": "LiquidAI/LFM2-350M-Extract-GGUF", "revision": rev2e, "model_path": q4_2e, "prompt_variant": "native_extract", "constrained": True},
]

out_cfg.write_text(json.dumps(configs, indent=2) + "\n", encoding="utf-8")
print(f"Resolved 350M models -> {out_cfg}")
print(f"  LFM2.5-350M: {q4_25_name}, {hi_25_name}")
print(f"  LFM2-350M-Extract: {q4_2e_name}, {hi_2e_name}")
PY

# Run llama-bench across unique downloaded 350M GGUFs
apptainer exec --rocm --bind /scratch:/scratch "${SIF}" bash -euo pipefail -c "
  export LD_LIBRARY_PATH='${LLAMA_BIN}':\"\${LD_LIBRARY_PATH:-}\"
  MODEL_ARGS=()
  while IFS= read -r p; do
    MODEL_ARGS+=(-m \"\$p\")
  done < <('${PY}' -c '
import json
cfgs = json.load(open(\"${OUT_350M}/models_config_350m.json\"))
seen = []
for c in cfgs:
    if c[\"model_path\"] not in seen:
        seen.append(c[\"model_path\"])
        print(c[\"model_path\"])
')
  '${LLAMA_BIN}/llama-bench' \"\${MODEL_ARGS[@]}\" -ngl 99 -p 512 -n 128 -r 5 -o json > '${OUT_350M}/llama_bench_350m.json'
"

EXTRA_ARGS=()
if [[ "${DATASET_N}" == "-1" ]]; then
  EXTRA_ARGS+=(--require-complete)
fi

apptainer exec --rocm --bind /scratch:/scratch "${SIF}" "${PY}" "${PWD}/bench_rx9070/eval_350m.py" \
  --llama-server "${LLAMA_BIN}/llama-server" \
  --models-config "${OUT_350M}/models_config_350m.json" \
  --output-dir "${OUT_350M}" \
  --splits test test_unseen \
  --dataset-n "${DATASET_N}" \
  --ctx-size "${CTX_SIZE}" \
  --max-tokens 1024 \
  --ngl 99 \
  --warmup 2 \
  --retries 3 \
  --resume --retry-failed \
  "${EXTRA_ARGS[@]}"

(cd "${OUT_350M}" && sha256sum models_config_350m.json llama_bench_350m.json manifest_350m.json summary_350m.json summary_350m.csv summary_350m.md predictions/*.jsonl > scores.sha256)
