---
library_name: gguf
base_model: akrett/LFM3-1.7B-extraction
base_model_relation: quantized
datasets:
- LiquidAI/structured-extraction
license: other
license_name: lfm1.0
license_link: https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/LICENSE
pipeline_tag: text-generation
tags:
- gguf
- lfm3
- structured-extraction
- json
- llama.cpp
- edge
- arduino-uno-q
language:
- en
- ar
- zh
- fr
- de
- it
- ja
- ko
- pt
- es
- vi
- th
- id
- hi
- ru
- pl
---

# LFM3-1.7B-extraction-GGUF (`v1.0`)

GGUF conversions of [`akrett/LFM3-1.7B-extraction`](https://huggingface.co/akrett/LFM3-1.7B-extraction) (a 1-epoch LoRA SFT fine-tune of [`LiquidAI/LFM3-1.7B`](https://huggingface.co/LiquidAI/LFM3-1.7B) on [`LiquidAI/structured-extraction`](https://huggingface.co/datasets/LiquidAI/structured-extraction)), ready for `llama.cpp`, Apple Silicon Metal, and ARM64 edge Linux boards such as the **4 GB Arduino UNO Q**.

- **Version `v1.0`**: 1-epoch baseline release (`revision="v1.0"`). Future longer-epoch runs will update `main` and add new release tags (`v2.0`, etc.).
- **Compatibility**: Requires `llama.cpp` >= v0.8.0 (build `b11940`+) with native `lfm3` support.

## Available Quantizations & Benchmarks

Benchmarked with `llama.cpp` (`build b1b70d90 / 12359`) on an **Apple M2 Pro (16 GB unified memory, Metal)** and evaluated on 20 unseen document types (`LiquidAI/structured-extraction`, `test_unseen`, `seed=42`, `ctx=4096`, `temperature=0.0`, `repeat_penalty=1.1`):

| File | Size | Server RSS (`ctx=4096`) | `pp512` (t/s) | `tg128` (t/s) | Valid JSON | Field Acc | Exact Match |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `LFM3-1.7B-extraction-f16.gguf` | 3.47 GB (`3.22 GiB`) | 3,798 MB | 1,770.9 | 43.3 | 100.0% | 99.6% | 95.0% |
| `LFM3-1.7B-extraction-Q8_0.gguf` | 1.85 GB (`1.71 GiB`) | 2,151 MB | 1,444.8 | 76.2 | 100.0% | 100.0% | 100.0% |
| `LFM3-1.7B-extraction-Q4_K_M.gguf` | 1.10 GB (`1.02 GiB`) | 1,553 MB | 1,362.5 | 111.4 | 100.0% | 100.0% | 100.0% |

> **Recommended for 4 GB Arduino UNO Q**: `LFM3-1.7B-extraction-Q4_K_M.gguf` (~1.55 GB RSS at `ctx=4096`, ~2.4 GB left for Debian OS and application code, with zero observed accuracy drop on the 20-sample `test_unseen` set).

## RX 9070 Full-Dataset Evaluation & Speculative Decoding

Benchmarked on **AMD Radeon RX 9070** (`gfx1201`, 16 GB VRAM, ROCm, `llama.cpp 1.2.0-dev`) against [`LiquidAI/structured-extraction`](https://huggingface.co/datasets/LiquidAI/structured-extraction).

### Full Dataset (`test` n=500 / `test_unseen` n=300)

| Model / Config | Schema OK (`test` / `unseen`) | Field Acc (`test` / `unseen`) | Exact Match (`test` / `unseen`) | Decode t/s | Med Lat (`test` / `unseen`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`LFM3-1.7B-extraction` `Q8_0`** | `99.6%` / `99.7%` | **`97.23%`** / `96.49%` | **`80.8%`** / `76.0%` | `180` | `804` / `814 ms` |
| **`LFM3-1.7B-extraction` `F16`** | `99.6%` / `99.7%` | `97.19%` / `96.52%` | **`80.8%`** / **`76.3%`** | `120` | `1160` / `1171 ms` |
| **`LFM3-1.7B-extraction` `Q4_K_M+schema`** | **`100.0%`** / **`100.0%`** | `96.52%` / `95.95%` | `78.6%` / `73.0%` | `209` | `723` / `728 ms` |
| `LFM2.5-350M` `Q4_K_M+schema` | `100.0%` / `100.0%` | `61.39%` / `60.85%` | `4.0%` / `4.0%` | `445` | `361` / `366 ms` |
| `LFM2-350M-Extract` `Q4_K_M+schema` | `99.8%` / `98.7%` | `62.58%` / `59.24%` | `3.4%` / `2.3%` | `401–407` | `407` / `410 ms` |

### Speculative Decoding (`DFlash2` vs `DSpark`, `n=100` subset)

| Config | Field Acc | Decode t/s (avg) | Speedup | Parity | Med Lat |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Q4_K_M` + `DFlash2 Q8` (`+schema`)** | **`96.58%`** | **`643.5`** | **2.81×** | `99.0%` | **`303.0 ms`** |
| **`Q4_K_M` + `DFlash2 Q8`** | **`96.58%`** | **`644.9`** | **2.80×** | `99.0%` | **`303.3 ms`** |
| **`F16` + `DFlash2 Q8`** | **`97.11%`** | `534.4` | **4.28×** | **`100.0%`** | `335.5 ms` |
| `Q4_K_M` (no spec) | `96.38%` | `230.0` | `1.00×` | — | `649.1 ms` |
| Regular `LFM3-1.7B` `base_q4` + `DFlash2 Q8` | `40.45%` | `575.3` | `2.39×` | `56.0%` | `825.3 ms` |
| Regular `LFM3-1.7B` `base_q4` (no spec) | `38.56%` | `240.2` | `1.00×` | — | `1957.2 ms` |

> Fine-tuned `Q4_K_M` + `DFlash2 Q8` outperforms the best 350M model (`LFM2.5-350M Q4_K_M+schema`) on both accuracy (**`+35 pts` field acc**, `96.6%` vs `61.4%`) and speed (**`1.45×` faster decode**, `303 ms` vs `361 ms` median latency). On dense non-Latin prompts (e.g. Hindi payslips), use `--ctx-size 8192` with 350M tokenizers (`prompt_n` up to `4,415`).

## Edge Deployment Notes: 4 GB Arduino UNO Q (QRB2210)

Reference measurements below were gathered on a 4 GB Arduino UNO Q (4× Kryo-V2 CPU, Debian ARM64, `llama.cpp 1.2.0-dev` / `b13638`, `ctx=2048`, `threads=4`, greedy `temp=0`, `--reasoning off`) using base **`LiquidAI/LFM3-1.7B-QAD-Q4_0.gguf`** (not yet re-measured on the fine-tuned `Q4_K_M` file):

- **Recommended mode:** **CPU-only (`-ngl 0 -t 4`)** — **4.0–4.8 t/s decode**, **14.0–14.5 t/s prompt eval**, **~1.97 GiB** peak RSS (`ctx=2048`). Keep `--cache-prompt` enabled (default) to reuse the shared system prompt KV prefix across repeated extractions.
- **GPU / NPU backends on Debian are not usable in `llama.cpp` `b13638`:**
  - **Vulkan (`Turnip Adreno 702`, Mesa 26.1.6):** full (`-ngl 99`) and draft-only (`-ngld 99`) offload dropped prefill to `0.26–0.74 t/s` and crashed with `ggml_vulkan: device lost on Vulkan0`.
  - **OpenCL (`RUSTICL_ENABLE=freedreno`, `FD702`):** dropped by `ggml_opencl` as `unsupported GPU 'FD702'`.
  - **Hexagon (`HTP`):** no `libcdsprpc.so` / CDSP on QRB2210.
- **Speculative decoding slows down LFM3-1.7B on Kryo-V2 CPU** (all configs matched `base_cpu` identically):
  - **Neural drafters (`DFlash2` / `DSpark`, `Q4_0` & `Q8_0`):** **0.45×–0.48×** avg vs `base_cpu` (**0.70–0.92 t/s** prose, **3.31–3.54 t/s** synthetic JSON even at 75–84% draft acceptance) and raised peak RSS to **2.4–2.6 GiB**.
  - **Zero-cost n-gram (`ngram-simple`, `ngram-map-k`, `ngram-cache`):** **0.68×–0.82×** avg vs `base_cpu` on real `LiquidAI/structured-extraction` `test_unseen` prompts (best: `ngram-map-k` `m=8` at `3.32` vs `3.83 t/s` on `sub_2`; `ngram-simple` `m=4` matched/edged prose at `4.62` vs `4.53 t/s`). Small-batch verification (`k=4–8`) on Kryo-V2 cost `~176–218 ms` per rejected draft token — nearly equal to normal decode (`220–261 ms/tok`).
- For faster UNO Q latency, consider smaller/specialized models (e.g., `Qwen3.5-0.8B-Q4_0` at ~8.5 t/s on the same board, or `LFM2-350M-Extract-GGUF` / `LFM2.5-350M-QAD-Q4_0`).

## Usage (`llama.cpp`)

> [!IMPORTANT]
> The bundled chat template defaults `enable_thinking` to `true`, whereas this model was fine-tuned in non-reasoning mode (`enable_thinking=False`). Always pass `--reasoning off --no-reasoning-preserve` so the model outputs JSON directly instead of `<think>` blocks.

### Quick CLI Test

```bash
llama-cli -hf akrett/LFM3-1.7B-extraction-GGUF:Q4_K_M \
  --reasoning off \
  --temp 0 \
  --repeat-penalty 1.1
```

### Local / Edge Server with JSON-Schema Constrained Decoding

```bash
llama-server -hf akrett/LFM3-1.7B-extraction-GGUF:Q4_K_M \
  --ctx-size 4096 \
  --parallel 1 \
  --jinja \
  --reasoning off \
  --no-reasoning-preserve \
  --port 8080
```

Send requests to `http://127.0.0.1:8080/v1/chat/completions` with `response_format: {"type": "json_schema", "json_schema": {"name": "extraction", "strict": true, "schema": <your_schema>}}` to guarantee valid schema-conforming JSON.
