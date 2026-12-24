# RX 9070 Benchmarks (`DFlash2` vs `DSpark` & `350M` Eval)

Source-of-truth scripts and compact summary results for **AMD Radeon RX 9070** (`gfx1201`, 16,304 MiB VRAM, ROCm, `llama.cpp 1.2.0-dev` spec build) benchmarks on [`LiquidAI/structured-extraction`](https://huggingface.co/datasets/LiquidAI/structured-extraction). Heavy prediction JSONLs and raw server logs stay gitignored.

## Experiments Run

1. **Speculative Decoding Sweep — `DFlash2` vs `DSpark` (Job 66, `n=100` subset):**
   - Full results: [`results/spec_rx9070/spec_summary.md`](results/spec_rx9070/spec_summary.md) and [`results/spec_rx9070/llama_bench.md`](results/spec_rx9070/llama_bench.md)
   - **`v1_q4__dflash2_q8`:** **644.9 t/s** avg (**2.80×** vs baseline `230.0 t/s`), `99.0%` parity, **`96.58%`** field accuracy, `303.3 ms` median latency (`+schema`: `643.5 t/s`, `2.81×`).
   - **`v1_f16__dflash2_q8`:** **534.4 t/s** avg (**4.28×** vs baseline `124.8 t/s`), **`100.0%`** parity, **`97.11%`** field accuracy, `335.5 ms` median latency.
   - **`DSpark`** achieved higher draft acceptance (`75.7–77.4%` vs `63.9–67.7%`) on fine-tuned targets, while **`DFlash2`** was consistently faster end-to-end (`644.9` vs `448.4 t/s` on `v1_q4`, `534.4` vs `370.5 t/s` on `v1_f16`).
   - **Regular base `LFM3-1.7B` (`base_q4`):** `38.56%` field acc (`1957.2 ms` med lat) baseline, `40.45%` (`825.3 ms`) with `DFlash2 Q8`.
   - **`llama-bench` (`tg128`, `-ngl 99 -r 5`):** `f16` `136.3 t/s`, `Q8_0` `222.4 t/s`, `Q4_K_M` `271.7 t/s`, `QAD-Q4_0` `285.2 t/s`.

2. **350M Full-Dataset Evaluation — `LFM2.5-350M` vs `LFM2-350M-Extract` (Job 68, `test` n=500 / `test_unseen` n=300):**
   - Full results: [`results/eval_350m/summary_350m.md`](results/eval_350m/summary_350m.md) and [`results/eval_350m/llama_bench_350m.json`](results/eval_350m/llama_bench_350m.json)
   - **Best overall 350M:** `lfm25_350m_q4__shared10+schema` — **`61.39%`** / **`60.85%`** field acc, `4.0%` / `4.0%` exact match, **`100.0%`** schema compliance, `0.0%` truncation, `444.6` / `443.9 t/s`, `360.8` / `365.9 ms` med latency.
   - **`LFM2-350M-Extract` without schema:** `86.3–94.2%` valid strict JSON, yet **`0.0%`** schema compliance and **`3.48–6.77%`** field acc across all 3 unconstrained configs (including `native_extract`).
   - **`Q8_0` vs `Q4_K_M` (unconstrained `LFM2.5-350M`):** `Q8_0` improved field acc from `33.19%` → `41.96%` (`test`) and `27.88%` → `34.29%` (`test_unseen`) at the same `~496 t/s` decode speed.
   - **Fix note:** Job 67 failed on `ext-06183` (Hindi payslip, `prompt_n=4415`) because `--ctx-size 4096` overflowed. Job 68 ran cleanly with `CTX_SIZE=8192` across all 8 configs × 2 splits (`6,400` docs, `0` infra errors).

## Cross-Model Comparison (`AMD Radeon RX 9070`)

### Full Dataset (`test` n=500 / `test_unseen` n=300)

| Model / Config | Schema OK (`test` / `unseen`) | Field Acc (`test` / `unseen`) | Exact Match (`test` / `unseen`) | Decode t/s | Med Lat (`test` / `unseen`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **LFM3-1.7B FT `v1` `Q8_0`** | `99.6%` / `99.7%` | **`97.23%`** / `96.49%` | **`80.8%`** / `76.0%` | `180` | `804` / `814 ms` |
| **LFM3-1.7B FT `v1` `F16`** | `99.6%` / `99.7%` | `97.19%` / `96.52%` | **`80.8%`** / **`76.3%`** | `120` | `1160` / `1171 ms` |
| **LFM3-1.7B FT `v1` `BF16` (HF)** | `98.8%` / `96.7%` | `97.05%` / **`96.71%`** | **`80.8%`** / `75.3%` | `160–186` | `912` / `702 ms` |
| **LFM3-1.7B FT `v1` `Q4_K_M+schema`** | **`100.0%`** / **`100.0%`** | `96.52%` / `95.95%` | `78.6%` / `73.0%` | `209` | `723` / `728 ms` |
| **LFM2.5-350M `Q4_K_M+schema`** | **`100.0%`** / **`100.0%`** | `61.39%` / `60.85%` | `4.0%` / `4.0%` | **`445`** | **`361` / `366 ms`** |
| **LFM2-350M-Extract `Q4_K_M+schema`** | `99.8%` / `98.7%` | `62.58%` / `59.24%` | `3.4%` / `2.3%` | `401–407` | `407` / `410 ms` |
| **LFM2.5-350M `Q8_0` (no schema)** | `32.0%` / `24.7%` | `41.96%` / `34.29%` | `1.8%` / `2.0%` | `496` | `389` / `402 ms` |
| **LFM2.5-350M `Q4_K_M` (no schema)** | `18.6%` / `13.7%` | `33.19%` / `27.88%` | `0.6%` / `0.7%` | `496` | `367` / `399 ms` |
| **LFM2-350M-Extract (no schema)** | `0.0%` / `0.0%` | `3.48–6.77%` | `0.0%` / `0.0%` | `496–500` | `703–1045 ms` |

### Speculative Decoding Subset (`n=100`, Job 66)

| Config | Field Acc | Decode t/s (avg) | Speedup | Med Lat |
| :--- | :---: | :---: | :---: | :---: |
| **LFM3-1.7B FT `v1_q4` + `DFlash2 Q8` (`+schema`)** | **`96.58%`** | **`643.5`** | **2.81×** | **`303.0 ms`** |
| **LFM3-1.7B FT `v1_q4` + `DFlash2 Q8`** | **`96.58%`** | **`644.9`** | **2.80×** | **`303.3 ms`** |
| **LFM3-1.7B FT `v1_f16` + `DFlash2 Q8`** | **`97.11%`** | `534.4` | **4.28×** | `335.5 ms` |
| **LFM3-1.7B FT `v1_q4` (no spec)** | `96.38%` | `230.0` | `1.00×` | `649.1 ms` |
| **LFM3-1.7B regular `base_q4` + `DFlash2 Q8`** | `40.45%` | `575.3` | `2.39×` | `825.3 ms` |
| **LFM3-1.7B regular `base_q4` (no spec)** | `38.56%` | `240.2` | `1.00×` | `1957.2 ms` |

Fine-tuned `LFM3-1.7B v1_q4` + `DFlash2 Q8` beats the best 350M model (`LFM2.5-350M Q4_K_M+schema`) on every axis: **`+35 pts` field accuracy** (`96.6%` vs `61.4%`), **`1.45×` faster decode** (`644.9` vs `444.6 t/s`), and lower median latency (`303 ms` vs `361 ms`).

## Re-run Commands

```bash
# Full RX 9070 benchmark suite (builds llama.cpp spec, runs Job 66 + Job 68)
slurm/submit_rx9070_bench.sh

# Clean 350M rerun with 8192 context (required for dense non-Latin prompts)
CTX_SIZE=8192 DATASET_N=-1 sbatch slurm/10-eval-350m.sbatch
```

## Notes

- Raw `env.txt` from Job 66 is intentionally omitted from git; hardware summary is captured above.
- Checksums: `bench_rx9070/results/spec_rx9070/scores.sha256` (omitting `env.txt`) and `bench_rx9070/results/eval_350m/scores.sha256` (verify with `sha256sum -c --ignore-missing` since `predictions/*.jsonl` are gitignored).
