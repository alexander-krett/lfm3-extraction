# LFM3-1.7B Structured JSON Extraction

Fine-tuning, GGUF conversion, quantization, and edge-deployment verification for [`LiquidAI/LFM3-1.7B`](https://huggingface.co/LiquidAI/LFM3-1.7B) trained on [`LiquidAI/structured-extraction`](https://huggingface.co/datasets/LiquidAI/structured-extraction).

## Hugging Face Repositories (`v1.0`)

- **Merged SafeTensors**: [`akrett/LFM3-1.7B-extraction`](https://huggingface.co/akrett/LFM3-1.7B-extraction)
- **GGUF Quantizations**: [`akrett/LFM3-1.7B-extraction-GGUF`](https://huggingface.co/akrett/LFM3-1.7B-extraction-GGUF)

## Slurm recovery and evaluation

The ROCm pipeline stages code under a unique project directory and records job IDs and dependencies in `pipeline.json`. Each job writes to `/srv/slurm/outputs/<job_id>/`. Check progress with `squeue -u "$USER"` and count the synced JSONL records. The wrapper copies the complete Slurm log at exit.

Jobs that fetch upstream artifacts over SSH (`slurm/04`–`06` when `UPSTREAM_JOB_ID` is set, and `slurm/07`) require `CTRL_TARGET` (e.g. `user@slurm-ctrl`) and `SLURM_SSH_KEY` (path to your SSH private key), with optional `SLURM_KNOWN_HOSTS` (defaults to `${HOME}/.ssh/known_hosts`).

The production sequence runs the v1 baseline, training, conversion, quantization, v2 evaluation and paired comparison. To **launch a new recovery run** with staged HF predictions and a passing preflight configuration, use the dataset names on the controller.

```bash
HF_DATASET="<hf-recovery-dataset>" slurm/submit_pipeline.sh recover "<preflight-dataset>"
```

Keep approved v1 HF prediction files and their `manifest_hf.json` together in `resume_state/`. Preserve original files separately. Decoder version 2 requires fresh GGUF predictions when migrating from older versions. For compatible interrupted v2 runs, stage a new bundle using `--include gguf --extra-job-id <evaluation-job> --extra-include eval_v2` with the quantization job as the primary job. Resume with the same configuration and split selection. The evaluator retries transport failures and keeps completed model responses, including incorrect predictions.

The comparison job checks exact split membership, uniqueness and transport status before producing `comparison_report/`. Review `release_gates.json` alongside `comparison.md` and `pareto.csv`. Pareto membership uses model size, median latency and normalized field accuracy separately for raw and schema-constrained inference. HF latency is amortized over each batch. Legacy HF timing is excluded from paired latency comparisons.

## Local Layout

```text
.
├── copy_of_lfm3_sft_with_trl-2.py   # Colab LoRA SFT training script
├── convert_and_quantize.sh          # Converts merged HF weights -> F16/Q8_0/Q4_K_M GGUF
├── verify_extraction.py             # Offline smoke test + structured-extraction benchmark
├── push_to_hf.py                    # Publishes merged & GGUF repos to Hugging Face
├── hf_cards/                        # Model cards uploaded to Hugging Face
├── LFM3-1.7B-extraction-merged/     # (gitignored) Merged FP16 HF weights
└── gguf/                            # (gitignored) Local GGUFs organized by quant
    ├── f16/
    ├── Q8_0/
    └── Q4_K_M/
```

## Quickstart

1. Install Python dependencies with `uv`:
   ```bash
   uv sync --python 3.12
   ```
2. Convert and quantize (requires `llama-quantize` from `llama.cpp` >= v0.8.0 / b11940):
   ```bash
   ./convert_and_quantize.sh
   ```
3. Run offline smoke tests and dataset verification via `llama-server`:
   ```bash
   .venv/bin/python verify_extraction.py --smoke --dataset-n 20 --splits test_unseen
   ```
4. Preview the Hugging Face upload before manual publication.
   ```bash
   .venv/bin/python push_to_hf.py --tag v2.0 --dry-run
   ```

## Edge Deployment Notes (4 GB Arduino UNO Q)

- `Q4_K_M` (`1.02 GiB`) achieved **100.0% valid JSON** and **100.0% field accuracy** on 20 unseen document types while using ~1.55–1.58 GB RSS at `ctx=4096`.
- Always disable reasoning (`--reasoning off --no-reasoning-preserve` in `llama-server`), because `chat_template.jinja` defaults `enable_thinking` to `true` while training used `enable_thinking=False`.
- Pass `response_format: {"type": "json_schema", ...}` at inference to guarantee valid schema-compliant JSON.

## Benchmarks

- **AMD Radeon RX 9070 (`DFlash2` vs `DSpark` & `350M` full-dataset eval):** [`bench_rx9070/README.md`](bench_rx9070/README.md)
  - Fine-tuned `LFM3-1.7B v1` (`Q4_K_M`) + `DFlash2 Q8` hits **644.9 t/s** (**2.80×**), `303 ms` median latency, and **96.58%** field accuracy (`n=100` subset).
  - Fine-tuned `LFM3-1.7B v1` (`F16`) + `DFlash2 Q8` hits **534.4 t/s** (**4.28×**), **100.0%** parity, and **97.11%** field accuracy.
  - Beats the best 350M baseline (`LFM2.5-350M Q4_K_M+schema`: `61.39%` / `60.85%` field acc, `445 t/s`, `361 ms`) on both accuracy (**`+35 pts`**) and speed (**`1.45×`** decode).
- **4 GB Arduino UNO Q (QRB2210 CPU, Vulkan/OpenCL/Hexagon & speculative decoding):** [`bench_uno_q/README.md`](bench_uno_q/README.md)

## License

- **Repository code**: Licensed under the **Apache License 2.0** — see [`LICENSE`](LICENSE).
- **Model weights**: This repository contains code and benchmark summaries only; no model weights are stored here. The base model ([`LiquidAI/LFM3-1.7B`](https://huggingface.co/LiquidAI/LFM3-1.7B)) and the derived fine-tuned checkpoints on Hugging Face are governed by the [**LFM Open License v1.0**](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/LICENSE) (free for research, education, and non-profit use, and commercial use under $10M annual revenue).
