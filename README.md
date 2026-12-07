# LFM3-1.7B Structured JSON Extraction

Fine-tuning, GGUF conversion, quantization, and edge-deployment verification for [`LiquidAI/LFM3-1.7B`](https://huggingface.co/LiquidAI/LFM3-1.7B) trained on [`LiquidAI/structured-extraction`](https://huggingface.co/datasets/LiquidAI/structured-extraction).

## Hugging Face Repositories (`v1.0`)

- **Merged SafeTensors**: [`akrett/LFM3-1.7B-extraction`](https://huggingface.co/akrett/LFM3-1.7B-extraction)
- **GGUF Quantizations**: [`akrett/LFM3-1.7B-extraction-GGUF`](https://huggingface.co/akrett/LFM3-1.7B-extraction-GGUF)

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
   .venv/bin/python verify_extraction.py --smoke --dataset-n 20 --split test_unseen
   ```
4. Publish to Hugging Face (`v1.0`):
   ```bash
   .venv/bin/python push_to_hf.py --tag v1.0
   ```

## Edge Deployment Notes (4 GB Arduino UNO Q)

- `Q4_K_M` (`1.02 GiB`) achieved **100.0% valid JSON** and **100.0% field accuracy** on 20 unseen document types while using ~1.55–1.58 GB RSS at `ctx=4096`.
- Always disable reasoning (`--reasoning off --no-reasoning-preserve` in `llama-server`), because `chat_template.jinja` defaults `enable_thinking` to `true` while training used `enable_thinking=False`.
- Pass `response_format: {"type": "json_schema", ...}` at inference to guarantee valid schema-compliant JSON.
