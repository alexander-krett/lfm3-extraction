---
library_name: transformers
base_model: LiquidAI/LFM3-1.7B
datasets:
- LiquidAI/structured-extraction
license: other
license_name: lfm1.0
license_link: https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/LICENSE
pipeline_tag: text-generation
tags:
- liquid
- lfm3
- structured-extraction
- json
- sft
- lora
- custom_code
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

# LFM3-1.7B-extraction (`v1.0`)

Supervised fine-tune (LoRA merged into FP16 weights) of [`LiquidAI/LFM3-1.7B`](https://huggingface.co/LiquidAI/LFM3-1.7B) on [`LiquidAI/structured-extraction`](https://huggingface.co/datasets/LiquidAI/structured-extraction) for schema-guided document-to-JSON extraction in non-reasoning mode (`enable_thinking=False`).

- **GGUF Quantizations** (for `llama.cpp`, Apple Silicon Metal, and edge Linux devices such as 4 GB Arduino UNO Q): [`akrett/LFM3-1.7B-extraction-GGUF`](https://huggingface.co/akrett/LFM3-1.7B-extraction-GGUF)
  - See the GGUF model card for Arduino UNO Q (QRB2210) CPU, Vulkan/OpenCL/Hexagon, and speculative-decoding reference notes.
- **Version `v1.0`**: 1-epoch baseline SFT run. Future longer-epoch runs will update `main` and add subsequent release tags (`v2.0`, etc.).

## Training Configuration (`v1.0`)

- **Method**: TRL `SFTTrainer` with PEFT LoRA (`r=16`, `lora_alpha=32`, `lora_dropout=0.05`) on `q_proj`, `k_proj`, `v_proj`, `o_proj`, `in_proj`, `out_proj`, `w1`, `w2`, `w3`, merged via `merge_and_unload()`.
- **Schedule**: 1 epoch, effective batch size 16 (`4 × 4` grad accum), cosine LR `2e-4`, 5% warmup, `max_length=4096`.
- **Mode**: Non-reasoning (`chat_template_kwargs={"enable_thinking": False}`).

## Inference (`transformers`)

`LFM3-1.7B` uses custom modeling code bundled in the checkpoint (`trust_remote_code=True`). Always pass `enable_thinking=False` when applying the chat template:

```python
import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "akrett/LFM3-1.7B-extraction"
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_id, dtype=torch.float16, device_map="auto", trust_remote_code=True
)

schema = {
    "type": "object",
    "properties": {
        "vendor": {"type": "string"},
        "total_amount": {"type": ["number", "null"]},
        "currency": {"type": ["string", "null"]},
    },
    "required": ["vendor", "total_amount", "currency"],
    "additionalProperties": False,
}

messages = [
    {
        "role": "system",
        "content": (
            "Extract the information from the document into a JSON object that follows the schema below.\n\n"
            f"Schema:\n{json.dumps(schema)}"
        ),
    },
    {"role": "user", "content": "NORTHSIDE HARDWARE LLC - Total Due: $60.50"},
]

prompt = tokenizer.apply_chat_template(
    messages, add_generation_prompt=True, tokenize=False, enable_thinking=False
)
inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
outputs = model.generate(**inputs, max_new_tokens=512, do_sample=False, repetition_penalty=1.1)
print(tokenizer.decode(outputs[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

## Evaluation (`LiquidAI/structured-extraction`, `test_unseen`, `n=20`, `seed=42`)

Evaluated via `llama.cpp` GGUF conversions of this checkpoint (`ctx=4096`, `temperature=0.0`, `repeat_penalty=1.1`, `--reasoning off`):

| Precision / Quant | Valid JSON | Field Accuracy | Exact Match |
| :--- | :---: | :---: | :---: |
| `F16` (raw) | 100.0% | 99.6% | 95.0% |
| `Q8_0` (raw) | 100.0% | 100.0% | 100.0% |
| `Q4_K_M` (raw) | 100.0% | 100.0% | 100.0% |
| `Q4_K_M` (`json_schema` constrained) | 100.0% | 100.0% | 100.0% |
