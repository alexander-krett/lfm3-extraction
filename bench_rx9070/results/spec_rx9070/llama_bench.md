# RX 9070 llama-bench (`pp512`, `tg128`, `-ngl 99 -r 5`)

| Model | Size (MiB) | Test | Avg t/s | Std t/s |
| :--- | :---: | :---: | :---: | :---: |
| `LFM3-1.7B-extraction-f16.gguf` | 3298.2 | `pp512` | 16924.0 | 1165.6 |
| `LFM3-1.7B-extraction-f16.gguf` | 3298.2 | `tg128` | 136.3 | 0.8 |
| `LFM3-1.7B-extraction-Q8_0.gguf` | 1752.8 | `pp512` | 17027.4 | 714.6 |
| `LFM3-1.7B-extraction-Q8_0.gguf` | 1752.8 | `tg128` | 222.4 | 1.0 |
| `LFM3-1.7B-extraction-Q4_K_M.gguf` | 1040.8 | `pp512` | 14201.8 | 255.5 |
| `LFM3-1.7B-extraction-Q4_K_M.gguf` | 1040.8 | `tg128` | 271.7 | 0.8 |
| `LFM3-1.7B-QAD-Q4_0.gguf` | 993.1 | `pp512` | 17579.2 | 608.2 |
| `LFM3-1.7B-QAD-Q4_0.gguf` | 993.1 | `tg128` | 285.2 | 3.6 |
