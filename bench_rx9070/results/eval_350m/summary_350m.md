# 350M Structured Extraction Evaluation (`RX 9070`)

| Config | Split | Prompt | Schema | n | Valid (tol / strict) | Schema OK | Field Acc (norm / strict) | Exact (norm / strict) | Trunc | Med TTFT (ms) | Med Lat (ms) | Decode t/s |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `lfm25_350m_q4__shared10` | `test` | `shared10` | no | 500 | 82.2% / 30.2% | 18.6% | 33.19% / 9.59% | 0.6% / 0.0% | 0.0% | 39.9 | 367.2 | 496.0 |
| `lfm25_350m_q4__shared10` | `test_unseen` | `shared10` | no | 300 | 87.7% / 37.0% | 13.7% | 27.88% / 9.77% | 0.7% / 0.0% | 0.0% | 36.5 | 399.1 | 494.5 |
| `lfm25_350m_q4__shared10+schema` | `test` | `shared10` | yes | 500 | 100.0% / 100.0% | 100.0% | 61.39% / 60.97% | 4.0% / 3.4% | 0.0% | 44.2 | 360.8 | 444.6 |
| `lfm25_350m_q4__shared10+schema` | `test_unseen` | `shared10` | yes | 300 | 100.0% / 100.0% | 100.0% | 60.85% / 60.60% | 4.0% / 4.0% | 0.0% | 39.5 | 365.9 | 443.9 |
| `lfm25_350m_hi__shared10` | `test` | `shared10` | no | 500 | 94.4% / 33.2% | 32.0% | 41.96% / 11.98% | 1.8% / 0.2% | 0.2% | 36.4 | 388.6 | 495.9 |
| `lfm25_350m_hi__shared10` | `test_unseen` | `shared10` | no | 300 | 96.3% / 38.3% | 24.7% | 34.29% / 8.71% | 2.0% / 0.0% | 0.0% | 33.6 | 401.8 | 495.3 |
| `lfm2_extract_350m_q4__shared10` | `test` | `shared10` | no | 500 | 87.0% / 87.0% | 0.0% | 3.48% / 3.43% | 0.0% / 0.0% | 8.2% | 41.4 | 1019.1 | 496.7 |
| `lfm2_extract_350m_q4__shared10` | `test_unseen` | `shared10` | no | 300 | 88.7% / 88.7% | 0.0% | 3.88% / 3.86% | 0.0% / 0.0% | 7.7% | 36.8 | 1045.1 | 496.0 |
| `lfm2_extract_350m_q4__shared10+schema` | `test` | `shared10` | yes | 500 | 99.8% / 99.8% | 99.8% | 62.58% / 62.04% | 3.4% / 3.4% | 0.2% | 41.4 | 407.2 | 401.4 |
| `lfm2_extract_350m_q4__shared10+schema` | `test_unseen` | `shared10` | yes | 300 | 98.7% / 98.7% | 98.7% | 59.24% / 59.06% | 2.3% / 2.3% | 1.3% | 38.2 | 410.2 | 406.6 |
| `lfm2_extract_350m_hi__shared10` | `test` | `shared10` | no | 500 | 89.0% / 89.0% | 0.0% | 4.53% / 4.44% | 0.0% / 0.0% | 5.6% | 37.9 | 985.8 | 496.0 |
| `lfm2_extract_350m_hi__shared10` | `test_unseen` | `shared10` | no | 300 | 86.3% / 86.3% | 0.0% | 5.08% / 5.05% | 0.0% / 0.0% | 7.0% | 34.4 | 1011.1 | 495.6 |
| `lfm2_extract_350m_q4__native` | `test` | `native_extract` | no | 500 | 94.2% / 94.2% | 0.0% | 6.77% / 6.68% | 0.0% / 0.0% | 2.6% | 33.0 | 703.1 | 499.6 |
| `lfm2_extract_350m_q4__native` | `test_unseen` | `native_extract` | no | 300 | 89.3% / 89.3% | 0.0% | 5.19% / 5.16% | 0.0% / 0.0% | 5.3% | 32.0 | 716.5 | 498.6 |
| `lfm2_extract_350m_q4__native+schema` | `test` | `native_extract` | yes | 500 | 98.4% / 98.4% | 98.4% | 58.35% / 57.90% | 2.2% / 2.2% | 1.6% | 31.3 | 401.3 | 402.0 |
| `lfm2_extract_350m_q4__native+schema` | `test_unseen` | `native_extract` | yes | 300 | 99.7% / 99.7% | 99.7% | 59.36% / 59.18% | 2.0% / 2.0% | 0.3% | 30.1 | 413.0 | 400.6 |
