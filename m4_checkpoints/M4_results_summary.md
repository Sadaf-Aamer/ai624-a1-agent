# M4 - Host Evaluation and Compression

## Evaluation Results

| Metric | BF16 16K | BF16 40K | Q4_K_M 40K |
|---|---:|---:|---:|
| Tasks passed | 2/33 | 5/33 | 3/33 |
| Success rate | 6.06% | 15.15% | 9.09% |
| Average latency | 26.98s | 66.72s | 28.21s |
| Median latency | 24.71s | 45.48s | 20.95s |

## Failure Breakdown

| Failure type | BF16 16K | BF16 40K | Q4_K_M 40K |
|---|---:|---:|---:|
| llm_error | 12 | 4 | 3 |
| multi_turn:instance_state_mismatch | 7 | 11 | 11 |
| multi_turn:execution_response_mismatch | 6 | 7 | 6 |
| multi_turn:empty_turn_model_response | 6 | 6 | 10 |

## Main Findings

- Increasing BF16 context from 16K to 40K improved task success from 2/33 to 5/33.
- All 12 BF16 16K LLM errors were confirmed as context overflows.
- Q4_K_M reduced model size by 68.49% compared with BF16.
- At 40K, Q4_K_M reduced average latency from 66.72s to 28.21s.
- Q4_K_M passed 3/33 tasks, compared with 5/33 for BF16 at 40K.
- Recorded tool-call validity was 100% across all three runs.

## Model Artifact

Private Kaggle dataset: goharnayyab/qwen3-1-7b-q4-k-m-m4
