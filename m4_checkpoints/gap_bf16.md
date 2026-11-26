# Single-turn vs. session gap

Tasks compared: 21 (same tasks in both runs)

| Metric | Result |
|---|---|
| Session success | 1/21 (4.8%) |
| Per-turn accuracy, free-running (model's own history) | 42/83 (50.6%) |
| Per-turn accuracy, teacher-forced (correct history) | 65/85 (76.5%) |
| Turns passed before first failure (mean) | 1.76 |

## H1 · error propagation (same turns, both modes)

| Teacher-forced | Free-running | Turns |
|---|---|---|
| pass | pass | 42 |
| pass | fail | 21 |
| fail | pass | 0 |
| fail | fail | 17 |

Turns that pass with the correct history but fail in the real run (pass/fail row) are failures caused by earlier mistakes carried over.

## H2 · long context (teacher-forced only, so no carried-over errors)

| Context at turn start (tokens) | Turns passed |
|---|---|
| < 4k | 24/30 (80.0%) |
| 4–8k | 18/22 (81.8%) |
| 8–12k | 12/14 (85.7%) |
| ≥ 12k | 11/19 (57.9%) |

| Turn index | Turns passed |
|---|---|
| 0 | 17/21 (81.0%) |
| 1 | 16/19 (84.2%) |
| 2 | 15/19 (78.9%) |
| 3 | 10/15 (66.7%) |
| 4 | 5/9 (55.6%) |
| 5 | 2/2 (100.0%) |

## Failure types and diagnostics

| Failure type (teacher-forced) | Turns |
|---|---|
| multi_turn:empty_turn_model_response | 12 |
| multi_turn:instance_state_mismatch | 6 |
| multi_turn:execution_response_mismatch | 2 |

Teacher-forced turns: placeholder arguments 1, steps with several calls 10, calls that hit max_tokens 24.
