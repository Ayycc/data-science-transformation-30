# Agent trajectory evaluation report

All traces are **SYNTHETIC**. Numbers below are produced by `make run`.

- Sessions: 400
- Mode classification accuracy: 100.0%
- Naive success rate (final answer match): 72.5% (290/400)
- Trajectory-aware success rate: 40.0% (160/400)
- Over-credited sessions (naive success, trajectory fail): 130 (32.5%)

## Detector quality

| Mode | Support | Precision | Recall | F1 |
|---|---|---|---|---|
| success | 160 | 1.000 | 1.000 | 1.000 |
| ungrounded_success | 40 | 1.000 | 1.000 | 1.000 |
| loop | 40 | 1.000 | 1.000 | 1.000 |
| schema_invalid | 30 | 1.000 | 1.000 | 1.000 |
| premature_stop | 30 | 1.000 | 1.000 | 1.000 |
| cost_blowup | 30 | 1.000 | 1.000 | 1.000 |
| tool_error_ignored | 30 | 1.000 | 1.000 | 1.000 |
| answer_mismatch | 40 | 1.000 | 1.000 | 1.000 |

Quarantined malformed rows are counted in `metrics.json` under `parse`.
