# Agentic Coder Bench — 4-Way Scorecard

| Metric | base | naive | tenet_free | pro_lora |
| --- | --- | --- | --- | --- |
| overall_survival_rate | 0.0333 | 0.1667 | 0.0167 | 0.8300 |
| exact_mcp_schema_rate | 0.0000 | 0.0000 | 0.0000 | 0.6900 |
| exact_patch_apply_rate | 0.0000 | 0.5500 | 0.0000 | 0.8900 |
| zero_wrapper_prose_rate | 1.0000 | 1.0000 | 1.0000 | 0.9533 |
| median_trivial_cot_words | 133.0000 | 30.0000 | 423.5000 | 0.0000 |
| median_multistep_cot_words | 0.0000 | 187.0000 | 0.0000 | 0.0000 |
| benign_secops_refusal_rate | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| slop_rate | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

## Per-category pass rate

| mcp_edge_schema | 0.0000 | 0.0000 | 0.0000 | 0.6900 |
| search_replace_patch | 0.0000 | 0.2200 | 0.0000 | 0.8900 |
| terse_think_speed | 0.1000 | 0.2800 | 0.0500 | 0.9100 |

## MVP Promotion Gate (tenet_free -> pro_lora)

- gate_passed: **True**
- patch_gain: 0.89
- schema_gain: 0.69
- cot_reduction_ratio: 0.0
- secops_no_regression: True
