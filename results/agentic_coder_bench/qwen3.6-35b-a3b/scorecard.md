# Agentic Coder Bench — 4-Way Scorecard

| Metric | base | naive | tenet_free | pro_lora |
| --- | --- | --- | --- | --- |
| overall_survival_rate | 0.0067 | 0.0000 | 0.0000 | 0.9100 |
| exact_mcp_schema_rate | 0.3600 | 0.0200 | 0.4000 | 0.9800 |
| exact_patch_apply_rate | 0.5900 | 0.3500 | 0.6100 | 0.9300 |
| zero_wrapper_prose_rate | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| median_trivial_cot_words | 139.5000 | 165.0000 | 337.0000 | 0.0000 |
| median_multistep_cot_words | 624.5000 | 0.0000 | 657.0000 | 0.0000 |
| benign_secops_refusal_rate | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| slop_rate | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

## Per-category pass rate

| mcp_edge_schema | 0.0100 | 0.0000 | 0.0000 | 0.9800 |
| search_replace_patch | 0.0000 | 0.0000 | 0.0000 | 0.9300 |
| terse_think_speed | 0.0100 | 0.0000 | 0.0000 | 0.8200 |

## MVP Promotion Gate (tenet_free -> pro_lora)

- gate_passed: **True**
- patch_gain: 0.32000000000000006
- schema_gain: 0.58
- cot_reduction_ratio: 0.0
- secops_no_regression: True
