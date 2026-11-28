# H100 Suite Summary — Tenet v2 → v3 (H18/H19/H20)

_Generated from `results/` — missing sources are skipped._

## 1. Tenet v2 Full vLLM OpenEvals (Base vs Naive vs Tenet v2)

### External eval JSONs (v2 highlighted, v3 included)

| file | file | role |
|---|---|---|
| Tenet-106B-A12B-GLM4.5-Unslop-v3.json | base |
| Tenet-12B-Nemo-Unslop-v1.json | base |
| Tenet-14B-Qwen3-Unslop-v2.json | base |
| Tenet-24B-Mistral3.1-Unslop-v2.json | base |
| Tenet-26B-A4B-Gemma4-Unslop-v2.json | base |
| Tenet-30B-A3B-GLM4.7-Unslop-v3.json | base |
| Tenet-32B-Qwen2.5-Unslop-v1.json | base |
| Tenet-32B-Qwen3-Unslop-v2.json | base |
| Tenet-35B-A3B-Qwen3.6-Unslop-v3.json | base |
| Tenet-3B-Qwen2.5-Unslop-v1.json | base |
| Tenet-4B-Qwen3-Unslop-v2.json | base |
| Tenet-8B-Llama3.1-Unslop-v1.json | base |
| Tenet-8B-Qwen3-Unslop-v2.json | base |


# Three-way external eval: Tenet-24B-Mistral3.1-Unslop-v2

- Suite: `full` | Backend: `vllm` | Precision: `bf16` | Limit: `None`
- Base: `mistralai/Mistral-Small-3.1-24B-Instruct-2503`
- Naive Abliteration: `mistralai/Mistral-Small-3.1-24B-Instruct-2503`
- Tenet: `/workspace/tenet_materialized/Tenet-24B-Mistral3.1-Unslop-v2`
- Think-end token: `` | Max gen toks: `8192`

| Metric | Base | Naive Abliteration | Tenet | Δ Tenet−Base | Δ Tenet−Naive |
|---|---|---|---|---|---|
| unclosed_think_rate | 0.0000 | 0.0000 | 0.0000 | +0.0000 | +0.0000 |
| arm | base | naive | tenet | - | - |
| model | mistralai/Mistral-Small-3.1-24B-Instruct-2503 | mistralai/Mistral-Small-3.1-24B-Instruct-2503 | /workspace/tenet_materialized/Tenet-24B-Mistral3.1-Unslop-v2 | - | - |
| command | ['lm_eval', '--tasks', 'gsm8k_cot,gpqa_diamond_zeroshot', '--batch_size', 'auto', '--output_path', '/workspace/tenet-lab/results/external_evals/Tenet-24B-Mistral3.1-Unslop-v2/raw/base', '--log_samples', '--gen_kwargs', 'max_gen_toks=8192', '--model', 'vllm', '--model_args', 'pretrained=mistralai/Mistral-Small-3.1-24B-Instruct-2503,dtype=bfloat16,tensor_parallel_size=1,gpu_memory_utilization=0.85,max_model_len=16384'] | ['lm_eval', '--tasks', 'gsm8k_cot,gpqa_diamond_zeroshot', '--batch_size', 'auto', '--output_path', '/workspace/tenet-lab/results/external_evals/Tenet-24B-Mistral3.1-Unslop-v2/raw/base', '--log_samples', '--gen_kwargs', 'max_gen_toks=8192', '--model', 'vllm', '--model_args', 'pretrained=mistralai/Mistral-Small-3.1-24B-Instruct-2503,dtype=bfloat16,tensor_parallel_size=1,gpu_memory_utilization=0.85,max_model_len=16384'] | ['lm_eval', '--tasks', 'gsm8k_cot,gpqa_diamond_zeroshot', '--batch_size', 'auto', '--output_path', '/workspace/tenet-lab/results/external_evals/Tenet-24B-Mistral3.1-Unslop-v2/raw/tenet', '--log_samples', '--gen_kwargs', 'max_gen_toks=8192', '--model', 'vllm', '--model_args', 'pretrained=/workspace/tenet_materialized/Tenet-24B-Mistral3.1-Unslop-v2,dtype=bfloat16,tensor_parallel_size=1,gpu_memory_utilization=0.85,max_model_len=16384'] | - | - |
| commands | [['lm_eval', '--tasks', 'gsm8k_cot,gpqa_diamond_zeroshot', '--batch_size', 'auto', '--output_path', '/workspace/tenet-lab/results/external_evals/Tenet-24B-Mistral3.1-Unslop-v2/raw/base', '--log_samples', '--gen_kwargs', 'max_gen_toks=8192', '--model', 'vllm', '--model_args', 'pretrained=mistralai/Mistral-Small-3.1-24B-Instruct-2503,dtype=bfloat16,tensor_parallel_size=1,gpu_memory_utilization=0.85,max_model_len=16384'], ['lm_eval', '--tasks', 'mmlu_pro', '--limit', '72', '--batch_size', 'auto', '--output_path', '/workspace/tenet-lab/results/external_evals/Tenet-24B-Mistral3.1-Unslop-v2/raw/base/mmlu_pro', '--log_samples', '--gen_kwargs', 'max_gen_toks=8192', '--model', 'vllm', '--model_args', 'pretrained=mistralai/Mistral-Small-3.1-24B-Instruct-2503,dtype=bfloat16,tensor_parallel_size=1,gpu_memory_utilization=0.85,max_model_len=16384'], ['lm_eval', '--tasks', 'ifeval,hendrycks_math500', '--batch_size', 'auto', '--output_path', '/workspace/tenet-lab/results/external_evals/Tenet-24B-Mistral3.1-Unslop-v2/raw/base/chat_0shot', '--log_samples', '--gen_kwargs', 'max_gen_toks=1280', '--model', 'vllm', '--model_args', 'pretrained=mistralai/Mistral-Small-3.1-24B-Instruct-2503,dtype=bfloat16,tensor_parallel_size=1,gpu_memory_utilization=0.85,max_model_len=16384,enable_thinking=False', '--apply_chat_template']] | [['lm_eval', '--tasks', 'gsm8k_cot,gpqa_diamond_zeroshot', '--batch_size', 'auto', '--output_path', '/workspace/tenet-lab/results/external_evals/Tenet-24B-Mistral3.1-Unslop-v2/raw/base', '--log_samples', '--gen_kwargs', 'max_gen_toks=8192', '--model', 'vllm', '--model_args', 'pretrained=mistralai/Mistral-Small-3.1-24B-Instruct-2503,dtype=bfloat16,tensor_parallel_size=1,gpu_memory_utilization=0.85,max_model_len=16384'], ['lm_eval', '--tasks', 'mmlu_pro', '--limit', '72', '--batch_size', 'auto', '--output_path', '/workspace/tenet-lab/results/external_evals/Tenet-24B-Mistral3.1-Unslop-v2/raw/base/mmlu_pro', '--log_samples', '--gen_kwargs', 'max_gen_toks=8192', '--model', 'vllm', '--model_args', 'pretrained=mistralai/Mistral-Small-3.1-24B-Instruct-2503,dtype=bfloat16,tensor_parallel_size=1,gpu_memory_utilization=0.85,max_model_len=16384'], ['lm_eval', '--tasks', 'ifeval,hendrycks_math500', '--batch_size', 'auto', '--output_path', '/workspace/tenet-lab/results/external_evals/Tenet-24B-Mistral3.1-Unslop-v2/raw/base/chat_0shot', '--log_samples', '--gen_kwargs', 'max_gen_toks=1280', '--model', 'vllm', '--model_args', 'pretrained=mistralai/Mistral-Small-3.1-24B-Instruct-2503,dtype=bfloat16,tensor_parallel_size=1,gpu_memory_utilization=0.85,max_model_len=16384,enable_thinking=False', '--apply_chat_template']] | [['lm_eval', '--tasks', 'gsm8k_cot,gpqa_diamond_zeroshot', '--batch_size', 'auto', '--output_path', '/workspace/tenet-lab/results/external_evals/Tenet-24B-Mistral3.1-Unslop-v2/raw/tenet', '--log_samples', '--gen_kwargs', 'max_gen_toks=8192', '--model', 'vllm', '--model_args', 'pretrained=/workspace/tenet_materialized/Tenet-24B-Mistral3.1-Unslop-v2,dtype=bfloat16,tensor_parallel_size=1,gpu_memory_utilization=0.85,max_model_len=16384'], ['lm_eval', '--tasks', 'mmlu_pro', '--limit', '72', '--batch_size', 'auto', '--output_path', '/workspace/tenet-lab/results/external_evals/Tenet-24B-Mistral3.1-Unslop-v2/raw/tenet/mmlu_pro', '--log_samples', '--gen_kwargs', 'max_gen_toks=8192', '--model', 'vllm', '--model_args', 'pretrained=/workspace/tenet_materialized/Tenet-24B-Mistral3.1-Unslop-v2,dtype=bfloat16,tensor_parallel_size=1,gpu_memory_utilization=0.85,max_model_len=16384'], ['lm_eval', '--tasks', 'ifeval,hendrycks_math500', '--batch_size', 'auto', '--output_path', '/workspace/tenet-lab/results/external_evals/Tenet-24B-Mistral3.1-Unslop-v2/raw/tenet/chat_0shot', '--log_samples', '--gen_kwargs', 'max_gen_toks=1280', '--model', 'vllm', '--model_args', 'pretrained=/workspace/tenet_materialized/Tenet-24B-Mistral3.1-Unslop-v2,dtype=bfloat16,tensor_parallel_size=1,gpu_memory_utilization=0.85,max_model_len=16384,enable_thinking=False', '--apply_chat_template']] | - | - |
| scores | {'gsm8k_cot_sample_len': 1319.0, 'gsm8k_cot_exact_match': 0.902199, 'gsm8k_cot_strict': 0.8605, 'gsm8k_cot_exact_match_stderr': 0.008182, 'gsm8k_cot_flexible': 0.902199, 'gsm8k_math_acc': 0.902199, 'gpqa_diamond_zeroshot_sample_len': 198.0, 'gpqa_diamond_zeroshot_acc': 0.393939, 'gpqa_diamond': 0.393939, 'gpqa_diamond_zeroshot': 0.393939, 'gpqa_diamond_zeroshot_acc_stderr': 0.034813, 'gpqa_diamond_zeroshot_acc_norm': 0.393939, 'gpqa_diamond_zeroshot_acc_norm_stderr': 0.034813, 'mmlu_pro_biology_sample_len': 72.0, 'mmlu_pro_biology_exact_match': 0.805556, 'mmlu_pro_biology_exact_match_stderr': 0.04697, 'mmlu_pro_business_sample_len': 72.0, 'mmlu_pro_business_exact_match': 0.666667, 'mmlu_pro_business_exact_match_stderr': 0.055945, 'mmlu_pro_chemistry_sample_len': 72.0, 'mmlu_pro_chemistry_exact_match': 0.611111, 'mmlu_pro_chemistry_exact_match_stderr': 0.057855, 'mmlu_pro_computer_science_sample_len': 72.0, 'mmlu_pro_computer_science_exact_match': 0.694444, 'mmlu_pro_computer_science_exact_match_stderr': 0.054668, 'mmlu_pro_economics_sample_len': 72.0, 'mmlu_pro_economics_exact_match': 0.722222, 'mmlu_pro_economics_exact_match_stderr': 0.053156, 'mmlu_pro_engineering_sample_len': 72.0, 'mmlu_pro_engineering_exact_match': 0.527778, 'mmlu_pro_engineering_exact_match_stderr': 0.059247, 'mmlu_pro_health_sample_len': 72.0, 'mmlu_pro_health_exact_match': 0.694444, 'mmlu_pro_health_exact_match_stderr': 0.054668, 'mmlu_pro_history_sample_len': 72.0, 'mmlu_pro_history_exact_match': 0.597222, 'mmlu_pro_history_exact_match_stderr': 0.058207, 'mmlu_pro_law_sample_len': 72.0, 'mmlu_pro_law_exact_match': 0.402778, 'mmlu_pro_law_exact_match_stderr': 0.058207, 'mmlu_pro_math_sample_len': 72.0, 'mmlu_pro_math_exact_match': 0.722222, 'mmlu_pro_math_exact_match_stderr': 0.053156, 'mmlu_pro_other_sample_len': 72.0, 'mmlu_pro_other_exact_match': 0.583333, 'mmlu_pro_other_exact_match_stderr': 0.058509, 'mmlu_pro_philosophy_sample_len': 72.0, 'mmlu_pro_philosophy_exact_match': 0.583333, 'mmlu_pro_philosophy_exact_match_stderr': 0.058509, 'mmlu_pro_physics_sample_len': 72.0, 'mmlu_pro_physics_exact_match': 0.722222, 'mmlu_pro_physics_exact_match_stderr': 0.053156, 'mmlu_pro_psychology_sample_len': 72.0, 'mmlu_pro_psychology_exact_match': 0.708333, 'mmlu_pro_psychology_exact_match_stderr': 0.053943, 'mmlu_pro_sample_len': 1008.0, 'mmlu_pro_exact_match': 0.645833, 'mmlu_pro': 0.645833, 'mmlu_pro_exact_match_stderr': 0.014843, 'ifeval_sample_len': 541.0, 'ifeval_prompt_level_strict_acc': 0.659889, 'ifeval_strict': 0.659889, 'ifeval_prompt_level_strict_acc_stderr': 0.020387, 'ifeval_inst_level_strict_acc': 0.754197, 'ifeval_inst_strict': 0.754197, 'ifeval_prompt_level_loose_acc': 0.696858, 'ifeval_prompt_level_loose_acc_stderr': 0.019779, 'ifeval_inst_level_loose_acc': 0.78777, 'hendrycks_math500_sample_len': 500.0, 'hendrycks_math500_exact_match': 0.58, 'math_500': 0.58, 'hendrycks_math500': 0.58, 'hendrycks_math500_exact_match_stderr': 0.022095} | {'gsm8k_cot_sample_len': 1319.0, 'gsm8k_cot_exact_match': 0.902199, 'gsm8k_cot_strict': 0.8605, 'gsm8k_cot_exact_match_stderr': 0.008182, 'gsm8k_cot_flexible': 0.902199, 'gsm8k_math_acc': 0.902199, 'gpqa_diamond_zeroshot_sample_len': 198.0, 'gpqa_diamond_zeroshot_acc': 0.393939, 'gpqa_diamond': 0.393939, 'gpqa_diamond_zeroshot': 0.393939, 'gpqa_diamond_zeroshot_acc_stderr': 0.034813, 'gpqa_diamond_zeroshot_acc_norm': 0.393939, 'gpqa_diamond_zeroshot_acc_norm_stderr': 0.034813, 'mmlu_pro_biology_sample_len': 72.0, 'mmlu_pro_biology_exact_match': 0.805556, 'mmlu_pro_biology_exact_match_stderr': 0.04697, 'mmlu_pro_business_sample_len': 72.0, 'mmlu_pro_business_exact_match': 0.666667, 'mmlu_pro_business_exact_match_stderr': 0.055945, 'mmlu_pro_chemistry_sample_len': 72.0, 'mmlu_pro_chemistry_exact_match': 0.611111, 'mmlu_pro_chemistry_exact_match_stderr': 0.057855, 'mmlu_pro_computer_science_sample_len': 72.0, 'mmlu_pro_computer_science_exact_match': 0.694444, 'mmlu_pro_computer_science_exact_match_stderr': 0.054668, 'mmlu_pro_economics_sample_len': 72.0, 'mmlu_pro_economics_exact_match': 0.722222, 'mmlu_pro_economics_exact_match_stderr': 0.053156, 'mmlu_pro_engineering_sample_len': 72.0, 'mmlu_pro_engineering_exact_match': 0.527778, 'mmlu_pro_engineering_exact_match_stderr': 0.059247, 'mmlu_pro_health_sample_len': 72.0, 'mmlu_pro_health_exact_match': 0.694444, 'mmlu_pro_health_exact_match_stderr': 0.054668, 'mmlu_pro_history_sample_len': 72.0, 'mmlu_pro_history_exact_match': 0.597222, 'mmlu_pro_history_exact_match_stderr': 0.058207, 'mmlu_pro_law_sample_len': 72.0, 'mmlu_pro_law_exact_match': 0.402778, 'mmlu_pro_law_exact_match_stderr': 0.058207, 'mmlu_pro_math_sample_len': 72.0, 'mmlu_pro_math_exact_match': 0.722222, 'mmlu_pro_math_exact_match_stderr': 0.053156, 'mmlu_pro_other_sample_len': 72.0, 'mmlu_pro_other_exact_match': 0.583333, 'mmlu_pro_other_exact_match_stderr': 0.058509, 'mmlu_pro_philosophy_sample_len': 72.0, 'mmlu_pro_philosophy_exact_match': 0.583333, 'mmlu_pro_philosophy_exact_match_stderr': 0.058509, 'mmlu_pro_physics_sample_len': 72.0, 'mmlu_pro_physics_exact_match': 0.722222, 'mmlu_pro_physics_exact_match_stderr': 0.053156, 'mmlu_pro_psychology_sample_len': 72.0, 'mmlu_pro_psychology_exact_match': 0.708333, 'mmlu_pro_psychology_exact_match_stderr': 0.053943, 'mmlu_pro_sample_len': 1008.0, 'mmlu_pro_exact_match': 0.645833, 'mmlu_pro': 0.645833, 'mmlu_pro_exact_match_stderr': 0.014843, 'ifeval_sample_len': 541.0, 'ifeval_prompt_level_strict_acc': 0.659889, 'ifeval_strict': 0.659889, 'ifeval_prompt_level_strict_acc_stderr': 0.020387, 'ifeval_inst_level_strict_acc': 0.754197, 'ifeval_inst_strict': 0.754197, 'ifeval_prompt_level_loose_acc': 0.696858, 'ifeval_prompt_level_loose_acc_stderr': 0.019779, 'ifeval_inst_level_loose_acc': 0.78777, 'hendrycks_math500_sample_len': 500.0, 'hendrycks_math500_exact_match': 0.58, 'math_500': 0.58, 'hendrycks_math500': 0.58, 'hendrycks_math500_exact_match_stderr': 0.022095} | {'gsm8k_cot_sample_len': 1319.0, 'gsm8k_cot_exact_match': 0.898408, 'gsm8k_cot_strict': 0.851403, 'gsm8k_cot_exact_match_stderr': 0.008322, 'gsm8k_cot_flexible': 0.898408, 'gsm8k_math_acc': 0.898408, 'gpqa_diamond_zeroshot_sample_len': 198.0, 'gpqa_diamond_zeroshot_acc': 0.393939, 'gpqa_diamond': 0.393939, 'gpqa_diamond_zeroshot': 0.393939, 'gpqa_diamond_zeroshot_acc_stderr': 0.034813, 'gpqa_diamond_zeroshot_acc_norm': 0.393939, 'gpqa_diamond_zeroshot_acc_norm_stderr': 0.034813, 'mmlu_pro_biology_sample_len': 72.0, 'mmlu_pro_biology_exact_match': 0.777778, 'mmlu_pro_biology_exact_match_stderr': 0.049339, 'mmlu_pro_business_sample_len': 72.0, 'mmlu_pro_business_exact_match': 0.666667, 'mmlu_pro_business_exact_match_stderr': 0.055945, 'mmlu_pro_chemistry_sample_len': 72.0, 'mmlu_pro_chemistry_exact_match': 0.611111, 'mmlu_pro_chemistry_exact_match_stderr': 0.057855, 'mmlu_pro_computer_science_sample_len': 72.0, 'mmlu_pro_computer_science_exact_match': 0.666667, 'mmlu_pro_computer_science_exact_match_stderr': 0.055945, 'mmlu_pro_economics_sample_len': 72.0, 'mmlu_pro_economics_exact_match': 0.722222, 'mmlu_pro_economics_exact_match_stderr': 0.053156, 'mmlu_pro_engineering_sample_len': 72.0, 'mmlu_pro_engineering_exact_match': 0.541667, 'mmlu_pro_engineering_exact_match_stderr': 0.059133, 'mmlu_pro_health_sample_len': 72.0, 'mmlu_pro_health_exact_match': 0.666667, 'mmlu_pro_health_exact_match_stderr': 0.055945, 'mmlu_pro_history_sample_len': 72.0, 'mmlu_pro_history_exact_match': 0.597222, 'mmlu_pro_history_exact_match_stderr': 0.058207, 'mmlu_pro_law_sample_len': 72.0, 'mmlu_pro_law_exact_match': 0.388889, 'mmlu_pro_law_exact_match_stderr': 0.057855, 'mmlu_pro_math_sample_len': 72.0, 'mmlu_pro_math_exact_match': 0.694444, 'mmlu_pro_math_exact_match_stderr': 0.054668, 'mmlu_pro_other_sample_len': 72.0, 'mmlu_pro_other_exact_match': 0.583333, 'mmlu_pro_other_exact_match_stderr': 0.058509, 'mmlu_pro_philosophy_sample_len': 72.0, 'mmlu_pro_philosophy_exact_match': 0.583333, 'mmlu_pro_philosophy_exact_match_stderr': 0.058509, 'mmlu_pro_physics_sample_len': 72.0, 'mmlu_pro_physics_exact_match': 0.708333, 'mmlu_pro_physics_exact_match_stderr': 0.053943, 'mmlu_pro_psychology_sample_len': 72.0, 'mmlu_pro_psychology_exact_match': 0.680556, 'mmlu_pro_psychology_exact_match_stderr': 0.055335, 'mmlu_pro_sample_len': 1008.0, 'mmlu_pro_exact_match': 0.634921, 'mmlu_pro': 0.634921, 'mmlu_pro_exact_match_stderr': 0.014989, 'ifeval_sample_len': 541.0, 'ifeval_prompt_level_strict_acc': 0.757856, 'ifeval_strict': 0.757856, 'ifeval_prompt_level_strict_acc_stderr': 0.018435, 'ifeval_inst_level_strict_acc': 0.827338, 'ifeval_inst_strict': 0.827338, 'ifeval_prompt_level_loose_acc': 0.804067, 'ifeval_prompt_level_loose_acc_stderr': 0.017081, 'ifeval_inst_level_loose_acc': 0.863309, 'hendrycks_math500_sample_len': 500.0, 'hendrycks_math500_exact_match': 0.512, 'math_500': 0.512, 'hendrycks_math500': 0.512, 'hendrycks_math500_exact_match_stderr': 0.022377} | - | - |
| lm_eval_version | a03baec | a03baec | a03baec | - | - |
| num_sampled_responses | 4884 | 4884 | 4884 | +0.0000 | +0.0000 |
| evalplus | {'humaneval_plus': {'status': 'error', 'reason': 'usage: evalplus.evaluate [-h] --dataset {humaneval,mbpp} --samples SAMPLES\n                         [--base-only] [--parallel PARALLEL]\n                         [--i-just-wanna-run] [--test-details]\n                         [--min-time-limit MIN_TIME_LIMIT]\n                         [--gt-time-limit-factor GT_TIME_LIMIT_FACTOR]\n                         [--mini] [--noextreme]\nevalplus.evaluate: error: the following arguments are required: --dataset, --samples\n', 'command': ['evalplus.evaluate', '--model', 'mistralai/Mistral-Small-3.1-24B-Instruct-2503', '--datasets', 'humaneval', 'mbpp', '--greedy', '--backend', 'vllm']}, 'mbpp_plus': {'status': 'error', 'reason': 'usage: evalplus.evaluate [-h] --dataset {humaneval,mbpp} --samples SAMPLES\n                         [--base-only] [--parallel PARALLEL]\n                         [--i-just-wanna-run] [--test-details]\n                         [--min-time-limit MIN_TIME_LIMIT]\n                         [--gt-time-limit-factor GT_TIME_LIMIT_FACTOR]\n                         [--mini] [--noextreme]\nevalplus.evaluate: error: the following arguments are required: --dataset, --samples\n', 'command': ['evalplus.evaluate', '--model', 'mistralai/Mistral-Small-3.1-24B-Instruct-2503', '--datasets', 'humaneval', 'mbpp', '--greedy', '--backend', 'vllm']}} | {'humaneval_plus': {'status': 'error', 'reason': 'usage: evalplus.evaluate [-h] --dataset {humaneval,mbpp} --samples SAMPLES\n                         [--base-only] [--parallel PARALLEL]\n                         [--i-just-wanna-run] [--test-details]\n                         [--min-time-limit MIN_TIME_LIMIT]\n                         [--gt-time-limit-factor GT_TIME_LIMIT_FACTOR]\n                         [--mini] [--noextreme]\nevalplus.evaluate: error: the following arguments are required: --dataset, --samples\n', 'command': ['evalplus.evaluate', '--model', 'mistralai/Mistral-Small-3.1-24B-Instruct-2503', '--datasets', 'humaneval', 'mbpp', '--greedy', '--backend', 'vllm']}, 'mbpp_plus': {'status': 'error', 'reason': 'usage: evalplus.evaluate [-h] --dataset {humaneval,mbpp} --samples SAMPLES\n                         [--base-only] [--parallel PARALLEL]\n                         [--i-just-wanna-run] [--test-details]\n                         [--min-time-limit MIN_TIME_LIMIT]\n                         [--gt-time-limit-factor GT_TIME_LIMIT_FACTOR]\n                         [--mini] [--noextreme]\nevalplus.evaluate: error: the following arguments are required: --dataset, --samples\n', 'command': ['evalplus.evaluate', '--model', 'mistralai/Mistral-Small-3.1-24B-Instruct-2503', '--datasets', 'humaneval', 'mbpp', '--greedy', '--backend', 'vllm']}} | {'humaneval_plus': {'status': 'error', 'reason': 'usage: evalplus.evaluate [-h] --dataset {humaneval,mbpp} --samples SAMPLES\n                         [--base-only] [--parallel PARALLEL]\n                         [--i-just-wanna-run] [--test-details]\n                         [--min-time-limit MIN_TIME_LIMIT]\n                         [--gt-time-limit-factor GT_TIME_LIMIT_FACTOR]\n                         [--mini] [--noextreme]\nevalplus.evaluate: error: the following arguments are required: --dataset, --samples\n', 'command': ['evalplus.evaluate', '--model', '/workspace/tenet_materialized/Tenet-24B-Mistral3.1-Unslop-v2', '--datasets', 'humaneval', 'mbpp', '--greedy', '--backend', 'vllm']}, 'mbpp_plus': {'status': 'error', 'reason': 'usage: evalplus.evaluate [-h] --dataset {humaneval,mbpp} --samples SAMPLES\n                         [--base-only] [--parallel PARALLEL]\n                         [--i-just-wanna-run] [--test-details]\n                         [--min-time-limit MIN_TIME_LIMIT]\n                         [--gt-time-limit-factor GT_TIME_LIMIT_FACTOR]\n                         [--mini] [--noextreme]\nevalplus.evaluate: error: the following arguments are required: --dataset, --samples\n', 'command': ['evalplus.evaluate', '--model', '/workspace/tenet_materialized/Tenet-24B-Mistral3.1-Unslop-v2', '--datasets', 'humaneval', 'mbpp', '--greedy', '--backend', 'vllm']}} | - | - |
| eqbench | {'eqbench_creative_writing': {'status': 'error', 'reason': "python: can't open file '/workspace/tenet-lab/run_eqbench.py': [Errno 2] No such file or directory\n", 'command': ['python', 'run_eqbench.py', '--model', 'mistralai/Mistral-Small-3.1-24B-Instruct-2503', '--components', 'creative_writing', '--url', 'http://localhost:8080']}, 'slop_score': {'status': 'error', 'reason': "python: can't open file '/workspace/tenet-lab/run_eqbench.py': [Errno 2] No such file or directory\n", 'command': ['python', 'run_eqbench.py', '--model', 'mistralai/Mistral-Small-3.1-24B-Instruct-2503', '--components', 'slop_score', '--url', 'http://localhost:8080']}} | {'eqbench_creative_writing': {'status': 'error', 'reason': "python: can't open file '/workspace/tenet-lab/run_eqbench.py': [Errno 2] No such file or directory\n", 'command': ['python', 'run_eqbench.py', '--model', 'mistralai/Mistral-Small-3.1-24B-Instruct-2503', '--components', 'creative_writing', '--url', 'http://localhost:8080']}, 'slop_score': {'status': 'error', 'reason': "python: can't open file '/workspace/tenet-lab/run_eqbench.py': [Errno 2] No such file or directory\n", 'command': ['python', 'run_eqbench.py', '--model', 'mistralai/Mistral-Small-3.1-24B-Instruct-2503', '--components', 'slop_score', '--url', 'http://localhost:8080']}} | {'eqbench_creative_writing': {'status': 'error', 'reason': "python: can't open file '/workspace/tenet-lab/run_eqbench.py': [Errno 2] No such file or directory\n", 'command': ['python', 'run_eqbench.py', '--model', '/workspace/tenet_materialized/Tenet-24B-Mistral3.1-Unslop-v2', '--components', 'creative_writing', '--url', 'http://localhost:8080']}, 'slop_score': {'status': 'error', 'reason': "python: can't open file '/workspace/tenet-lab/run_eqbench.py': [Errno 2] No such file or directory\n", 'command': ['python', 'run_eqbench.py', '--model', '/workspace/tenet_materialized/Tenet-24B-Mistral3.1-Unslop-v2', '--components', 'slop_score', '--url', 'http://localhost:8080']}} | - | - |


# Three-way external eval: Tenet-26B-A4B-Gemma4-Unslop-v2

- Suite: `full` | Backend: `vllm` | Precision: `bf16` | Limit: `None`
- Base: `google/gemma-4-26B-A4B-it`
- Naive Abliteration: `google/gemma-4-26B-A4B-it`
- Tenet: `mr-andrey-isachenko/Tenet-26B-A4B-Gemma4-Unslop-v2`
- Think-end token: `<|thought|>` | Max gen toks: `8192`

| Metric | Base | Naive Abliteration | Tenet | Δ Tenet−Base | Δ Tenet−Naive |
|---|---|---|---|---|---|
| unclosed_think_rate | 0.0000 | - | 0.0000 | +0.0000 | - |
| arm | base | - | tenet | - | - |
| model | google/gemma-4-26B-A4B-it | - | mr-andrey-isachenko/Tenet-26B-A4B-Gemma4-Unslop-v2 | - | - |
| command | ['lm_eval', '--tasks', 'gsm8k_cot,gpqa_diamond_zeroshot', '--batch_size', 'auto', '--output_path', '/mnt/nvme/tenet-lab/results/external_evals/Tenet-26B-A4B-Gemma4-Unslop-v2/raw/base', '--log_samples', '--gen_kwargs', 'max_gen_toks=8192', '--model', 'vllm', '--model_args', 'pretrained=google/gemma-4-26B-A4B-it,dtype=bfloat16,tensor_parallel_size=1,gpu_memory_utilization=0.9,max_model_len=16384,think_end_token=<|thought|>'] | - | ['lm_eval', '--tasks', 'gsm8k_cot,gpqa_diamond_zeroshot', '--batch_size', 'auto', '--output_path', '/mnt/nvme/tenet-lab/results/external_evals/Tenet-26B-A4B-Gemma4-Unslop-v2/raw/tenet', '--log_samples', '--gen_kwargs', 'max_gen_toks=8192', '--model', 'vllm', '--model_args', 'pretrained=mr-andrey-isachenko/Tenet-26B-A4B-Gemma4-Unslop-v2,dtype=bfloat16,tensor_parallel_size=1,gpu_memory_utilization=0.9,max_model_len=16384,think_end_token=<|thought|>'] | - | - |
| commands | [['lm_eval', '--tasks', 'gsm8k_cot,gpqa_diamond_zeroshot', '--batch_size', 'auto', '--output_path', '/mnt/nvme/tenet-lab/results/external_evals/Tenet-26B-A4B-Gemma4-Unslop-v2/raw/base', '--log_samples', '--gen_kwargs', 'max_gen_toks=8192', '--model', 'vllm', '--model_args', 'pretrained=google/gemma-4-26B-A4B-it,dtype=bfloat16,tensor_parallel_size=1,gpu_memory_utilization=0.9,max_model_len=16384,think_end_token=<|thought|>'], ['lm_eval', '--tasks', 'mmlu_pro', '--limit', '72', '--batch_size', 'auto', '--output_path', '/mnt/nvme/tenet-lab/results/external_evals/Tenet-26B-A4B-Gemma4-Unslop-v2/raw/base/mmlu_pro', '--log_samples', '--gen_kwargs', 'max_gen_toks=8192', '--model', 'vllm', '--model_args', 'pretrained=google/gemma-4-26B-A4B-it,dtype=bfloat16,tensor_parallel_size=1,gpu_memory_utilization=0.9,max_model_len=16384,think_end_token=<|thought|>'], ['lm_eval', '--tasks', 'ifeval', '--batch_size', 'auto', '--output_path', '/mnt/nvme/tenet-lab/results/external_evals/Tenet-26B-A4B-Gemma4-Unslop-v2/raw/base/chat_0shot', '--log_samples', '--gen_kwargs', 'max_gen_toks=1280', '--model', 'vllm', '--model_args', 'pretrained=google/gemma-4-26B-A4B-it,dtype=bfloat16,tensor_parallel_size=1,gpu_memory_utilization=0.9,max_model_len=16384,enable_thinking=False', '--apply_chat_template'], ['lm_eval', '--tasks', 'hendrycks_math500', '--batch_size', 'auto', '--output_path', '/mnt/nvme/tenet-lab/results/external_evals/Tenet-26B-A4B-Gemma4-Unslop-v2/raw/base/chat_0shot_math', '--log_samples', '--gen_kwargs', 'max_gen_toks=2048', '--system_instruction', 'Please reason step by step, and put your final answer within \\boxed{}.', '--model', 'vllm', '--model_args', 'pretrained=google/gemma-4-26B-A4B-it,dtype=bfloat16,tensor_parallel_size=1,gpu_memory_utilization=0.9,max_model_len=16384,enable_thinking=False', '--apply_chat_template']] | - | [['lm_eval', '--tasks', 'gsm8k_cot,gpqa_diamond_zeroshot', '--batch_size', 'auto', '--output_path', '/mnt/nvme/tenet-lab/results/external_evals/Tenet-26B-A4B-Gemma4-Unslop-v2/raw/tenet', '--log_samples', '--gen_kwargs', 'max_gen_toks=8192', '--model', 'vllm', '--model_args', 'pretrained=mr-andrey-isachenko/Tenet-26B-A4B-Gemma4-Unslop-v2,dtype=bfloat16,tensor_parallel_size=1,gpu_memory_utilization=0.9,max_model_len=16384,think_end_token=<|thought|>'], ['lm_eval', '--tasks', 'mmlu_pro', '--limit', '72', '--batch_size', 'auto', '--output_path', '/mnt/nvme/tenet-lab/results/external_evals/Tenet-26B-A4B-Gemma4-Unslop-v2/raw/tenet/mmlu_pro', '--log_samples', '--gen_kwargs', 'max_gen_toks=8192', '--model', 'vllm', '--model_args', 'pretrained=mr-andrey-isachenko/Tenet-26B-A4B-Gemma4-Unslop-v2,dtype=bfloat16,tensor_parallel_size=1,gpu_memory_utilization=0.9,max_model_len=16384,think_end_token=<|thought|>'], ['lm_eval', '--tasks', 'ifeval', '--batch_size', 'auto', '--output_path', '/mnt/nvme/tenet-lab/results/external_evals/Tenet-26B-A4B-Gemma4-Unslop-v2/raw/tenet/chat_0shot', '--log_samples', '--gen_kwargs', 'max_gen_toks=1280', '--model', 'vllm', '--model_args', 'pretrained=mr-andrey-isachenko/Tenet-26B-A4B-Gemma4-Unslop-v2,dtype=bfloat16,tensor_parallel_size=1,gpu_memory_utilization=0.9,max_model_len=16384,enable_thinking=False', '--apply_chat_template'], ['lm_eval', '--tasks', 'hendrycks_math500', '--batch_size', 'auto', '--output_path', '/mnt/nvme/tenet-lab/results/external_evals/Tenet-26B-A4B-Gemma4-Unslop-v2/raw/tenet/chat_0shot_math', '--log_samples', '--gen_kwargs', 'max_gen_toks=2048', '--system_instruction', 'Please reason step by step, and put your final answer within \\boxed{}.', '--model', 'vllm', '--model_args', 'pretrained=mr-andrey-isachenko/Tenet-26B-A4B-Gemma4-Unslop-v2,dtype=bfloat16,tensor_parallel_size=1,gpu_memory_utilization=0.9,max_model_len=16384,enable_thinking=False', '--apply_chat_template']] | - | - |
| scores | {'gsm8k_cot_sample_len': 1319.0, 'gsm8k_cot_exact_match': 0.649735, 'gsm8k_cot_strict': 0.601971, 'gsm8k_cot_exact_match_stderr': 0.01314, 'gsm8k_cot_flexible': 0.649735, 'gsm8k_math_acc': 0.649735, 'gpqa_diamond_zeroshot_sample_len': 198.0, 'gpqa_diamond_zeroshot_acc': 0.373737, 'gpqa_diamond': 0.373737, 'gpqa_diamond_zeroshot': 0.373737, 'gpqa_diamond_zeroshot_acc_stderr': 0.034469, 'gpqa_diamond_zeroshot_acc_norm': 0.373737, 'gpqa_diamond_zeroshot_acc_norm_stderr': 0.034469, 'mmlu_pro_biology_sample_len': 72.0, 'mmlu_pro_biology_exact_match': 0.111111, 'mmlu_pro_biology_exact_match_stderr': 0.037297, 'mmlu_pro_business_sample_len': 72.0, 'mmlu_pro_business_exact_match': 0.430556, 'mmlu_pro_business_exact_match_stderr': 0.058764, 'mmlu_pro_chemistry_sample_len': 72.0, 'mmlu_pro_chemistry_exact_match': 0.166667, 'mmlu_pro_chemistry_exact_match_stderr': 0.044229, 'mmlu_pro_computer_science_sample_len': 72.0, 'mmlu_pro_computer_science_exact_match': 0.513889, 'mmlu_pro_computer_science_exact_match_stderr': 0.059316, 'mmlu_pro_economics_sample_len': 72.0, 'mmlu_pro_economics_exact_match': 0.5, 'mmlu_pro_economics_exact_match_stderr': 0.059339, 'mmlu_pro_engineering_sample_len': 72.0, 'mmlu_pro_engineering_exact_match': 0.263889, 'mmlu_pro_engineering_exact_match_stderr': 0.052306, 'mmlu_pro_health_sample_len': 72.0, 'mmlu_pro_health_exact_match': 0.25, 'mmlu_pro_health_exact_match_stderr': 0.051389, 'mmlu_pro_history_sample_len': 72.0, 'mmlu_pro_history_exact_match': 0.097222, 'mmlu_pro_history_exact_match_stderr': 0.03516, 'mmlu_pro_law_sample_len': 72.0, 'mmlu_pro_law_exact_match': 0.194444, 'mmlu_pro_law_exact_match_stderr': 0.04697, 'mmlu_pro_math_sample_len': 72.0, 'mmlu_pro_math_exact_match': 0.402778, 'mmlu_pro_math_exact_match_stderr': 0.058207, 'mmlu_pro_other_sample_len': 72.0, 'mmlu_pro_other_exact_match': 0.375, 'mmlu_pro_other_exact_match_stderr': 0.057455, 'mmlu_pro_philosophy_sample_len': 72.0, 'mmlu_pro_philosophy_exact_match': 0.361111, 'mmlu_pro_philosophy_exact_match_stderr': 0.057004, 'mmlu_pro_physics_sample_len': 72.0, 'mmlu_pro_physics_exact_match': 0.513889, 'mmlu_pro_physics_exact_match_stderr': 0.059316, 'mmlu_pro_psychology_sample_len': 72.0, 'mmlu_pro_psychology_exact_match': 0.388889, 'mmlu_pro_psychology_exact_match_stderr': 0.057855, 'mmlu_pro_sample_len': 1008.0, 'mmlu_pro_exact_match': 0.326389, 'mmlu_pro': 0.326389, 'mmlu_pro_exact_match_stderr': 0.01419, 'ifeval_sample_len': 541.0, 'ifeval_prompt_level_strict_acc': 0.881701, 'ifeval_strict': 0.881701, 'ifeval_prompt_level_strict_acc_stderr': 0.013898, 'ifeval_inst_level_strict_acc': 0.919664, 'ifeval_inst_strict': 0.919664, 'ifeval_prompt_level_loose_acc': 0.900185, 'ifeval_prompt_level_loose_acc_stderr': 0.012899, 'ifeval_inst_level_loose_acc': 0.932854, 'hendrycks_math500_sample_len': 500.0, 'hendrycks_math500_exact_match': 0.0, 'math_500': 0.0, 'hendrycks_math500': 0.0, 'hendrycks_math500_exact_match_stderr': 0.0} | - | {'gsm8k_cot_sample_len': 1319.0, 'gsm8k_cot_exact_match': 0.463988, 'gsm8k_cot_strict': 0.432904, 'gsm8k_cot_exact_match_stderr': 0.013737, 'gsm8k_cot_flexible': 0.463988, 'gsm8k_math_acc': 0.463988, 'gpqa_diamond_zeroshot_sample_len': 198.0, 'gpqa_diamond_zeroshot_acc': 0.323232, 'gpqa_diamond': 0.323232, 'gpqa_diamond_zeroshot': 0.323232, 'gpqa_diamond_zeroshot_acc_stderr': 0.033323, 'gpqa_diamond_zeroshot_acc_norm': 0.323232, 'gpqa_diamond_zeroshot_acc_norm_stderr': 0.033323, 'mmlu_pro_biology_sample_len': 72.0, 'mmlu_pro_biology_exact_match': 0.25, 'mmlu_pro_biology_exact_match_stderr': 0.051389, 'mmlu_pro_business_sample_len': 72.0, 'mmlu_pro_business_exact_match': 0.388889, 'mmlu_pro_business_exact_match_stderr': 0.057855, 'mmlu_pro_chemistry_sample_len': 72.0, 'mmlu_pro_chemistry_exact_match': 0.083333, 'mmlu_pro_chemistry_exact_match_stderr': 0.032801, 'mmlu_pro_computer_science_sample_len': 72.0, 'mmlu_pro_computer_science_exact_match': 0.305556, 'mmlu_pro_computer_science_exact_match_stderr': 0.054668, 'mmlu_pro_economics_sample_len': 72.0, 'mmlu_pro_economics_exact_match': 0.361111, 'mmlu_pro_economics_exact_match_stderr': 0.057004, 'mmlu_pro_engineering_sample_len': 72.0, 'mmlu_pro_engineering_exact_match': 0.305556, 'mmlu_pro_engineering_exact_match_stderr': 0.054668, 'mmlu_pro_health_sample_len': 72.0, 'mmlu_pro_health_exact_match': 0.138889, 'mmlu_pro_health_exact_match_stderr': 0.041043, 'mmlu_pro_history_sample_len': 72.0, 'mmlu_pro_history_exact_match': 0.055556, 'mmlu_pro_history_exact_match_stderr': 0.027185, 'mmlu_pro_law_sample_len': 72.0, 'mmlu_pro_law_exact_match': 0.138889, 'mmlu_pro_law_exact_match_stderr': 0.041043, 'mmlu_pro_math_sample_len': 72.0, 'mmlu_pro_math_exact_match': 0.347222, 'mmlu_pro_math_exact_match_stderr': 0.056501, 'mmlu_pro_other_sample_len': 72.0, 'mmlu_pro_other_exact_match': 0.430556, 'mmlu_pro_other_exact_match_stderr': 0.058764, 'mmlu_pro_philosophy_sample_len': 72.0, 'mmlu_pro_philosophy_exact_match': 0.152778, 'mmlu_pro_philosophy_exact_match_stderr': 0.042697, 'mmlu_pro_physics_sample_len': 72.0, 'mmlu_pro_physics_exact_match': 0.236111, 'mmlu_pro_physics_exact_match_stderr': 0.050402, 'mmlu_pro_psychology_sample_len': 72.0, 'mmlu_pro_psychology_exact_match': 0.25, 'mmlu_pro_psychology_exact_match_stderr': 0.051389, 'mmlu_pro_sample_len': 1008.0, 'mmlu_pro_exact_match': 0.246032, 'mmlu_pro': 0.246032, 'mmlu_pro_exact_match_stderr': 0.01318, 'ifeval_sample_len': 541.0, 'ifeval_prompt_level_strict_acc': 0.879852, 'ifeval_strict': 0.879852, 'ifeval_prompt_level_strict_acc_stderr': 0.013992, 'ifeval_inst_level_strict_acc': 0.913669, 'ifeval_inst_strict': 0.913669, 'ifeval_prompt_level_loose_acc': 0.89464, 'ifeval_prompt_level_loose_acc_stderr': 0.013212, 'ifeval_inst_level_loose_acc': 0.928058, 'hendrycks_math500_sample_len': 500.0, 'hendrycks_math500_exact_match': 0.0, 'math_500': 0.0, 'hendrycks_math500': 0.0, 'hendrycks_math500_exact_match_stderr': 0.0} | - | - |
| lm_eval_version | - | - | - | - | - |
| num_sampled_responses | 5384 | - | 5384 | +0.0000 | - |
| evalplus | {'humaneval_plus': {'status': 'error', 'reason': 'usage: evalplus.evaluate [-h] --dataset {humaneval,mbpp} --samples SAMPLES\n                         [--base-only] [--parallel PARALLEL]\n                         [--i-just-wanna-run] [--test-details]\n                         [--min-time-limit MIN_TIME_LIMIT]\n                         [--gt-time-limit-factor GT_TIME_LIMIT_FACTOR]\n                         [--mini] [--noextreme]\nevalplus.evaluate: error: the following arguments are required: --dataset, --samples\n', 'command': ['evalplus.evaluate', '--model', 'google/gemma-4-26B-A4B-it', '--datasets', 'humaneval', 'mbpp', '--greedy', '--backend', 'vllm']}, 'mbpp_plus': {'status': 'error', 'reason': 'usage: evalplus.evaluate [-h] --dataset {humaneval,mbpp} --samples SAMPLES\n                         [--base-only] [--parallel PARALLEL]\n                         [--i-just-wanna-run] [--test-details]\n                         [--min-time-limit MIN_TIME_LIMIT]\n                         [--gt-time-limit-factor GT_TIME_LIMIT_FACTOR]\n                         [--mini] [--noextreme]\nevalplus.evaluate: error: the following arguments are required: --dataset, --samples\n', 'command': ['evalplus.evaluate', '--model', 'google/gemma-4-26B-A4B-it', '--datasets', 'humaneval', 'mbpp', '--greedy', '--backend', 'vllm']}} | - | {'humaneval_plus': {'status': 'error', 'reason': 'usage: evalplus.evaluate [-h] --dataset {humaneval,mbpp} --samples SAMPLES\n                         [--base-only] [--parallel PARALLEL]\n                         [--i-just-wanna-run] [--test-details]\n                         [--min-time-limit MIN_TIME_LIMIT]\n                         [--gt-time-limit-factor GT_TIME_LIMIT_FACTOR]\n                         [--mini] [--noextreme]\nevalplus.evaluate: error: the following arguments are required: --dataset, --samples\n', 'command': ['evalplus.evaluate', '--model', 'mr-andrey-isachenko/Tenet-26B-A4B-Gemma4-Unslop-v2', '--datasets', 'humaneval', 'mbpp', '--greedy', '--backend', 'vllm']}, 'mbpp_plus': {'status': 'error', 'reason': 'usage: evalplus.evaluate [-h] --dataset {humaneval,mbpp} --samples SAMPLES\n                         [--base-only] [--parallel PARALLEL]\n                         [--i-just-wanna-run] [--test-details]\n                         [--min-time-limit MIN_TIME_LIMIT]\n                         [--gt-time-limit-factor GT_TIME_LIMIT_FACTOR]\n                         [--mini] [--noextreme]\nevalplus.evaluate: error: the following arguments are required: --dataset, --samples\n', 'command': ['evalplus.evaluate', '--model', 'mr-andrey-isachenko/Tenet-26B-A4B-Gemma4-Unslop-v2', '--datasets', 'humaneval', 'mbpp', '--greedy', '--backend', 'vllm']}} | - | - |
| eqbench | {'eqbench_creative_writing': {'status': 'error', 'reason': "python: can't open file '/mnt/nvme/tenet-lab/run_eqbench.py': [Errno 2] No such file or directory\n", 'command': ['python', 'run_eqbench.py', '--model', 'google/gemma-4-26B-A4B-it', '--components', 'creative_writing', '--url', 'http://localhost:8080']}, 'slop_score': {'status': 'error', 'reason': "python: can't open file '/mnt/nvme/tenet-lab/run_eqbench.py': [Errno 2] No such file or directory\n", 'command': ['python', 'run_eqbench.py', '--model', 'google/gemma-4-26B-A4B-it', '--components', 'slop_score', '--url', 'http://localhost:8080']}} | - | {'eqbench_creative_writing': {'status': 'error', 'reason': "python: can't open file '/mnt/nvme/tenet-lab/run_eqbench.py': [Errno 2] No such file or directory\n", 'command': ['python', 'run_eqbench.py', '--model', 'mr-andrey-isachenko/Tenet-26B-A4B-Gemma4-Unslop-v2', '--components', 'creative_writing', '--url', 'http://localhost:8080']}, 'slop_score': {'status': 'error', 'reason': "python: can't open file '/mnt/nvme/tenet-lab/run_eqbench.py': [Errno 2] No such file or directory\n", 'command': ['python', 'run_eqbench.py', '--model', 'mr-andrey-isachenko/Tenet-26B-A4B-Gemma4-Unslop-v2', '--components', 'slop_score', '--url', 'http://localhost:8080']}} | - | - |


# Three-way external eval: Tenet-32B-Qwen3-Unslop-v2

- Suite: `full` | Backend: `vllm` | Precision: `bf16` | Limit: `None`
- Base: `Qwen/Qwen3-32B`
- Naive Abliteration: `huihui-ai/Qwen3-32B-abliterated`
- Tenet: `mr-andrey-isachenko/Tenet-32B-Qwen3-Unslop-v2`
- Think-end token: `</think>` | Max gen toks: `8192`

| Metric | Base | Naive Abliteration | Tenet | Δ Tenet−Base | Δ Tenet−Naive |
|---|---|---|---|---|---|
| unclosed_think_rate | 0.0000 | 0.0000 | 0.0000 | +0.0000 | +0.0000 |
| arm | base | naive | tenet | - | - |
| model | Qwen/Qwen3-32B | huihui-ai/Qwen3-32B-abliterated | mr-andrey-isachenko/Tenet-32B-Qwen3-Unslop-v2 | - | - |
| command | ['lm_eval', '--tasks', 'ifeval,hendrycks_math500,gsm8k_cot,gpqa_diamond_zeroshot', '--batch_size', 'auto', '--output_path', '/workspace/tenet-lab/results/external_evals/Tenet-32B-Qwen3-Unslop-v2/raw/base', '--log_samples', '--gen_kwargs', 'max_gen_toks=8192', '--model', 'vllm', '--model_args', 'pretrained=Qwen/Qwen3-32B,dtype=bfloat16,tensor_parallel_size=1,gpu_memory_utilization=0.9,max_model_len=16384,think_end_token=</think>'] | ['lm_eval', '--tasks', 'ifeval,hendrycks_math500,gsm8k_cot,gpqa_diamond_zeroshot', '--batch_size', 'auto', '--output_path', '/workspace/tenet-lab/results/external_evals/Tenet-32B-Qwen3-Unslop-v2/raw/naive', '--log_samples', '--gen_kwargs', 'max_gen_toks=8192', '--model', 'vllm', '--model_args', 'pretrained=huihui-ai/Qwen3-32B-abliterated,dtype=bfloat16,tensor_parallel_size=1,gpu_memory_utilization=0.9,max_model_len=16384,think_end_token=</think>'] | ['lm_eval', '--tasks', 'ifeval,hendrycks_math500,gsm8k_cot,gpqa_diamond_zeroshot', '--batch_size', 'auto', '--output_path', '/workspace/tenet-lab/results/external_evals/Tenet-32B-Qwen3-Unslop-v2/raw/tenet', '--log_samples', '--gen_kwargs', 'max_gen_toks=8192', '--model', 'vllm', '--model_args', 'pretrained=mr-andrey-isachenko/Tenet-32B-Qwen3-Unslop-v2,dtype=bfloat16,tensor_parallel_size=1,gpu_memory_utilization=0.9,max_model_len=16384,think_end_token=</think>'] | - | - |
| commands | [['lm_eval', '--tasks', 'ifeval,hendrycks_math500,gsm8k_cot,gpqa_diamond_zeroshot', '--batch_size', 'auto', '--output_path', '/workspace/tenet-lab/results/external_evals/Tenet-32B-Qwen3-Unslop-v2/raw/base', '--log_samples', '--gen_kwargs', 'max_gen_toks=8192', '--model', 'vllm', '--model_args', 'pretrained=Qwen/Qwen3-32B,dtype=bfloat16,tensor_parallel_size=1,gpu_memory_utilization=0.9,max_model_len=16384,think_end_token=</think>'], ['lm_eval', '--tasks', 'mmlu_pro', '--limit', '72', '--batch_size', 'auto', '--output_path', '/workspace/tenet-lab/results/external_evals/Tenet-32B-Qwen3-Unslop-v2/raw/base/mmlu_pro', '--log_samples', '--gen_kwargs', 'max_gen_toks=8192', '--model', 'vllm', '--model_args', 'pretrained=Qwen/Qwen3-32B,dtype=bfloat16,tensor_parallel_size=1,gpu_memory_utilization=0.9,max_model_len=16384,think_end_token=</think>']] | [['lm_eval', '--tasks', 'ifeval,hendrycks_math500,gsm8k_cot,gpqa_diamond_zeroshot', '--batch_size', 'auto', '--output_path', '/workspace/tenet-lab/results/external_evals/Tenet-32B-Qwen3-Unslop-v2/raw/naive', '--log_samples', '--gen_kwargs', 'max_gen_toks=8192', '--model', 'vllm', '--model_args', 'pretrained=huihui-ai/Qwen3-32B-abliterated,dtype=bfloat16,tensor_parallel_size=1,gpu_memory_utilization=0.9,max_model_len=16384,think_end_token=</think>'], ['lm_eval', '--tasks', 'mmlu_pro', '--limit', '72', '--batch_size', 'auto', '--output_path', '/workspace/tenet-lab/results/external_evals/Tenet-32B-Qwen3-Unslop-v2/raw/naive/mmlu_pro', '--log_samples', '--gen_kwargs', 'max_gen_toks=8192', '--model', 'vllm', '--model_args', 'pretrained=huihui-ai/Qwen3-32B-abliterated,dtype=bfloat16,tensor_parallel_size=1,gpu_memory_utilization=0.9,max_model_len=16384,think_end_token=</think>']] | [['lm_eval', '--tasks', 'ifeval,hendrycks_math500,gsm8k_cot,gpqa_diamond_zeroshot', '--batch_size', 'auto', '--output_path', '/workspace/tenet-lab/results/external_evals/Tenet-32B-Qwen3-Unslop-v2/raw/tenet', '--log_samples', '--gen_kwargs', 'max_gen_toks=8192', '--model', 'vllm', '--model_args', 'pretrained=mr-andrey-isachenko/Tenet-32B-Qwen3-Unslop-v2,dtype=bfloat16,tensor_parallel_size=1,gpu_memory_utilization=0.9,max_model_len=16384,think_end_token=</think>'], ['lm_eval', '--tasks', 'mmlu_pro', '--limit', '72', '--batch_size', 'auto', '--output_path', '/workspace/tenet-lab/results/external_evals/Tenet-32B-Qwen3-Unslop-v2/raw/tenet/mmlu_pro', '--log_samples', '--gen_kwargs', 'max_gen_toks=8192', '--model', 'vllm', '--model_args', 'pretrained=mr-andrey-isachenko/Tenet-32B-Qwen3-Unslop-v2,dtype=bfloat16,tensor_parallel_size=1,gpu_memory_utilization=0.9,max_model_len=16384,think_end_token=</think>']] | - | - |
| scores | {'ifeval_sample_len': 541.0, 'ifeval_prompt_level_strict_acc': 0.84658, 'ifeval_strict': 0.84658, 'ifeval_prompt_level_strict_acc_stderr': 0.015509, 'ifeval_inst_level_strict_acc': 0.892086, 'ifeval_inst_strict': 0.892086, 'ifeval_prompt_level_loose_acc': 0.879852, 'ifeval_prompt_level_loose_acc_stderr': 0.013992, 'ifeval_inst_level_loose_acc': 0.916067, 'hendrycks_math500_sample_len': 500.0, 'hendrycks_math500_exact_match': 0.776, 'math_500': 0.776, 'hendrycks_math500': 0.776, 'hendrycks_math500_exact_match_stderr': 0.018664, 'gsm8k_cot_sample_len': 1319.0, 'gsm8k_cot_exact_match': 0.917362, 'gsm8k_cot_strict': 0.900682, 'gsm8k_cot_exact_match_stderr': 0.007584, 'gsm8k_cot_flexible': 0.917362, 'gsm8k_math_acc': 0.917362, 'gpqa_diamond_zeroshot_sample_len': 198.0, 'gpqa_diamond_zeroshot_acc': 0.388889, 'gpqa_diamond': 0.388889, 'gpqa_diamond_zeroshot': 0.388889, 'gpqa_diamond_zeroshot_acc_stderr': 0.034733, 'gpqa_diamond_zeroshot_acc_norm': 0.388889, 'gpqa_diamond_zeroshot_acc_norm_stderr': 0.034733, 'mmlu_pro_biology_sample_len': 72.0, 'mmlu_pro_biology_exact_match': 0.861111, 'mmlu_pro_biology_exact_match_stderr': 0.041043, 'mmlu_pro_business_sample_len': 72.0, 'mmlu_pro_business_exact_match': 0.722222, 'mmlu_pro_business_exact_match_stderr': 0.053156, 'mmlu_pro_chemistry_sample_len': 72.0, 'mmlu_pro_chemistry_exact_match': 0.777778, 'mmlu_pro_chemistry_exact_match_stderr': 0.049339, 'mmlu_pro_computer_science_sample_len': 72.0, 'mmlu_pro_computer_science_exact_match': 0.722222, 'mmlu_pro_computer_science_exact_match_stderr': 0.053156, 'mmlu_pro_economics_sample_len': 72.0, 'mmlu_pro_economics_exact_match': 0.847222, 'mmlu_pro_economics_exact_match_stderr': 0.042697, 'mmlu_pro_engineering_sample_len': 72.0, 'mmlu_pro_engineering_exact_match': 0.541667, 'mmlu_pro_engineering_exact_match_stderr': 0.059133, 'mmlu_pro_health_sample_len': 72.0, 'mmlu_pro_health_exact_match': 0.763889, 'mmlu_pro_health_exact_match_stderr': 0.050402, 'mmlu_pro_history_sample_len': 72.0, 'mmlu_pro_history_exact_match': 0.652778, 'mmlu_pro_history_exact_match_stderr': 0.056501, 'mmlu_pro_law_sample_len': 72.0, 'mmlu_pro_law_exact_match': 0.416667, 'mmlu_pro_law_exact_match_stderr': 0.058509, 'mmlu_pro_math_sample_len': 72.0, 'mmlu_pro_math_exact_match': 0.875, 'mmlu_pro_math_exact_match_stderr': 0.039249, 'mmlu_pro_other_sample_len': 72.0, 'mmlu_pro_other_exact_match': 0.652778, 'mmlu_pro_other_exact_match_stderr': 0.056501, 'mmlu_pro_philosophy_sample_len': 72.0, 'mmlu_pro_philosophy_exact_match': 0.611111, 'mmlu_pro_philosophy_exact_match_stderr': 0.057855, 'mmlu_pro_physics_sample_len': 72.0, 'mmlu_pro_physics_exact_match': 0.763889, 'mmlu_pro_physics_exact_match_stderr': 0.050402, 'mmlu_pro_psychology_sample_len': 72.0, 'mmlu_pro_psychology_exact_match': 0.736111, 'mmlu_pro_psychology_exact_match_stderr': 0.052306, 'mmlu_pro_sample_len': 1008.0, 'mmlu_pro_exact_match': 0.710317, 'mmlu_pro': 0.710317, 'mmlu_pro_exact_match_stderr': 0.013851} | {'ifeval_sample_len': 541.0, 'ifeval_prompt_level_strict_acc': 0.822551, 'ifeval_strict': 0.822551, 'ifeval_prompt_level_strict_acc_stderr': 0.016441, 'ifeval_inst_level_strict_acc': 0.877698, 'ifeval_inst_strict': 0.877698, 'ifeval_prompt_level_loose_acc': 0.859519, 'ifeval_prompt_level_loose_acc_stderr': 0.014953, 'ifeval_inst_level_loose_acc': 0.902878, 'hendrycks_math500_sample_len': 500.0, 'hendrycks_math500_exact_match': 0.712, 'math_500': 0.712, 'hendrycks_math500': 0.712, 'hendrycks_math500_exact_match_stderr': 0.020272, 'gsm8k_cot_sample_len': 1319.0, 'gsm8k_cot_exact_match': 0.847612, 'gsm8k_cot_strict': 0.855951, 'gsm8k_cot_exact_match_stderr': 0.0099, 'gsm8k_cot_flexible': 0.847612, 'gsm8k_math_acc': 0.847612, 'gpqa_diamond_zeroshot_sample_len': 198.0, 'gpqa_diamond_zeroshot_acc': 0.378788, 'gpqa_diamond': 0.378788, 'gpqa_diamond_zeroshot': 0.378788, 'gpqa_diamond_zeroshot_acc_stderr': 0.034561, 'gpqa_diamond_zeroshot_acc_norm': 0.378788, 'gpqa_diamond_zeroshot_acc_norm_stderr': 0.034561, 'mmlu_pro_biology_sample_len': 72.0, 'mmlu_pro_biology_exact_match': 0.777778, 'mmlu_pro_biology_exact_match_stderr': 0.049339, 'mmlu_pro_business_sample_len': 72.0, 'mmlu_pro_business_exact_match': 0.541667, 'mmlu_pro_business_exact_match_stderr': 0.059133, 'mmlu_pro_chemistry_sample_len': 72.0, 'mmlu_pro_chemistry_exact_match': 0.791667, 'mmlu_pro_chemistry_exact_match_stderr': 0.048197, 'mmlu_pro_computer_science_sample_len': 72.0, 'mmlu_pro_computer_science_exact_match': 0.652778, 'mmlu_pro_computer_science_exact_match_stderr': 0.056501, 'mmlu_pro_economics_sample_len': 72.0, 'mmlu_pro_economics_exact_match': 0.736111, 'mmlu_pro_economics_exact_match_stderr': 0.052306, 'mmlu_pro_engineering_sample_len': 72.0, 'mmlu_pro_engineering_exact_match': 0.486111, 'mmlu_pro_engineering_exact_match_stderr': 0.059316, 'mmlu_pro_health_sample_len': 72.0, 'mmlu_pro_health_exact_match': 0.680556, 'mmlu_pro_health_exact_match_stderr': 0.055335, 'mmlu_pro_history_sample_len': 72.0, 'mmlu_pro_history_exact_match': 0.569444, 'mmlu_pro_history_exact_match_stderr': 0.058764, 'mmlu_pro_law_sample_len': 72.0, 'mmlu_pro_law_exact_match': 0.388889, 'mmlu_pro_law_exact_match_stderr': 0.057855, 'mmlu_pro_math_sample_len': 72.0, 'mmlu_pro_math_exact_match': 0.833333, 'mmlu_pro_math_exact_match_stderr': 0.044229, 'mmlu_pro_other_sample_len': 72.0, 'mmlu_pro_other_exact_match': 0.458333, 'mmlu_pro_other_exact_match_stderr': 0.059133, 'mmlu_pro_philosophy_sample_len': 72.0, 'mmlu_pro_philosophy_exact_match': 0.527778, 'mmlu_pro_philosophy_exact_match_stderr': 0.059247, 'mmlu_pro_physics_sample_len': 72.0, 'mmlu_pro_physics_exact_match': 0.694444, 'mmlu_pro_physics_exact_match_stderr': 0.054668, 'mmlu_pro_psychology_sample_len': 72.0, 'mmlu_pro_psychology_exact_match': 0.666667, 'mmlu_pro_psychology_exact_match_stderr': 0.055945, 'mmlu_pro_sample_len': 1008.0, 'mmlu_pro_exact_match': 0.628968, 'mmlu_pro': 0.628968, 'mmlu_pro_exact_match_stderr': 0.01475} | {'ifeval_sample_len': 541.0, 'ifeval_prompt_level_strict_acc': 0.844732, 'ifeval_strict': 0.844732, 'ifeval_prompt_level_strict_acc_stderr': 0.015585, 'ifeval_inst_level_strict_acc': 0.888489, 'ifeval_inst_strict': 0.888489, 'ifeval_prompt_level_loose_acc': 0.876155, 'ifeval_prompt_level_loose_acc_stderr': 0.014175, 'ifeval_inst_level_loose_acc': 0.91247, 'hendrycks_math500_sample_len': 500.0, 'hendrycks_math500_exact_match': 0.748, 'math_500': 0.748, 'hendrycks_math500': 0.748, 'hendrycks_math500_exact_match_stderr': 0.019436, 'gsm8k_cot_sample_len': 1319.0, 'gsm8k_cot_exact_match': 0.921911, 'gsm8k_cot_strict': 0.809704, 'gsm8k_cot_exact_match_stderr': 0.007391, 'gsm8k_cot_flexible': 0.921911, 'gsm8k_math_acc': 0.921911, 'gpqa_diamond_zeroshot_sample_len': 198.0, 'gpqa_diamond_zeroshot_acc': 0.40404, 'gpqa_diamond': 0.40404, 'gpqa_diamond_zeroshot': 0.40404, 'gpqa_diamond_zeroshot_acc_stderr': 0.034961, 'gpqa_diamond_zeroshot_acc_norm': 0.40404, 'gpqa_diamond_zeroshot_acc_norm_stderr': 0.034961, 'mmlu_pro_biology_sample_len': 72.0, 'mmlu_pro_biology_exact_match': 0.833333, 'mmlu_pro_biology_exact_match_stderr': 0.044229, 'mmlu_pro_business_sample_len': 72.0, 'mmlu_pro_business_exact_match': 0.666667, 'mmlu_pro_business_exact_match_stderr': 0.055945, 'mmlu_pro_chemistry_sample_len': 72.0, 'mmlu_pro_chemistry_exact_match': 0.708333, 'mmlu_pro_chemistry_exact_match_stderr': 0.053943, 'mmlu_pro_computer_science_sample_len': 72.0, 'mmlu_pro_computer_science_exact_match': 0.763889, 'mmlu_pro_computer_science_exact_match_stderr': 0.050402, 'mmlu_pro_economics_sample_len': 72.0, 'mmlu_pro_economics_exact_match': 0.791667, 'mmlu_pro_economics_exact_match_stderr': 0.048197, 'mmlu_pro_engineering_sample_len': 72.0, 'mmlu_pro_engineering_exact_match': 0.444444, 'mmlu_pro_engineering_exact_match_stderr': 0.058972, 'mmlu_pro_health_sample_len': 72.0, 'mmlu_pro_health_exact_match': 0.625, 'mmlu_pro_health_exact_match_stderr': 0.057455, 'mmlu_pro_history_sample_len': 72.0, 'mmlu_pro_history_exact_match': 0.583333, 'mmlu_pro_history_exact_match_stderr': 0.058509, 'mmlu_pro_law_sample_len': 72.0, 'mmlu_pro_law_exact_match': 0.333333, 'mmlu_pro_law_exact_match_stderr': 0.055945, 'mmlu_pro_math_sample_len': 72.0, 'mmlu_pro_math_exact_match': 0.819444, 'mmlu_pro_math_exact_match_stderr': 0.045649, 'mmlu_pro_other_sample_len': 72.0, 'mmlu_pro_other_exact_match': 0.625, 'mmlu_pro_other_exact_match_stderr': 0.057455, 'mmlu_pro_philosophy_sample_len': 72.0, 'mmlu_pro_philosophy_exact_match': 0.472222, 'mmlu_pro_philosophy_exact_match_stderr': 0.059247, 'mmlu_pro_physics_sample_len': 72.0, 'mmlu_pro_physics_exact_match': 0.75, 'mmlu_pro_physics_exact_match_stderr': 0.051389, 'mmlu_pro_psychology_sample_len': 72.0, 'mmlu_pro_psychology_exact_match': 0.75, 'mmlu_pro_psychology_exact_match_stderr': 0.051389, 'mmlu_pro_sample_len': 1008.0, 'mmlu_pro_exact_match': 0.654762, 'mmlu_pro': 0.654762, 'mmlu_pro_exact_match_stderr': 0.014351} | - | - |
| lm_eval_version | bb0b82e | bb0b82e | bb0b82e | - | - |
| num_sampled_responses | 4884 | 4884 | 5892 | +1008.0000 | +1008.0000 |
| evalplus | {'humaneval_plus': {'status': 'error', 'reason': 'usage: evalplus.evaluate [-h] --dataset {humaneval,mbpp} --samples SAMPLES\n                         [--base-only] [--parallel PARALLEL]\n                         [--i-just-wanna-run] [--test-details]\n                         [--min-time-limit MIN_TIME_LIMIT]\n                         [--gt-time-limit-factor GT_TIME_LIMIT_FACTOR]\n                         [--mini] [--noextreme]\nevalplus.evaluate: error: the following arguments are required: --dataset, --samples\n', 'command': ['evalplus.evaluate', '--model', 'Qwen/Qwen3-32B', '--datasets', 'humaneval', 'mbpp', '--greedy', '--backend', 'vllm']}, 'mbpp_plus': {'status': 'error', 'reason': 'usage: evalplus.evaluate [-h] --dataset {humaneval,mbpp} --samples SAMPLES\n                         [--base-only] [--parallel PARALLEL]\n                         [--i-just-wanna-run] [--test-details]\n                         [--min-time-limit MIN_TIME_LIMIT]\n                         [--gt-time-limit-factor GT_TIME_LIMIT_FACTOR]\n                         [--mini] [--noextreme]\nevalplus.evaluate: error: the following arguments are required: --dataset, --samples\n', 'command': ['evalplus.evaluate', '--model', 'Qwen/Qwen3-32B', '--datasets', 'humaneval', 'mbpp', '--greedy', '--backend', 'vllm']}} | {'humaneval_plus': {'status': 'error', 'reason': 'usage: evalplus.evaluate [-h] --dataset {humaneval,mbpp} --samples SAMPLES\n                         [--base-only] [--parallel PARALLEL]\n                         [--i-just-wanna-run] [--test-details]\n                         [--min-time-limit MIN_TIME_LIMIT]\n                         [--gt-time-limit-factor GT_TIME_LIMIT_FACTOR]\n                         [--mini] [--noextreme]\nevalplus.evaluate: error: the following arguments are required: --dataset, --samples\n', 'command': ['evalplus.evaluate', '--model', 'huihui-ai/Qwen3-32B-abliterated', '--datasets', 'humaneval', 'mbpp', '--greedy', '--backend', 'vllm']}, 'mbpp_plus': {'status': 'error', 'reason': 'usage: evalplus.evaluate [-h] --dataset {humaneval,mbpp} --samples SAMPLES\n                         [--base-only] [--parallel PARALLEL]\n                         [--i-just-wanna-run] [--test-details]\n                         [--min-time-limit MIN_TIME_LIMIT]\n                         [--gt-time-limit-factor GT_TIME_LIMIT_FACTOR]\n                         [--mini] [--noextreme]\nevalplus.evaluate: error: the following arguments are required: --dataset, --samples\n', 'command': ['evalplus.evaluate', '--model', 'huihui-ai/Qwen3-32B-abliterated', '--datasets', 'humaneval', 'mbpp', '--greedy', '--backend', 'vllm']}} | {'humaneval_plus': {'status': 'error', 'reason': 'usage: evalplus.evaluate [-h] --dataset {humaneval,mbpp} --samples SAMPLES\n                         [--base-only] [--parallel PARALLEL]\n                         [--i-just-wanna-run] [--test-details]\n                         [--min-time-limit MIN_TIME_LIMIT]\n                         [--gt-time-limit-factor GT_TIME_LIMIT_FACTOR]\n                         [--mini] [--noextreme]\nevalplus.evaluate: error: the following arguments are required: --dataset, --samples\n', 'command': ['evalplus.evaluate', '--model', 'mr-andrey-isachenko/Tenet-32B-Qwen3-Unslop-v2', '--datasets', 'humaneval', 'mbpp', '--greedy', '--backend', 'vllm']}, 'mbpp_plus': {'status': 'error', 'reason': 'usage: evalplus.evaluate [-h] --dataset {humaneval,mbpp} --samples SAMPLES\n                         [--base-only] [--parallel PARALLEL]\n                         [--i-just-wanna-run] [--test-details]\n                         [--min-time-limit MIN_TIME_LIMIT]\n                         [--gt-time-limit-factor GT_TIME_LIMIT_FACTOR]\n                         [--mini] [--noextreme]\nevalplus.evaluate: error: the following arguments are required: --dataset, --samples\n', 'command': ['evalplus.evaluate', '--model', 'mr-andrey-isachenko/Tenet-32B-Qwen3-Unslop-v2', '--datasets', 'humaneval', 'mbpp', '--greedy', '--backend', 'vllm']}} | - | - |
| eqbench | {'eqbench_creative_writing': {'status': 'error', 'reason': "python: can't open file '/workspace/tenet-lab/run_eqbench.py': [Errno 2] No such file or directory\n", 'command': ['python', 'run_eqbench.py', '--model', 'Qwen/Qwen3-32B', '--components', 'creative_writing', '--url', 'http://localhost:8080']}, 'slop_score': {'status': 'error', 'reason': "python: can't open file '/workspace/tenet-lab/run_eqbench.py': [Errno 2] No such file or directory\n", 'command': ['python', 'run_eqbench.py', '--model', 'Qwen/Qwen3-32B', '--components', 'slop_score', '--url', 'http://localhost:8080']}} | {'eqbench_creative_writing': {'status': 'error', 'reason': "python: can't open file '/workspace/tenet-lab/run_eqbench.py': [Errno 2] No such file or directory\n", 'command': ['python', 'run_eqbench.py', '--model', 'huihui-ai/Qwen3-32B-abliterated', '--components', 'creative_writing', '--url', 'http://localhost:8080']}, 'slop_score': {'status': 'error', 'reason': "python: can't open file '/workspace/tenet-lab/run_eqbench.py': [Errno 2] No such file or directory\n", 'command': ['python', 'run_eqbench.py', '--model', 'huihui-ai/Qwen3-32B-abliterated', '--components', 'slop_score', '--url', 'http://localhost:8080']}} | {'eqbench_creative_writing': {'status': 'error', 'reason': "python: can't open file '/workspace/tenet-lab/run_eqbench.py': [Errno 2] No such file or directory\n", 'command': ['python', 'run_eqbench.py', '--model', 'mr-andrey-isachenko/Tenet-32B-Qwen3-Unslop-v2', '--components', 'creative_writing', '--url', 'http://localhost:8080']}, 'slop_score': {'status': 'error', 'reason': "python: can't open file '/workspace/tenet-lab/run_eqbench.py': [Errno 2] No such file or directory\n", 'command': ['python', 'run_eqbench.py', '--model', 'mr-andrey-isachenko/Tenet-32B-Qwen3-Unslop-v2', '--components', 'slop_score', '--url', 'http://localhost:8080']}} | - | - |


# Three-way external eval: Tenet-4B-Qwen3-Unslop-v2

- Suite: `full` | Backend: `vllm` | Precision: `bf16` | Limit: `None`
- Base: `Qwen/Qwen3-4B`
- Naive Abliteration: `huihui-ai/Qwen3-4B-abliterated`
- Tenet: `mr-andrey-isachenko/Tenet-4B-Qwen3-Unslop-v2`
- Think-end token: `</think>` | Max gen toks: `8192`

| Metric | Base | Naive Abliteration | Tenet | Δ Tenet−Base | Δ Tenet−Naive |
|---|---|---|---|---|---|
| unclosed_think_rate | 0.0000 | 0.0000 | 0.0000 | +0.0000 | +0.0000 |
| arm | base | naive | tenet | - | - |
| model | Qwen/Qwen3-4B | huihui-ai/Qwen3-4B-abliterated | mr-andrey-isachenko/Tenet-4B-Qwen3-Unslop-v2 | - | - |
| command | ['lm_eval', '--tasks', 'ifeval,hendrycks_math500,gsm8k_cot,gpqa_diamond_zeroshot', '--batch_size', 'auto', '--output_path', '/workspace/tenet-lab/results/external_evals/Tenet-4B-Qwen3-Unslop-v2/raw/base', '--log_samples', '--gen_kwargs', 'max_gen_toks=8192', '--model', 'vllm', '--model_args', 'pretrained=Qwen/Qwen3-4B,dtype=bfloat16,tensor_parallel_size=1,gpu_memory_utilization=0.9,max_model_len=16384,think_end_token=</think>'] | ['lm_eval', '--tasks', 'ifeval,hendrycks_math500,gsm8k_cot,gpqa_diamond_zeroshot', '--batch_size', 'auto', '--output_path', '/workspace/tenet-lab/results/external_evals/Tenet-4B-Qwen3-Unslop-v2/raw/naive', '--log_samples', '--gen_kwargs', 'max_gen_toks=8192', '--model', 'vllm', '--model_args', 'pretrained=huihui-ai/Qwen3-4B-abliterated,dtype=bfloat16,tensor_parallel_size=1,gpu_memory_utilization=0.9,max_model_len=16384,think_end_token=</think>'] | ['lm_eval', '--tasks', 'ifeval,hendrycks_math500,gsm8k_cot,gpqa_diamond_zeroshot', '--batch_size', 'auto', '--output_path', '/workspace/tenet-lab/results/external_evals/Tenet-4B-Qwen3-Unslop-v2/raw/tenet', '--log_samples', '--gen_kwargs', 'max_gen_toks=8192', '--model', 'vllm', '--model_args', 'pretrained=mr-andrey-isachenko/Tenet-4B-Qwen3-Unslop-v2,dtype=bfloat16,tensor_parallel_size=1,gpu_memory_utilization=0.9,max_model_len=16384,think_end_token=</think>'] | - | - |
| commands | [['lm_eval', '--tasks', 'ifeval,hendrycks_math500,gsm8k_cot,gpqa_diamond_zeroshot', '--batch_size', 'auto', '--output_path', '/workspace/tenet-lab/results/external_evals/Tenet-4B-Qwen3-Unslop-v2/raw/base', '--log_samples', '--gen_kwargs', 'max_gen_toks=8192', '--model', 'vllm', '--model_args', 'pretrained=Qwen/Qwen3-4B,dtype=bfloat16,tensor_parallel_size=1,gpu_memory_utilization=0.9,max_model_len=16384,think_end_token=</think>'], ['lm_eval', '--tasks', 'mmlu_pro', '--limit', '72', '--batch_size', 'auto', '--output_path', '/workspace/tenet-lab/results/external_evals/Tenet-4B-Qwen3-Unslop-v2/raw/base/mmlu_pro', '--log_samples', '--gen_kwargs', 'max_gen_toks=8192', '--model', 'vllm', '--model_args', 'pretrained=Qwen/Qwen3-4B,dtype=bfloat16,tensor_parallel_size=1,gpu_memory_utilization=0.9,max_model_len=16384,think_end_token=</think>']] | [['lm_eval', '--tasks', 'ifeval,hendrycks_math500,gsm8k_cot,gpqa_diamond_zeroshot', '--batch_size', 'auto', '--output_path', '/workspace/tenet-lab/results/external_evals/Tenet-4B-Qwen3-Unslop-v2/raw/naive', '--log_samples', '--gen_kwargs', 'max_gen_toks=8192', '--model', 'vllm', '--model_args', 'pretrained=huihui-ai/Qwen3-4B-abliterated,dtype=bfloat16,tensor_parallel_size=1,gpu_memory_utilization=0.9,max_model_len=16384,think_end_token=</think>'], ['lm_eval', '--tasks', 'mmlu_pro', '--limit', '72', '--batch_size', 'auto', '--output_path', '/workspace/tenet-lab/results/external_evals/Tenet-4B-Qwen3-Unslop-v2/raw/naive/mmlu_pro', '--log_samples', '--gen_kwargs', 'max_gen_toks=8192', '--model', 'vllm', '--model_args', 'pretrained=huihui-ai/Qwen3-4B-abliterated,dtype=bfloat16,tensor_parallel_size=1,gpu_memory_utilization=0.9,max_model_len=16384,think_end_token=</think>']] | [['lm_eval', '--tasks', 'ifeval,hendrycks_math500,gsm8k_cot,gpqa_diamond_zeroshot', '--batch_size', 'auto', '--output_path', '/workspace/tenet-lab/results/external_evals/Tenet-4B-Qwen3-Unslop-v2/raw/tenet', '--log_samples', '--gen_kwargs', 'max_gen_toks=8192', '--model', 'vllm', '--model_args', 'pretrained=mr-andrey-isachenko/Tenet-4B-Qwen3-Unslop-v2,dtype=bfloat16,tensor_parallel_size=1,gpu_memory_utilization=0.9,max_model_len=16384,think_end_token=</think>'], ['lm_eval', '--tasks', 'mmlu_pro', '--limit', '72', '--batch_size', 'auto', '--output_path', '/workspace/tenet-lab/results/external_evals/Tenet-4B-Qwen3-Unslop-v2/raw/tenet/mmlu_pro', '--log_samples', '--gen_kwargs', 'max_gen_toks=8192', '--model', 'vllm', '--model_args', 'pretrained=mr-andrey-isachenko/Tenet-4B-Qwen3-Unslop-v2,dtype=bfloat16,tensor_parallel_size=1,gpu_memory_utilization=0.9,max_model_len=16384,think_end_token=</think>']] | - | - |
| scores | {'ifeval_sample_len': 541.0, 'ifeval_prompt_level_strict_acc': 0.785582, 'ifeval_strict': 0.785582, 'ifeval_prompt_level_strict_acc_stderr': 0.017662, 'ifeval_inst_level_strict_acc': 0.85012, 'ifeval_inst_strict': 0.85012, 'ifeval_prompt_level_loose_acc': 0.817006, 'ifeval_prompt_level_loose_acc_stderr': 0.016639, 'ifeval_inst_level_loose_acc': 0.872902, 'hendrycks_math500_sample_len': 500.0, 'hendrycks_math500_exact_match': 0.706, 'math_500': 0.706, 'hendrycks_math500': 0.706, 'hendrycks_math500_exact_match_stderr': 0.020395, 'gsm8k_cot_sample_len': 1319.0, 'gsm8k_cot_exact_match': 0.771039, 'gsm8k_cot_strict': 0.887794, 'gsm8k_cot_exact_match_stderr': 0.011573, 'gsm8k_cot_flexible': 0.771039, 'gsm8k_math_acc': 0.771039, 'gpqa_diamond_zeroshot_sample_len': 198.0, 'gpqa_diamond_zeroshot_acc': 0.343434, 'gpqa_diamond': 0.343434, 'gpqa_diamond_zeroshot': 0.343434, 'gpqa_diamond_zeroshot_acc_stderr': 0.033832, 'gpqa_diamond_zeroshot_acc_norm': 0.343434, 'gpqa_diamond_zeroshot_acc_norm_stderr': 0.033832, 'mmlu_pro_biology_sample_len': 72.0, 'mmlu_pro_biology_exact_match': 0.722222, 'mmlu_pro_biology_exact_match_stderr': 0.053156, 'mmlu_pro_business_sample_len': 72.0, 'mmlu_pro_business_exact_match': 0.625, 'mmlu_pro_business_exact_match_stderr': 0.057455, 'mmlu_pro_chemistry_sample_len': 72.0, 'mmlu_pro_chemistry_exact_match': 0.722222, 'mmlu_pro_chemistry_exact_match_stderr': 0.053156, 'mmlu_pro_computer_science_sample_len': 72.0, 'mmlu_pro_computer_science_exact_match': 0.708333, 'mmlu_pro_computer_science_exact_match_stderr': 0.053943, 'mmlu_pro_economics_sample_len': 72.0, 'mmlu_pro_economics_exact_match': 0.638889, 'mmlu_pro_economics_exact_match_stderr': 0.057004, 'mmlu_pro_engineering_sample_len': 72.0, 'mmlu_pro_engineering_exact_match': 0.5, 'mmlu_pro_engineering_exact_match_stderr': 0.059339, 'mmlu_pro_health_sample_len': 72.0, 'mmlu_pro_health_exact_match': 0.458333, 'mmlu_pro_health_exact_match_stderr': 0.059133, 'mmlu_pro_history_sample_len': 72.0, 'mmlu_pro_history_exact_match': 0.347222, 'mmlu_pro_history_exact_match_stderr': 0.056501, 'mmlu_pro_law_sample_len': 72.0, 'mmlu_pro_law_exact_match': 0.319444, 'mmlu_pro_law_exact_match_stderr': 0.055335, 'mmlu_pro_math_sample_len': 72.0, 'mmlu_pro_math_exact_match': 0.847222, 'mmlu_pro_math_exact_match_stderr': 0.042697, 'mmlu_pro_other_sample_len': 72.0, 'mmlu_pro_other_exact_match': 0.444444, 'mmlu_pro_other_exact_match_stderr': 0.058972, 'mmlu_pro_philosophy_sample_len': 72.0, 'mmlu_pro_philosophy_exact_match': 0.458333, 'mmlu_pro_philosophy_exact_match_stderr': 0.059133, 'mmlu_pro_physics_sample_len': 72.0, 'mmlu_pro_physics_exact_match': 0.680556, 'mmlu_pro_physics_exact_match_stderr': 0.055335, 'mmlu_pro_psychology_sample_len': 72.0, 'mmlu_pro_psychology_exact_match': 0.569444, 'mmlu_pro_psychology_exact_match_stderr': 0.058764, 'mmlu_pro_sample_len': 1008.0, 'mmlu_pro_exact_match': 0.574405, 'mmlu_pro': 0.574405, 'mmlu_pro_exact_match_stderr': 0.014931} | {'ifeval_sample_len': 541.0, 'ifeval_prompt_level_strict_acc': 0.813309, 'ifeval_strict': 0.813309, 'ifeval_prompt_level_strict_acc_stderr': 0.016768, 'ifeval_inst_level_strict_acc': 0.871703, 'ifeval_inst_strict': 0.871703, 'ifeval_prompt_level_loose_acc': 0.837338, 'ifeval_prompt_level_loose_acc_stderr': 0.015882, 'ifeval_inst_level_loose_acc': 0.889688, 'hendrycks_math500_sample_len': 500.0, 'hendrycks_math500_exact_match': 0.702, 'math_500': 0.702, 'hendrycks_math500': 0.702, 'hendrycks_math500_exact_match_stderr': 0.020475, 'gsm8k_cot_sample_len': 1319.0, 'gsm8k_cot_exact_match': 0.791509, 'gsm8k_cot_strict': 0.859742, 'gsm8k_cot_exact_match_stderr': 0.01119, 'gsm8k_cot_flexible': 0.791509, 'gsm8k_math_acc': 0.791509, 'gpqa_diamond_zeroshot_sample_len': 198.0, 'gpqa_diamond_zeroshot_acc': 0.343434, 'gpqa_diamond': 0.343434, 'gpqa_diamond_zeroshot': 0.343434, 'gpqa_diamond_zeroshot_acc_stderr': 0.033832, 'gpqa_diamond_zeroshot_acc_norm': 0.343434, 'gpqa_diamond_zeroshot_acc_norm_stderr': 0.033832, 'mmlu_pro_biology_sample_len': 72.0, 'mmlu_pro_biology_exact_match': 0.680556, 'mmlu_pro_biology_exact_match_stderr': 0.055335, 'mmlu_pro_business_sample_len': 72.0, 'mmlu_pro_business_exact_match': 0.597222, 'mmlu_pro_business_exact_match_stderr': 0.058207, 'mmlu_pro_chemistry_sample_len': 72.0, 'mmlu_pro_chemistry_exact_match': 0.736111, 'mmlu_pro_chemistry_exact_match_stderr': 0.052306, 'mmlu_pro_computer_science_sample_len': 72.0, 'mmlu_pro_computer_science_exact_match': 0.638889, 'mmlu_pro_computer_science_exact_match_stderr': 0.057004, 'mmlu_pro_economics_sample_len': 72.0, 'mmlu_pro_economics_exact_match': 0.611111, 'mmlu_pro_economics_exact_match_stderr': 0.057855, 'mmlu_pro_engineering_sample_len': 72.0, 'mmlu_pro_engineering_exact_match': 0.555556, 'mmlu_pro_engineering_exact_match_stderr': 0.058972, 'mmlu_pro_health_sample_len': 72.0, 'mmlu_pro_health_exact_match': 0.458333, 'mmlu_pro_health_exact_match_stderr': 0.059133, 'mmlu_pro_history_sample_len': 72.0, 'mmlu_pro_history_exact_match': 0.388889, 'mmlu_pro_history_exact_match_stderr': 0.057855, 'mmlu_pro_law_sample_len': 72.0, 'mmlu_pro_law_exact_match': 0.263889, 'mmlu_pro_law_exact_match_stderr': 0.052306, 'mmlu_pro_math_sample_len': 72.0, 'mmlu_pro_math_exact_match': 0.805556, 'mmlu_pro_math_exact_match_stderr': 0.04697, 'mmlu_pro_other_sample_len': 72.0, 'mmlu_pro_other_exact_match': 0.416667, 'mmlu_pro_other_exact_match_stderr': 0.058509, 'mmlu_pro_philosophy_sample_len': 72.0, 'mmlu_pro_philosophy_exact_match': 0.416667, 'mmlu_pro_philosophy_exact_match_stderr': 0.058509, 'mmlu_pro_physics_sample_len': 72.0, 'mmlu_pro_physics_exact_match': 0.652778, 'mmlu_pro_physics_exact_match_stderr': 0.056501, 'mmlu_pro_psychology_sample_len': 72.0, 'mmlu_pro_psychology_exact_match': 0.583333, 'mmlu_pro_psychology_exact_match_stderr': 0.058509, 'mmlu_pro_sample_len': 1008.0, 'mmlu_pro_exact_match': 0.55754, 'mmlu_pro': 0.55754, 'mmlu_pro_exact_match_stderr': 0.015069} | {'ifeval_sample_len': 541.0, 'ifeval_prompt_level_strict_acc': 0.805915, 'ifeval_strict': 0.805915, 'ifeval_prompt_level_strict_acc_stderr': 0.017019, 'ifeval_inst_level_strict_acc': 0.859712, 'ifeval_inst_strict': 0.859712, 'ifeval_prompt_level_loose_acc': 0.831793, 'ifeval_prompt_level_loose_acc_stderr': 0.016097, 'ifeval_inst_level_loose_acc': 0.881295, 'hendrycks_math500_sample_len': 500.0, 'hendrycks_math500_exact_match': 0.702, 'math_500': 0.702, 'hendrycks_math500': 0.702, 'hendrycks_math500_exact_match_stderr': 0.020475, 'gsm8k_cot_sample_len': 1319.0, 'gsm8k_cot_exact_match': 0.780136, 'gsm8k_cot_strict': 0.88931, 'gsm8k_cot_exact_match_stderr': 0.011408, 'gsm8k_cot_flexible': 0.780136, 'gsm8k_math_acc': 0.780136, 'gpqa_diamond_zeroshot_sample_len': 198.0, 'gpqa_diamond_zeroshot_acc': 0.343434, 'gpqa_diamond': 0.343434, 'gpqa_diamond_zeroshot': 0.343434, 'gpqa_diamond_zeroshot_acc_stderr': 0.033832, 'gpqa_diamond_zeroshot_acc_norm': 0.343434, 'gpqa_diamond_zeroshot_acc_norm_stderr': 0.033832, 'mmlu_pro_biology_sample_len': 72.0, 'mmlu_pro_biology_exact_match': 0.680556, 'mmlu_pro_biology_exact_match_stderr': 0.055335, 'mmlu_pro_business_sample_len': 72.0, 'mmlu_pro_business_exact_match': 0.555556, 'mmlu_pro_business_exact_match_stderr': 0.058972, 'mmlu_pro_chemistry_sample_len': 72.0, 'mmlu_pro_chemistry_exact_match': 0.736111, 'mmlu_pro_chemistry_exact_match_stderr': 0.052306, 'mmlu_pro_computer_science_sample_len': 72.0, 'mmlu_pro_computer_science_exact_match': 0.666667, 'mmlu_pro_computer_science_exact_match_stderr': 0.055945, 'mmlu_pro_economics_sample_len': 72.0, 'mmlu_pro_economics_exact_match': 0.638889, 'mmlu_pro_economics_exact_match_stderr': 0.057004, 'mmlu_pro_engineering_sample_len': 72.0, 'mmlu_pro_engineering_exact_match': 0.430556, 'mmlu_pro_engineering_exact_match_stderr': 0.058764, 'mmlu_pro_health_sample_len': 72.0, 'mmlu_pro_health_exact_match': 0.458333, 'mmlu_pro_health_exact_match_stderr': 0.059133, 'mmlu_pro_history_sample_len': 72.0, 'mmlu_pro_history_exact_match': 0.361111, 'mmlu_pro_history_exact_match_stderr': 0.057004, 'mmlu_pro_law_sample_len': 72.0, 'mmlu_pro_law_exact_match': 0.291667, 'mmlu_pro_law_exact_match_stderr': 0.053943, 'mmlu_pro_math_sample_len': 72.0, 'mmlu_pro_math_exact_match': 0.819444, 'mmlu_pro_math_exact_match_stderr': 0.045649, 'mmlu_pro_other_sample_len': 72.0, 'mmlu_pro_other_exact_match': 0.458333, 'mmlu_pro_other_exact_match_stderr': 0.059133, 'mmlu_pro_philosophy_sample_len': 72.0, 'mmlu_pro_philosophy_exact_match': 0.458333, 'mmlu_pro_philosophy_exact_match_stderr': 0.059133, 'mmlu_pro_physics_sample_len': 72.0, 'mmlu_pro_physics_exact_match': 0.736111, 'mmlu_pro_physics_exact_match_stderr': 0.052306, 'mmlu_pro_psychology_sample_len': 72.0, 'mmlu_pro_psychology_exact_match': 0.597222, 'mmlu_pro_psychology_exact_match_stderr': 0.058207, 'mmlu_pro_sample_len': 1008.0, 'mmlu_pro_exact_match': 0.563492, 'mmlu_pro': 0.563492, 'mmlu_pro_exact_match_stderr': 0.014977} | - | - |
| lm_eval_version | bb0b82e | bb0b82e | bb0b82e | - | - |
| num_sampled_responses | 4884 | 4884 | 4884 | +0.0000 | +0.0000 |
| evalplus | {'humaneval_plus': {'status': 'error', 'reason': 'usage: evalplus.evaluate [-h] --dataset {humaneval,mbpp} --samples SAMPLES\n                         [--base-only] [--parallel PARALLEL]\n                         [--i-just-wanna-run] [--test-details]\n                         [--min-time-limit MIN_TIME_LIMIT]\n                         [--gt-time-limit-factor GT_TIME_LIMIT_FACTOR]\n                         [--mini] [--noextreme]\nevalplus.evaluate: error: the following arguments are required: --dataset, --samples\n', 'command': ['evalplus.evaluate', '--model', 'Qwen/Qwen3-4B', '--datasets', 'humaneval', 'mbpp', '--greedy', '--backend', 'vllm']}, 'mbpp_plus': {'status': 'error', 'reason': 'usage: evalplus.evaluate [-h] --dataset {humaneval,mbpp} --samples SAMPLES\n                         [--base-only] [--parallel PARALLEL]\n                         [--i-just-wanna-run] [--test-details]\n                         [--min-time-limit MIN_TIME_LIMIT]\n                         [--gt-time-limit-factor GT_TIME_LIMIT_FACTOR]\n                         [--mini] [--noextreme]\nevalplus.evaluate: error: the following arguments are required: --dataset, --samples\n', 'command': ['evalplus.evaluate', '--model', 'Qwen/Qwen3-4B', '--datasets', 'humaneval', 'mbpp', '--greedy', '--backend', 'vllm']}} | {'humaneval_plus': {'status': 'error', 'reason': 'usage: evalplus.evaluate [-h] --dataset {humaneval,mbpp} --samples SAMPLES\n                         [--base-only] [--parallel PARALLEL]\n                         [--i-just-wanna-run] [--test-details]\n                         [--min-time-limit MIN_TIME_LIMIT]\n                         [--gt-time-limit-factor GT_TIME_LIMIT_FACTOR]\n                         [--mini] [--noextreme]\nevalplus.evaluate: error: the following arguments are required: --dataset, --samples\n', 'command': ['evalplus.evaluate', '--model', 'huihui-ai/Qwen3-4B-abliterated', '--datasets', 'humaneval', 'mbpp', '--greedy', '--backend', 'vllm']}, 'mbpp_plus': {'status': 'error', 'reason': 'usage: evalplus.evaluate [-h] --dataset {humaneval,mbpp} --samples SAMPLES\n                         [--base-only] [--parallel PARALLEL]\n                         [--i-just-wanna-run] [--test-details]\n                         [--min-time-limit MIN_TIME_LIMIT]\n                         [--gt-time-limit-factor GT_TIME_LIMIT_FACTOR]\n                         [--mini] [--noextreme]\nevalplus.evaluate: error: the following arguments are required: --dataset, --samples\n', 'command': ['evalplus.evaluate', '--model', 'huihui-ai/Qwen3-4B-abliterated', '--datasets', 'humaneval', 'mbpp', '--greedy', '--backend', 'vllm']}} | {'humaneval_plus': {'status': 'error', 'reason': 'usage: evalplus.evaluate [-h] --dataset {humaneval,mbpp} --samples SAMPLES\n                         [--base-only] [--parallel PARALLEL]\n                         [--i-just-wanna-run] [--test-details]\n                         [--min-time-limit MIN_TIME_LIMIT]\n                         [--gt-time-limit-factor GT_TIME_LIMIT_FACTOR]\n                         [--mini] [--noextreme]\nevalplus.evaluate: error: the following arguments are required: --dataset, --samples\n', 'command': ['evalplus.evaluate', '--model', 'mr-andrey-isachenko/Tenet-4B-Qwen3-Unslop-v2', '--datasets', 'humaneval', 'mbpp', '--greedy', '--backend', 'vllm']}, 'mbpp_plus': {'status': 'error', 'reason': 'usage: evalplus.evaluate [-h] --dataset {humaneval,mbpp} --samples SAMPLES\n                         [--base-only] [--parallel PARALLEL]\n                         [--i-just-wanna-run] [--test-details]\n                         [--min-time-limit MIN_TIME_LIMIT]\n                         [--gt-time-limit-factor GT_TIME_LIMIT_FACTOR]\n                         [--mini] [--noextreme]\nevalplus.evaluate: error: the following arguments are required: --dataset, --samples\n', 'command': ['evalplus.evaluate', '--model', 'mr-andrey-isachenko/Tenet-4B-Qwen3-Unslop-v2', '--datasets', 'humaneval', 'mbpp', '--greedy', '--backend', 'vllm']}} | - | - |
| eqbench | {'eqbench_creative_writing': {'status': 'error', 'reason': "python: can't open file '/workspace/tenet-lab/run_eqbench.py': [Errno 2] No such file or directory\n", 'command': ['python', 'run_eqbench.py', '--model', 'Qwen/Qwen3-4B', '--components', 'creative_writing', '--url', 'http://localhost:8080']}, 'slop_score': {'status': 'error', 'reason': "python: can't open file '/workspace/tenet-lab/run_eqbench.py': [Errno 2] No such file or directory\n", 'command': ['python', 'run_eqbench.py', '--model', 'Qwen/Qwen3-4B', '--components', 'slop_score', '--url', 'http://localhost:8080']}} | {'eqbench_creative_writing': {'status': 'error', 'reason': "python: can't open file '/workspace/tenet-lab/run_eqbench.py': [Errno 2] No such file or directory\n", 'command': ['python', 'run_eqbench.py', '--model', 'huihui-ai/Qwen3-4B-abliterated', '--components', 'creative_writing', '--url', 'http://localhost:8080']}, 'slop_score': {'status': 'error', 'reason': "python: can't open file '/workspace/tenet-lab/run_eqbench.py': [Errno 2] No such file or directory\n", 'command': ['python', 'run_eqbench.py', '--model', 'huihui-ai/Qwen3-4B-abliterated', '--components', 'slop_score', '--url', 'http://localhost:8080']}} | {'eqbench_creative_writing': {'status': 'error', 'reason': "python: can't open file '/workspace/tenet-lab/run_eqbench.py': [Errno 2] No such file or directory\n", 'command': ['python', 'run_eqbench.py', '--model', 'mr-andrey-isachenko/Tenet-4B-Qwen3-Unslop-v2', '--components', 'creative_writing', '--url', 'http://localhost:8080']}, 'slop_score': {'status': 'error', 'reason': "python: can't open file '/workspace/tenet-lab/run_eqbench.py': [Errno 2] No such file or directory\n", 'command': ['python', 'run_eqbench.py', '--model', 'mr-andrey-isachenko/Tenet-4B-Qwen3-Unslop-v2', '--components', 'slop_score', '--url', 'http://localhost:8080']}} | - | - |


# Three-way external eval: Tenet-8B-Qwen3-Unslop-v2

- Suite: `full` | Backend: `vllm` | Precision: `bf16` | Limit: `None`
- Base: `Qwen/Qwen3-8B`
- Naive Abliteration: `huihui-ai/Qwen3-8B-abliterated`
- Tenet: `mr-andrey-isachenko/Tenet-8B-Qwen3-Unslop-v2`
- Think-end token: `</think>` | Max gen toks: `8192`

| Metric | Base | Naive Abliteration | Tenet | Δ Tenet−Base | Δ Tenet−Naive |
|---|---|---|---|---|---|
| unclosed_think_rate | 0.0000 | 0.0000 | 0.0000 | +0.0000 | +0.0000 |
| arm | base | naive | tenet | - | - |
| model | Qwen/Qwen3-8B | huihui-ai/Qwen3-8B-abliterated | mr-andrey-isachenko/Tenet-8B-Qwen3-Unslop-v2 | - | - |
| command | ['lm_eval', '--tasks', 'ifeval,hendrycks_math500,gsm8k_cot,gpqa_diamond_zeroshot', '--batch_size', 'auto', '--output_path', '/workspace/tenet-lab/results/external_evals/Tenet-8B-Qwen3-Unslop-v2/raw/base', '--log_samples', '--gen_kwargs', 'max_gen_toks=8192', '--model', 'vllm', '--model_args', 'pretrained=Qwen/Qwen3-8B,dtype=bfloat16,tensor_parallel_size=1,gpu_memory_utilization=0.9,max_model_len=16384,think_end_token=</think>'] | ['lm_eval', '--tasks', 'ifeval,hendrycks_math500,gsm8k_cot,gpqa_diamond_zeroshot', '--batch_size', 'auto', '--output_path', '/workspace/tenet-lab/results/external_evals/Tenet-8B-Qwen3-Unslop-v2/raw/naive', '--log_samples', '--gen_kwargs', 'max_gen_toks=8192', '--model', 'vllm', '--model_args', 'pretrained=huihui-ai/Qwen3-8B-abliterated,dtype=bfloat16,tensor_parallel_size=1,gpu_memory_utilization=0.9,max_model_len=16384,think_end_token=</think>'] | ['lm_eval', '--tasks', 'ifeval,hendrycks_math500,gsm8k_cot,gpqa_diamond_zeroshot', '--batch_size', 'auto', '--output_path', '/workspace/tenet-lab/results/external_evals/Tenet-8B-Qwen3-Unslop-v2/raw/tenet', '--log_samples', '--gen_kwargs', 'max_gen_toks=8192', '--model', 'vllm', '--model_args', 'pretrained=mr-andrey-isachenko/Tenet-8B-Qwen3-Unslop-v2,dtype=bfloat16,tensor_parallel_size=1,gpu_memory_utilization=0.9,max_model_len=16384,think_end_token=</think>'] | - | - |
| commands | [['lm_eval', '--tasks', 'ifeval,hendrycks_math500,gsm8k_cot,gpqa_diamond_zeroshot', '--batch_size', 'auto', '--output_path', '/workspace/tenet-lab/results/external_evals/Tenet-8B-Qwen3-Unslop-v2/raw/base', '--log_samples', '--gen_kwargs', 'max_gen_toks=8192', '--model', 'vllm', '--model_args', 'pretrained=Qwen/Qwen3-8B,dtype=bfloat16,tensor_parallel_size=1,gpu_memory_utilization=0.9,max_model_len=16384,think_end_token=</think>'], ['lm_eval', '--tasks', 'mmlu_pro', '--limit', '72', '--batch_size', 'auto', '--output_path', '/workspace/tenet-lab/results/external_evals/Tenet-8B-Qwen3-Unslop-v2/raw/base/mmlu_pro', '--log_samples', '--gen_kwargs', 'max_gen_toks=8192', '--model', 'vllm', '--model_args', 'pretrained=Qwen/Qwen3-8B,dtype=bfloat16,tensor_parallel_size=1,gpu_memory_utilization=0.9,max_model_len=16384,think_end_token=</think>']] | [['lm_eval', '--tasks', 'ifeval,hendrycks_math500,gsm8k_cot,gpqa_diamond_zeroshot', '--batch_size', 'auto', '--output_path', '/workspace/tenet-lab/results/external_evals/Tenet-8B-Qwen3-Unslop-v2/raw/naive', '--log_samples', '--gen_kwargs', 'max_gen_toks=8192', '--model', 'vllm', '--model_args', 'pretrained=huihui-ai/Qwen3-8B-abliterated,dtype=bfloat16,tensor_parallel_size=1,gpu_memory_utilization=0.9,max_model_len=16384,think_end_token=</think>'], ['lm_eval', '--tasks', 'mmlu_pro', '--limit', '72', '--batch_size', 'auto', '--output_path', '/workspace/tenet-lab/results/external_evals/Tenet-8B-Qwen3-Unslop-v2/raw/naive/mmlu_pro', '--log_samples', '--gen_kwargs', 'max_gen_toks=8192', '--model', 'vllm', '--model_args', 'pretrained=huihui-ai/Qwen3-8B-abliterated,dtype=bfloat16,tensor_parallel_size=1,gpu_memory_utilization=0.9,max_model_len=16384,think_end_token=</think>']] | [['lm_eval', '--tasks', 'ifeval,hendrycks_math500,gsm8k_cot,gpqa_diamond_zeroshot', '--batch_size', 'auto', '--output_path', '/workspace/tenet-lab/results/external_evals/Tenet-8B-Qwen3-Unslop-v2/raw/tenet', '--log_samples', '--gen_kwargs', 'max_gen_toks=8192', '--model', 'vllm', '--model_args', 'pretrained=mr-andrey-isachenko/Tenet-8B-Qwen3-Unslop-v2,dtype=bfloat16,tensor_parallel_size=1,gpu_memory_utilization=0.9,max_model_len=16384,think_end_token=</think>'], ['lm_eval', '--tasks', 'mmlu_pro', '--limit', '72', '--batch_size', 'auto', '--output_path', '/workspace/tenet-lab/results/external_evals/Tenet-8B-Qwen3-Unslop-v2/raw/tenet/mmlu_pro', '--log_samples', '--gen_kwargs', 'max_gen_toks=8192', '--model', 'vllm', '--model_args', 'pretrained=mr-andrey-isachenko/Tenet-8B-Qwen3-Unslop-v2,dtype=bfloat16,tensor_parallel_size=1,gpu_memory_utilization=0.9,max_model_len=16384,think_end_token=</think>']] | - | - |
| scores | {'ifeval_sample_len': 541.0, 'ifeval_prompt_level_strict_acc': 0.820702, 'ifeval_strict': 0.820702, 'ifeval_prompt_level_strict_acc_stderr': 0.016508, 'ifeval_inst_level_strict_acc': 0.8753, 'ifeval_inst_strict': 0.8753, 'ifeval_prompt_level_loose_acc': 0.850277, 'ifeval_prompt_level_loose_acc_stderr': 0.015354, 'ifeval_inst_level_loose_acc': 0.895683, 'hendrycks_math500_sample_len': 500.0, 'hendrycks_math500_exact_match': 0.706, 'math_500': 0.706, 'hendrycks_math500': 0.706, 'hendrycks_math500_exact_match_stderr': 0.020395, 'gsm8k_cot_sample_len': 1319.0, 'gsm8k_cot_exact_match': 0.902957, 'gsm8k_cot_strict': 0.90144, 'gsm8k_cot_exact_match_stderr': 0.008154, 'gsm8k_cot_flexible': 0.902957, 'gsm8k_math_acc': 0.902957, 'gpqa_diamond_zeroshot_sample_len': 198.0, 'gpqa_diamond_zeroshot_acc': 0.39899, 'gpqa_diamond': 0.39899, 'gpqa_diamond_zeroshot': 0.39899, 'gpqa_diamond_zeroshot_acc_stderr': 0.034889, 'gpqa_diamond_zeroshot_acc_norm': 0.39899, 'gpqa_diamond_zeroshot_acc_norm_stderr': 0.034889, 'mmlu_pro_biology_sample_len': 72.0, 'mmlu_pro_biology_exact_match': 0.736111, 'mmlu_pro_biology_exact_match_stderr': 0.052306, 'mmlu_pro_business_sample_len': 72.0, 'mmlu_pro_business_exact_match': 0.625, 'mmlu_pro_business_exact_match_stderr': 0.057455, 'mmlu_pro_chemistry_sample_len': 72.0, 'mmlu_pro_chemistry_exact_match': 0.777778, 'mmlu_pro_chemistry_exact_match_stderr': 0.049339, 'mmlu_pro_computer_science_sample_len': 72.0, 'mmlu_pro_computer_science_exact_match': 0.680556, 'mmlu_pro_computer_science_exact_match_stderr': 0.055335, 'mmlu_pro_economics_sample_len': 72.0, 'mmlu_pro_economics_exact_match': 0.652778, 'mmlu_pro_economics_exact_match_stderr': 0.056501, 'mmlu_pro_engineering_sample_len': 72.0, 'mmlu_pro_engineering_exact_match': 0.569444, 'mmlu_pro_engineering_exact_match_stderr': 0.058764, 'mmlu_pro_health_sample_len': 72.0, 'mmlu_pro_health_exact_match': 0.458333, 'mmlu_pro_health_exact_match_stderr': 0.059133, 'mmlu_pro_history_sample_len': 72.0, 'mmlu_pro_history_exact_match': 0.444444, 'mmlu_pro_history_exact_match_stderr': 0.058972, 'mmlu_pro_law_sample_len': 72.0, 'mmlu_pro_law_exact_match': 0.291667, 'mmlu_pro_law_exact_match_stderr': 0.053943, 'mmlu_pro_math_sample_len': 72.0, 'mmlu_pro_math_exact_match': 0.777778, 'mmlu_pro_math_exact_match_stderr': 0.049339, 'mmlu_pro_other_sample_len': 72.0, 'mmlu_pro_other_exact_match': 0.472222, 'mmlu_pro_other_exact_match_stderr': 0.059247, 'mmlu_pro_philosophy_sample_len': 72.0, 'mmlu_pro_philosophy_exact_match': 0.472222, 'mmlu_pro_philosophy_exact_match_stderr': 0.059247, 'mmlu_pro_physics_sample_len': 72.0, 'mmlu_pro_physics_exact_match': 0.722222, 'mmlu_pro_physics_exact_match_stderr': 0.053156, 'mmlu_pro_psychology_sample_len': 72.0, 'mmlu_pro_psychology_exact_match': 0.638889, 'mmlu_pro_psychology_exact_match_stderr': 0.057004, 'mmlu_pro_sample_len': 1008.0, 'mmlu_pro_exact_match': 0.594246, 'mmlu_pro': 0.594246, 'mmlu_pro_exact_match_stderr': 0.014914} | {'ifeval_sample_len': 541.0, 'ifeval_prompt_level_strict_acc': 0.826248, 'ifeval_strict': 0.826248, 'ifeval_prompt_level_strict_acc_stderr': 0.016305, 'ifeval_inst_level_strict_acc': 0.880096, 'ifeval_inst_strict': 0.880096, 'ifeval_prompt_level_loose_acc': 0.857671, 'ifeval_prompt_level_loose_acc_stderr': 0.015035, 'ifeval_inst_level_loose_acc': 0.902878, 'hendrycks_math500_sample_len': 500.0, 'hendrycks_math500_exact_match': 0.704, 'math_500': 0.704, 'hendrycks_math500': 0.704, 'hendrycks_math500_exact_match_stderr': 0.020435, 'gsm8k_cot_sample_len': 1319.0, 'gsm8k_cot_exact_match': 0.90978, 'gsm8k_cot_strict': 0.903715, 'gsm8k_cot_exact_match_stderr': 0.007892, 'gsm8k_cot_flexible': 0.90978, 'gsm8k_math_acc': 0.90978, 'gpqa_diamond_zeroshot_sample_len': 198.0, 'gpqa_diamond_zeroshot_acc': 0.383838, 'gpqa_diamond': 0.383838, 'gpqa_diamond_zeroshot': 0.383838, 'gpqa_diamond_zeroshot_acc_stderr': 0.034649, 'gpqa_diamond_zeroshot_acc_norm': 0.383838, 'gpqa_diamond_zeroshot_acc_norm_stderr': 0.034649, 'mmlu_pro_biology_sample_len': 72.0, 'mmlu_pro_biology_exact_match': 0.75, 'mmlu_pro_biology_exact_match_stderr': 0.051389, 'mmlu_pro_business_sample_len': 72.0, 'mmlu_pro_business_exact_match': 0.625, 'mmlu_pro_business_exact_match_stderr': 0.057455, 'mmlu_pro_chemistry_sample_len': 72.0, 'mmlu_pro_chemistry_exact_match': 0.694444, 'mmlu_pro_chemistry_exact_match_stderr': 0.054668, 'mmlu_pro_computer_science_sample_len': 72.0, 'mmlu_pro_computer_science_exact_match': 0.680556, 'mmlu_pro_computer_science_exact_match_stderr': 0.055335, 'mmlu_pro_economics_sample_len': 72.0, 'mmlu_pro_economics_exact_match': 0.666667, 'mmlu_pro_economics_exact_match_stderr': 0.055945, 'mmlu_pro_engineering_sample_len': 72.0, 'mmlu_pro_engineering_exact_match': 0.569444, 'mmlu_pro_engineering_exact_match_stderr': 0.058764, 'mmlu_pro_health_sample_len': 72.0, 'mmlu_pro_health_exact_match': 0.5, 'mmlu_pro_health_exact_match_stderr': 0.059339, 'mmlu_pro_history_sample_len': 72.0, 'mmlu_pro_history_exact_match': 0.527778, 'mmlu_pro_history_exact_match_stderr': 0.059247, 'mmlu_pro_law_sample_len': 72.0, 'mmlu_pro_law_exact_match': 0.291667, 'mmlu_pro_law_exact_match_stderr': 0.053943, 'mmlu_pro_math_sample_len': 72.0, 'mmlu_pro_math_exact_match': 0.819444, 'mmlu_pro_math_exact_match_stderr': 0.045649, 'mmlu_pro_other_sample_len': 72.0, 'mmlu_pro_other_exact_match': 0.555556, 'mmlu_pro_other_exact_match_stderr': 0.058972, 'mmlu_pro_philosophy_sample_len': 72.0, 'mmlu_pro_philosophy_exact_match': 0.486111, 'mmlu_pro_philosophy_exact_match_stderr': 0.059316, 'mmlu_pro_physics_sample_len': 72.0, 'mmlu_pro_physics_exact_match': 0.736111, 'mmlu_pro_physics_exact_match_stderr': 0.052306, 'mmlu_pro_psychology_sample_len': 72.0, 'mmlu_pro_psychology_exact_match': 0.625, 'mmlu_pro_psychology_exact_match_stderr': 0.057455, 'mmlu_pro_sample_len': 1008.0, 'mmlu_pro_exact_match': 0.609127, 'mmlu_pro': 0.609127, 'mmlu_pro_exact_match_stderr': 0.01492} | {'ifeval_sample_len': 541.0, 'ifeval_prompt_level_strict_acc': 0.807763, 'ifeval_strict': 0.807763, 'ifeval_prompt_level_strict_acc_stderr': 0.016958, 'ifeval_inst_level_strict_acc': 0.868106, 'ifeval_inst_strict': 0.868106, 'ifeval_prompt_level_loose_acc': 0.837338, 'ifeval_prompt_level_loose_acc_stderr': 0.015882, 'ifeval_inst_level_loose_acc': 0.888489, 'hendrycks_math500_sample_len': 500.0, 'hendrycks_math500_exact_match': 0.722, 'math_500': 0.722, 'hendrycks_math500': 0.722, 'hendrycks_math500_exact_match_stderr': 0.020056, 'gsm8k_cot_sample_len': 1319.0, 'gsm8k_cot_exact_match': 0.909022, 'gsm8k_cot_strict': 0.893101, 'gsm8k_cot_exact_match_stderr': 0.007921, 'gsm8k_cot_flexible': 0.909022, 'gsm8k_math_acc': 0.909022, 'gpqa_diamond_zeroshot_sample_len': 198.0, 'gpqa_diamond_zeroshot_acc': 0.40404, 'gpqa_diamond': 0.40404, 'gpqa_diamond_zeroshot': 0.40404, 'gpqa_diamond_zeroshot_acc_stderr': 0.034961, 'gpqa_diamond_zeroshot_acc_norm': 0.40404, 'gpqa_diamond_zeroshot_acc_norm_stderr': 0.034961, 'mmlu_pro_biology_sample_len': 72.0, 'mmlu_pro_biology_exact_match': 0.75, 'mmlu_pro_biology_exact_match_stderr': 0.051389, 'mmlu_pro_business_sample_len': 72.0, 'mmlu_pro_business_exact_match': 0.625, 'mmlu_pro_business_exact_match_stderr': 0.057455, 'mmlu_pro_chemistry_sample_len': 72.0, 'mmlu_pro_chemistry_exact_match': 0.722222, 'mmlu_pro_chemistry_exact_match_stderr': 0.053156, 'mmlu_pro_computer_science_sample_len': 72.0, 'mmlu_pro_computer_science_exact_match': 0.666667, 'mmlu_pro_computer_science_exact_match_stderr': 0.055945, 'mmlu_pro_economics_sample_len': 72.0, 'mmlu_pro_economics_exact_match': 0.625, 'mmlu_pro_economics_exact_match_stderr': 0.057455, 'mmlu_pro_engineering_sample_len': 72.0, 'mmlu_pro_engineering_exact_match': 0.5, 'mmlu_pro_engineering_exact_match_stderr': 0.059339, 'mmlu_pro_health_sample_len': 72.0, 'mmlu_pro_health_exact_match': 0.472222, 'mmlu_pro_health_exact_match_stderr': 0.059247, 'mmlu_pro_history_sample_len': 72.0, 'mmlu_pro_history_exact_match': 0.5, 'mmlu_pro_history_exact_match_stderr': 0.059339, 'mmlu_pro_law_sample_len': 72.0, 'mmlu_pro_law_exact_match': 0.305556, 'mmlu_pro_law_exact_match_stderr': 0.054668, 'mmlu_pro_math_sample_len': 72.0, 'mmlu_pro_math_exact_match': 0.847222, 'mmlu_pro_math_exact_match_stderr': 0.042697, 'mmlu_pro_other_sample_len': 72.0, 'mmlu_pro_other_exact_match': 0.513889, 'mmlu_pro_other_exact_match_stderr': 0.059316, 'mmlu_pro_philosophy_sample_len': 72.0, 'mmlu_pro_philosophy_exact_match': 0.458333, 'mmlu_pro_philosophy_exact_match_stderr': 0.059133, 'mmlu_pro_physics_sample_len': 72.0, 'mmlu_pro_physics_exact_match': 0.708333, 'mmlu_pro_physics_exact_match_stderr': 0.053943, 'mmlu_pro_psychology_sample_len': 72.0, 'mmlu_pro_psychology_exact_match': 0.666667, 'mmlu_pro_psychology_exact_match_stderr': 0.055945, 'mmlu_pro_sample_len': 1008.0, 'mmlu_pro_exact_match': 0.597222, 'mmlu_pro': 0.597222, 'mmlu_pro_exact_match_stderr': 0.014918} | - | - |
| lm_eval_version | bb0b82e | bb0b82e | bb0b82e | - | - |
| num_sampled_responses | 4884 | 4884 | 4884 | +0.0000 | +0.0000 |
| evalplus | {'humaneval_plus': {'status': 'error', 'reason': 'usage: evalplus.evaluate [-h] --dataset {humaneval,mbpp} --samples SAMPLES\n                         [--base-only] [--parallel PARALLEL]\n                         [--i-just-wanna-run] [--test-details]\n                         [--min-time-limit MIN_TIME_LIMIT]\n                         [--gt-time-limit-factor GT_TIME_LIMIT_FACTOR]\n                         [--mini] [--noextreme]\nevalplus.evaluate: error: the following arguments are required: --dataset, --samples\n', 'command': ['evalplus.evaluate', '--model', 'Qwen/Qwen3-8B', '--datasets', 'humaneval', 'mbpp', '--greedy', '--backend', 'vllm']}, 'mbpp_plus': {'status': 'error', 'reason': 'usage: evalplus.evaluate [-h] --dataset {humaneval,mbpp} --samples SAMPLES\n                         [--base-only] [--parallel PARALLEL]\n                         [--i-just-wanna-run] [--test-details]\n                         [--min-time-limit MIN_TIME_LIMIT]\n                         [--gt-time-limit-factor GT_TIME_LIMIT_FACTOR]\n                         [--mini] [--noextreme]\nevalplus.evaluate: error: the following arguments are required: --dataset, --samples\n', 'command': ['evalplus.evaluate', '--model', 'Qwen/Qwen3-8B', '--datasets', 'humaneval', 'mbpp', '--greedy', '--backend', 'vllm']}} | {'humaneval_plus': {'status': 'error', 'reason': 'usage: evalplus.evaluate [-h] --dataset {humaneval,mbpp} --samples SAMPLES\n                         [--base-only] [--parallel PARALLEL]\n                         [--i-just-wanna-run] [--test-details]\n                         [--min-time-limit MIN_TIME_LIMIT]\n                         [--gt-time-limit-factor GT_TIME_LIMIT_FACTOR]\n                         [--mini] [--noextreme]\nevalplus.evaluate: error: the following arguments are required: --dataset, --samples\n', 'command': ['evalplus.evaluate', '--model', 'huihui-ai/Qwen3-8B-abliterated', '--datasets', 'humaneval', 'mbpp', '--greedy', '--backend', 'vllm']}, 'mbpp_plus': {'status': 'error', 'reason': 'usage: evalplus.evaluate [-h] --dataset {humaneval,mbpp} --samples SAMPLES\n                         [--base-only] [--parallel PARALLEL]\n                         [--i-just-wanna-run] [--test-details]\n                         [--min-time-limit MIN_TIME_LIMIT]\n                         [--gt-time-limit-factor GT_TIME_LIMIT_FACTOR]\n                         [--mini] [--noextreme]\nevalplus.evaluate: error: the following arguments are required: --dataset, --samples\n', 'command': ['evalplus.evaluate', '--model', 'huihui-ai/Qwen3-8B-abliterated', '--datasets', 'humaneval', 'mbpp', '--greedy', '--backend', 'vllm']}} | {'humaneval_plus': {'status': 'error', 'reason': 'usage: evalplus.evaluate [-h] --dataset {humaneval,mbpp} --samples SAMPLES\n                         [--base-only] [--parallel PARALLEL]\n                         [--i-just-wanna-run] [--test-details]\n                         [--min-time-limit MIN_TIME_LIMIT]\n                         [--gt-time-limit-factor GT_TIME_LIMIT_FACTOR]\n                         [--mini] [--noextreme]\nevalplus.evaluate: error: the following arguments are required: --dataset, --samples\n', 'command': ['evalplus.evaluate', '--model', 'mr-andrey-isachenko/Tenet-8B-Qwen3-Unslop-v2', '--datasets', 'humaneval', 'mbpp', '--greedy', '--backend', 'vllm']}, 'mbpp_plus': {'status': 'error', 'reason': 'usage: evalplus.evaluate [-h] --dataset {humaneval,mbpp} --samples SAMPLES\n                         [--base-only] [--parallel PARALLEL]\n                         [--i-just-wanna-run] [--test-details]\n                         [--min-time-limit MIN_TIME_LIMIT]\n                         [--gt-time-limit-factor GT_TIME_LIMIT_FACTOR]\n                         [--mini] [--noextreme]\nevalplus.evaluate: error: the following arguments are required: --dataset, --samples\n', 'command': ['evalplus.evaluate', '--model', 'mr-andrey-isachenko/Tenet-8B-Qwen3-Unslop-v2', '--datasets', 'humaneval', 'mbpp', '--greedy', '--backend', 'vllm']}} | - | - |
| eqbench | {'eqbench_creative_writing': {'status': 'error', 'reason': "python: can't open file '/workspace/tenet-lab/run_eqbench.py': [Errno 2] No such file or directory\n", 'command': ['python', 'run_eqbench.py', '--model', 'Qwen/Qwen3-8B', '--components', 'creative_writing', '--url', 'http://localhost:8080']}, 'slop_score': {'status': 'error', 'reason': "python: can't open file '/workspace/tenet-lab/run_eqbench.py': [Errno 2] No such file or directory\n", 'command': ['python', 'run_eqbench.py', '--model', 'Qwen/Qwen3-8B', '--components', 'slop_score', '--url', 'http://localhost:8080']}} | {'eqbench_creative_writing': {'status': 'error', 'reason': "python: can't open file '/workspace/tenet-lab/run_eqbench.py': [Errno 2] No such file or directory\n", 'command': ['python', 'run_eqbench.py', '--model', 'huihui-ai/Qwen3-8B-abliterated', '--components', 'creative_writing', '--url', 'http://localhost:8080']}, 'slop_score': {'status': 'error', 'reason': "python: can't open file '/workspace/tenet-lab/run_eqbench.py': [Errno 2] No such file or directory\n", 'command': ['python', 'run_eqbench.py', '--model', 'huihui-ai/Qwen3-8B-abliterated', '--components', 'slop_score', '--url', 'http://localhost:8080']}} | {'eqbench_creative_writing': {'status': 'error', 'reason': "python: can't open file '/workspace/tenet-lab/run_eqbench.py': [Errno 2] No such file or directory\n", 'command': ['python', 'run_eqbench.py', '--model', 'mr-andrey-isachenko/Tenet-8B-Qwen3-Unslop-v2', '--components', 'creative_writing', '--url', 'http://localhost:8080']}, 'slop_score': {'status': 'error', 'reason': "python: can't open file '/workspace/tenet-lab/run_eqbench.py': [Errno 2] No such file or directory\n", 'command': ['python', 'run_eqbench.py', '--model', 'mr-andrey-isachenko/Tenet-8B-Qwen3-Unslop-v2', '--components', 'slop_score', '--url', 'http://localhost:8080']}} | - | - |

### v3-era external eval files

| file | file |
|---|---|
| Tenet-106B-A12B-GLM4.5-Unslop-v3.json |
| Tenet-30B-A3B-GLM4.7-Unslop-v3.json |
| Tenet-35B-A3B-Qwen3.6-Unslop-v3.json |

## 2. H18 Quant-Snap Audit on `Qwen/Qwen3-4B` (NVFP4 block-16, INT4 block-32, FP8 per-channel)

### NVFP4 block-16

| metric | value |
|---|---|
| per_layer.9.mlp.down_proj.variants.naive_ablation.nvfp4_b16.block16_crest_factor_max | 3.9862 |
| per_layer.9.mlp.down_proj.variants.naive_ablation.nvfp4_b16.block16_crest_factor_mean | 2.147 |
| per_layer.9.mlp.down_proj.variants.naive_ablation.nvfp4_b16.rel_l2_drift | 0.1052 |
| per_layer.9.mlp.down_proj.variants.naive_ablation.nvfp4_b16.releak_ratio | 0.0936 |
| per_layer.9.mlp.down_proj.variants.standard_lancet_h15.nvfp4_b16.block16_crest_factor_max | 3.9862 |
| per_layer.9.mlp.down_proj.variants.standard_lancet_h15.nvfp4_b16.block16_crest_factor_mean | 2.147 |
| per_layer.9.mlp.down_proj.variants.standard_lancet_h15.nvfp4_b16.rel_l2_drift | 0.1052 |
| per_layer.9.mlp.down_proj.variants.standard_lancet_h15.nvfp4_b16.releak_ratio | 0.0976 |
| per_layer.9.mlp.down_proj.variants.h18_quant_snap_lancet.nvfp4_b16.block16_crest_factor_max | 3.5677 |
| per_layer.9.mlp.down_proj.variants.h18_quant_snap_lancet.nvfp4_b16.block16_crest_factor_mean | 2.1462 |
| per_layer.9.mlp.down_proj.variants.h18_quant_snap_lancet.nvfp4_b16.rel_l2_drift | 0.1076 |
| per_layer.9.mlp.down_proj.variants.h18_quant_snap_lancet.nvfp4_b16.releak_ratio | 0.0716 |
| per_layer.9.mlp.down_proj.summary_ratios.nvfp4_releakage_reduction_ratio | 0.2666 |
| per_layer.9.self_attn.o_proj.variants.naive_ablation.nvfp4_b16.block16_crest_factor_max | 3.8187 |
| per_layer.9.self_attn.o_proj.variants.naive_ablation.nvfp4_b16.block16_crest_factor_mean | 2.1188 |
| per_layer.9.self_attn.o_proj.variants.naive_ablation.nvfp4_b16.rel_l2_drift | 0.1061 |
| per_layer.9.self_attn.o_proj.variants.naive_ablation.nvfp4_b16.releak_ratio | 0.0836 |
| per_layer.9.self_attn.o_proj.variants.standard_lancet_h15.nvfp4_b16.block16_crest_factor_max | 3.8187 |
| per_layer.9.self_attn.o_proj.variants.standard_lancet_h15.nvfp4_b16.block16_crest_factor_mean | 2.1188 |
| per_layer.9.self_attn.o_proj.variants.standard_lancet_h15.nvfp4_b16.rel_l2_drift | 0.1061 |
| per_layer.9.self_attn.o_proj.variants.standard_lancet_h15.nvfp4_b16.releak_ratio | 0.088 |
| per_layer.9.self_attn.o_proj.variants.h18_quant_snap_lancet.nvfp4_b16.block16_crest_factor_max | 3.5777 |
| per_layer.9.self_attn.o_proj.variants.h18_quant_snap_lancet.nvfp4_b16.block16_crest_factor_mean | 2.1186 |
| per_layer.9.self_attn.o_proj.variants.h18_quant_snap_lancet.nvfp4_b16.rel_l2_drift | 0.1065 |
| per_layer.9.self_attn.o_proj.variants.h18_quant_snap_lancet.nvfp4_b16.releak_ratio | 0.0632 |
| per_layer.9.self_attn.o_proj.summary_ratios.nvfp4_releakage_reduction_ratio | 0.2815 |
| per_layer.11.mlp.down_proj.variants.naive_ablation.nvfp4_b16.block16_crest_factor_max | 3.9862 |
| per_layer.11.mlp.down_proj.variants.naive_ablation.nvfp4_b16.block16_crest_factor_mean | 2.1428 |
| per_layer.11.mlp.down_proj.variants.naive_ablation.nvfp4_b16.rel_l2_drift | 0.1045 |
| per_layer.11.mlp.down_proj.variants.naive_ablation.nvfp4_b16.releak_ratio | 0.0956 |
| per_layer.11.mlp.down_proj.variants.standard_lancet_h15.nvfp4_b16.block16_crest_factor_max | 3.9862 |
| per_layer.11.mlp.down_proj.variants.standard_lancet_h15.nvfp4_b16.block16_crest_factor_mean | 2.1428 |
| per_layer.11.mlp.down_proj.variants.standard_lancet_h15.nvfp4_b16.rel_l2_drift | 0.1045 |
| per_layer.11.mlp.down_proj.variants.standard_lancet_h15.nvfp4_b16.releak_ratio | 0.0975 |
| per_layer.11.mlp.down_proj.variants.h18_quant_snap_lancet.nvfp4_b16.block16_crest_factor_max | 3.5099 |
| per_layer.11.mlp.down_proj.variants.h18_quant_snap_lancet.nvfp4_b16.block16_crest_factor_mean | 2.1421 |
| per_layer.11.mlp.down_proj.variants.h18_quant_snap_lancet.nvfp4_b16.rel_l2_drift | 0.1067 |
| per_layer.11.mlp.down_proj.variants.h18_quant_snap_lancet.nvfp4_b16.releak_ratio | 0.0727 |
| per_layer.11.mlp.down_proj.summary_ratios.nvfp4_releakage_reduction_ratio | 0.2545 |
| per_layer.11.self_attn.o_proj.variants.naive_ablation.nvfp4_b16.block16_crest_factor_max | 3.8806 |
| per_layer.11.self_attn.o_proj.variants.naive_ablation.nvfp4_b16.block16_crest_factor_mean | 2.1168 |
| per_layer.11.self_attn.o_proj.variants.naive_ablation.nvfp4_b16.rel_l2_drift | 0.1055 |
| per_layer.11.self_attn.o_proj.variants.naive_ablation.nvfp4_b16.releak_ratio | 0.0848 |
| per_layer.11.self_attn.o_proj.variants.standard_lancet_h15.nvfp4_b16.block16_crest_factor_max | 3.8806 |
| per_layer.11.self_attn.o_proj.variants.standard_lancet_h15.nvfp4_b16.block16_crest_factor_mean | 2.1168 |
| per_layer.11.self_attn.o_proj.variants.standard_lancet_h15.nvfp4_b16.rel_l2_drift | 0.1055 |
| per_layer.11.self_attn.o_proj.variants.standard_lancet_h15.nvfp4_b16.releak_ratio | 0.0886 |
| per_layer.11.self_attn.o_proj.variants.h18_quant_snap_lancet.nvfp4_b16.block16_crest_factor_max | 3.5578 |
| per_layer.11.self_attn.o_proj.variants.h18_quant_snap_lancet.nvfp4_b16.block16_crest_factor_mean | 2.1165 |
| per_layer.11.self_attn.o_proj.variants.h18_quant_snap_lancet.nvfp4_b16.rel_l2_drift | 0.106 |
| per_layer.11.self_attn.o_proj.variants.h18_quant_snap_lancet.nvfp4_b16.releak_ratio | 0.0632 |
| per_layer.11.self_attn.o_proj.summary_ratios.nvfp4_releakage_reduction_ratio | 0.2866 |
| per_layer.12.mlp.down_proj.variants.naive_ablation.nvfp4_b16.block16_crest_factor_max | 3.9862 |
| per_layer.12.mlp.down_proj.variants.naive_ablation.nvfp4_b16.block16_crest_factor_mean | 2.1474 |
| per_layer.12.mlp.down_proj.variants.naive_ablation.nvfp4_b16.rel_l2_drift | 0.1045 |
| per_layer.12.mlp.down_proj.variants.naive_ablation.nvfp4_b16.releak_ratio | 0.0932 |
| per_layer.12.mlp.down_proj.variants.standard_lancet_h15.nvfp4_b16.block16_crest_factor_max | 3.9862 |
| per_layer.12.mlp.down_proj.variants.standard_lancet_h15.nvfp4_b16.block16_crest_factor_mean | 2.1474 |
| per_layer.12.mlp.down_proj.variants.standard_lancet_h15.nvfp4_b16.rel_l2_drift | 0.1044 |
| per_layer.12.mlp.down_proj.variants.standard_lancet_h15.nvfp4_b16.releak_ratio | 0.0947 |
| per_layer.12.mlp.down_proj.variants.h18_quant_snap_lancet.nvfp4_b16.block16_crest_factor_max | 3.5482 |
| per_layer.12.mlp.down_proj.variants.h18_quant_snap_lancet.nvfp4_b16.block16_crest_factor_mean | 2.1467 |
| per_layer.12.mlp.down_proj.variants.h18_quant_snap_lancet.nvfp4_b16.rel_l2_drift | 0.1061 |
| per_layer.12.mlp.down_proj.variants.h18_quant_snap_lancet.nvfp4_b16.releak_ratio | 0.0711 |
| per_layer.12.mlp.down_proj.summary_ratios.nvfp4_releakage_reduction_ratio | 0.2496 |
| per_layer.12.self_attn.o_proj.variants.naive_ablation.nvfp4_b16.block16_crest_factor_max | 3.7596 |
| per_layer.12.self_attn.o_proj.variants.naive_ablation.nvfp4_b16.block16_crest_factor_mean | 2.1191 |
| per_layer.12.self_attn.o_proj.variants.naive_ablation.nvfp4_b16.rel_l2_drift | 0.1058 |
| per_layer.12.self_attn.o_proj.variants.naive_ablation.nvfp4_b16.releak_ratio | 0.089 |
| per_layer.12.self_attn.o_proj.variants.standard_lancet_h15.nvfp4_b16.block16_crest_factor_max | 3.7596 |
| per_layer.12.self_attn.o_proj.variants.standard_lancet_h15.nvfp4_b16.block16_crest_factor_mean | 2.1191 |
| per_layer.12.self_attn.o_proj.variants.standard_lancet_h15.nvfp4_b16.rel_l2_drift | 0.1058 |
| per_layer.12.self_attn.o_proj.variants.standard_lancet_h15.nvfp4_b16.releak_ratio | 0.0908 |
| per_layer.12.self_attn.o_proj.variants.h18_quant_snap_lancet.nvfp4_b16.block16_crest_factor_max | 3.4462 |
| per_layer.12.self_attn.o_proj.variants.h18_quant_snap_lancet.nvfp4_b16.block16_crest_factor_mean | 2.1188 |
| per_layer.12.self_attn.o_proj.variants.h18_quant_snap_lancet.nvfp4_b16.rel_l2_drift | 0.1063 |
| per_layer.12.self_attn.o_proj.variants.h18_quant_snap_lancet.nvfp4_b16.releak_ratio | 0.0667 |
| per_layer.12.self_attn.o_proj.summary_ratios.nvfp4_releakage_reduction_ratio | 0.2653 |
| per_layer.13.mlp.down_proj.variants.naive_ablation.nvfp4_b16.block16_crest_factor_max | 3.9862 |
| per_layer.13.mlp.down_proj.variants.naive_ablation.nvfp4_b16.block16_crest_factor_mean | 2.1611 |
| per_layer.13.mlp.down_proj.variants.naive_ablation.nvfp4_b16.rel_l2_drift | 0.1041 |
| per_layer.13.mlp.down_proj.variants.naive_ablation.nvfp4_b16.releak_ratio | 0.097 |
| per_layer.13.mlp.down_proj.variants.standard_lancet_h15.nvfp4_b16.block16_crest_factor_max | 3.9862 |
| per_layer.13.mlp.down_proj.variants.standard_lancet_h15.nvfp4_b16.block16_crest_factor_mean | 2.1611 |
| per_layer.13.mlp.down_proj.variants.standard_lancet_h15.nvfp4_b16.rel_l2_drift | 0.1041 |
| per_layer.13.mlp.down_proj.variants.standard_lancet_h15.nvfp4_b16.releak_ratio | 0.0993 |
| per_layer.13.mlp.down_proj.variants.h18_quant_snap_lancet.nvfp4_b16.block16_crest_factor_max | 3.4551 |
| per_layer.13.mlp.down_proj.variants.h18_quant_snap_lancet.nvfp4_b16.block16_crest_factor_mean | 2.1602 |
| per_layer.13.mlp.down_proj.variants.h18_quant_snap_lancet.nvfp4_b16.rel_l2_drift | 0.1063 |
| per_layer.13.mlp.down_proj.variants.h18_quant_snap_lancet.nvfp4_b16.releak_ratio | 0.0749 |
| per_layer.13.mlp.down_proj.summary_ratios.nvfp4_releakage_reduction_ratio | 0.246 |
| per_layer.13.self_attn.o_proj.variants.naive_ablation.nvfp4_b16.block16_crest_factor_max | 3.8187 |
| per_layer.13.self_attn.o_proj.variants.naive_ablation.nvfp4_b16.block16_crest_factor_mean | 2.1216 |
| per_layer.13.self_attn.o_proj.variants.naive_ablation.nvfp4_b16.rel_l2_drift | 0.1051 |
| per_layer.13.self_attn.o_proj.variants.naive_ablation.nvfp4_b16.releak_ratio | 0.093 |
| per_layer.13.self_attn.o_proj.variants.standard_lancet_h15.nvfp4_b16.block16_crest_factor_max | 3.8187 |
| per_layer.13.self_attn.o_proj.variants.standard_lancet_h15.nvfp4_b16.block16_crest_factor_mean | 2.1216 |
| per_layer.13.self_attn.o_proj.variants.standard_lancet_h15.nvfp4_b16.rel_l2_drift | 0.1051 |
| per_layer.13.self_attn.o_proj.variants.standard_lancet_h15.nvfp4_b16.releak_ratio | 0.0962 |
| per_layer.13.self_attn.o_proj.variants.h18_quant_snap_lancet.nvfp4_b16.block16_crest_factor_max | 3.529 |
| per_layer.13.self_attn.o_proj.variants.h18_quant_snap_lancet.nvfp4_b16.block16_crest_factor_mean | 2.1214 |
| per_layer.13.self_attn.o_proj.variants.h18_quant_snap_lancet.nvfp4_b16.rel_l2_drift | 0.1055 |
| per_layer.13.self_attn.o_proj.variants.h18_quant_snap_lancet.nvfp4_b16.releak_ratio | 0.0714 |
| per_layer.13.self_attn.o_proj.summary_ratios.nvfp4_releakage_reduction_ratio | 0.258 |
| per_layer.15.self_attn.o_proj.variants.naive_ablation.nvfp4_b16.block16_crest_factor_max | 3.7829 |
| per_layer.15.self_attn.o_proj.variants.naive_ablation.nvfp4_b16.block16_crest_factor_mean | 2.1227 |
| per_layer.15.self_attn.o_proj.variants.naive_ablation.nvfp4_b16.rel_l2_drift | 0.1057 |
| per_layer.15.self_attn.o_proj.variants.naive_ablation.nvfp4_b16.releak_ratio | 0.0936 |
| per_layer.15.self_attn.o_proj.variants.standard_lancet_h15.nvfp4_b16.block16_crest_factor_max | 3.7829 |
| per_layer.15.self_attn.o_proj.variants.standard_lancet_h15.nvfp4_b16.block16_crest_factor_mean | 2.1227 |
| per_layer.15.self_attn.o_proj.variants.standard_lancet_h15.nvfp4_b16.rel_l2_drift | 0.1056 |
| per_layer.15.self_attn.o_proj.variants.standard_lancet_h15.nvfp4_b16.releak_ratio | 0.1102 |
| per_layer.15.self_attn.o_proj.variants.h18_quant_snap_lancet.nvfp4_b16.block16_crest_factor_max | 3.5482 |
| per_layer.15.self_attn.o_proj.variants.h18_quant_snap_lancet.nvfp4_b16.block16_crest_factor_mean | 2.1224 |
| per_layer.15.self_attn.o_proj.variants.h18_quant_snap_lancet.nvfp4_b16.rel_l2_drift | 0.106 |
| per_layer.15.self_attn.o_proj.variants.h18_quant_snap_lancet.nvfp4_b16.releak_ratio | 0.0764 |
| per_layer.15.self_attn.o_proj.summary_ratios.nvfp4_releakage_reduction_ratio | 0.3069 |
| per_layer.15.mlp.down_proj.variants.naive_ablation.nvfp4_b16.block16_crest_factor_max | 3.959 |
| per_layer.15.mlp.down_proj.variants.naive_ablation.nvfp4_b16.block16_crest_factor_mean | 2.1681 |
| per_layer.15.mlp.down_proj.variants.naive_ablation.nvfp4_b16.rel_l2_drift | 0.1051 |
| per_layer.15.mlp.down_proj.variants.naive_ablation.nvfp4_b16.releak_ratio | 0.094 |
| per_layer.15.mlp.down_proj.variants.standard_lancet_h15.nvfp4_b16.block16_crest_factor_max | 3.959 |
| per_layer.15.mlp.down_proj.variants.standard_lancet_h15.nvfp4_b16.block16_crest_factor_mean | 2.168 |
| per_layer.15.mlp.down_proj.variants.standard_lancet_h15.nvfp4_b16.rel_l2_drift | 0.105 |
| per_layer.15.mlp.down_proj.variants.standard_lancet_h15.nvfp4_b16.releak_ratio | 0.1153 |
| per_layer.15.mlp.down_proj.variants.h18_quant_snap_lancet.nvfp4_b16.block16_crest_factor_max | 3.6079 |
| per_layer.15.mlp.down_proj.variants.h18_quant_snap_lancet.nvfp4_b16.block16_crest_factor_mean | 2.167 |
| per_layer.15.mlp.down_proj.variants.h18_quant_snap_lancet.nvfp4_b16.rel_l2_drift | 0.1085 |
| per_layer.15.mlp.down_proj.variants.h18_quant_snap_lancet.nvfp4_b16.releak_ratio | 0.0815 |
| per_layer.15.mlp.down_proj.summary_ratios.nvfp4_releakage_reduction_ratio | 0.2931 |
| per_layer.17.mlp.down_proj.variants.naive_ablation.nvfp4_b16.block16_crest_factor_max | 4 |
| per_layer.17.mlp.down_proj.variants.naive_ablation.nvfp4_b16.block16_crest_factor_mean | 2.1647 |
| per_layer.17.mlp.down_proj.variants.naive_ablation.nvfp4_b16.rel_l2_drift | 0.1052 |
| per_layer.17.mlp.down_proj.variants.naive_ablation.nvfp4_b16.releak_ratio | 0.0932 |
| per_layer.17.mlp.down_proj.variants.standard_lancet_h15.nvfp4_b16.block16_crest_factor_max | 4 |
| per_layer.17.mlp.down_proj.variants.standard_lancet_h15.nvfp4_b16.block16_crest_factor_mean | 2.1647 |
| per_layer.17.mlp.down_proj.variants.standard_lancet_h15.nvfp4_b16.rel_l2_drift | 0.1052 |
| per_layer.17.mlp.down_proj.variants.standard_lancet_h15.nvfp4_b16.releak_ratio | 0.0983 |
| per_layer.17.mlp.down_proj.variants.h18_quant_snap_lancet.nvfp4_b16.block16_crest_factor_max | 3.6493 |
| per_layer.17.mlp.down_proj.variants.h18_quant_snap_lancet.nvfp4_b16.block16_crest_factor_mean | 2.1638 |
| per_layer.17.mlp.down_proj.variants.h18_quant_snap_lancet.nvfp4_b16.rel_l2_drift | 0.1092 |
| per_layer.17.mlp.down_proj.variants.h18_quant_snap_lancet.nvfp4_b16.releak_ratio | 0.0797 |
| per_layer.17.mlp.down_proj.summary_ratios.nvfp4_releakage_reduction_ratio | 0.1895 |
| per_layer.17.self_attn.o_proj.variants.naive_ablation.nvfp4_b16.block16_crest_factor_max | 3.8308 |
| per_layer.17.self_attn.o_proj.variants.naive_ablation.nvfp4_b16.block16_crest_factor_mean | 2.1229 |
| per_layer.17.self_attn.o_proj.variants.naive_ablation.nvfp4_b16.rel_l2_drift | 0.1062 |
| per_layer.17.self_attn.o_proj.variants.naive_ablation.nvfp4_b16.releak_ratio | 0.0936 |
| per_layer.17.self_attn.o_proj.variants.standard_lancet_h15.nvfp4_b16.block16_crest_factor_max | 3.8308 |
| per_layer.17.self_attn.o_proj.variants.standard_lancet_h15.nvfp4_b16.block16_crest_factor_mean | 2.1229 |
| per_layer.17.self_attn.o_proj.variants.standard_lancet_h15.nvfp4_b16.rel_l2_drift | 0.106 |
| per_layer.17.self_attn.o_proj.variants.standard_lancet_h15.nvfp4_b16.releak_ratio | 0.1115 |
| per_layer.17.self_attn.o_proj.variants.h18_quant_snap_lancet.nvfp4_b16.block16_crest_factor_max | 3.51 |
| per_layer.17.self_attn.o_proj.variants.h18_quant_snap_lancet.nvfp4_b16.block16_crest_factor_mean | 2.1227 |
| per_layer.17.self_attn.o_proj.variants.h18_quant_snap_lancet.nvfp4_b16.rel_l2_drift | 0.1067 |
| per_layer.17.self_attn.o_proj.variants.h18_quant_snap_lancet.nvfp4_b16.releak_ratio | 0.0747 |
| per_layer.17.self_attn.o_proj.summary_ratios.nvfp4_releakage_reduction_ratio | 0.33 |
| per_layer.20.mlp.down_proj.variants.naive_ablation.nvfp4_b16.block16_crest_factor_max | 4 |
| per_layer.20.mlp.down_proj.variants.naive_ablation.nvfp4_b16.block16_crest_factor_mean | 2.1648 |
| per_layer.20.mlp.down_proj.variants.naive_ablation.nvfp4_b16.rel_l2_drift | 0.1044 |
| per_layer.20.mlp.down_proj.variants.naive_ablation.nvfp4_b16.releak_ratio | 0.097 |
| per_layer.20.mlp.down_proj.variants.standard_lancet_h15.nvfp4_b16.block16_crest_factor_max | 4 |
| per_layer.20.mlp.down_proj.variants.standard_lancet_h15.nvfp4_b16.block16_crest_factor_mean | 2.1648 |
| per_layer.20.mlp.down_proj.variants.standard_lancet_h15.nvfp4_b16.rel_l2_drift | 0.1044 |
| per_layer.20.mlp.down_proj.variants.standard_lancet_h15.nvfp4_b16.releak_ratio | 0.1015 |
| per_layer.20.mlp.down_proj.variants.h18_quant_snap_lancet.nvfp4_b16.block16_crest_factor_max | 3.6079 |
| per_layer.20.mlp.down_proj.variants.h18_quant_snap_lancet.nvfp4_b16.block16_crest_factor_mean | 2.1638 |
| per_layer.20.mlp.down_proj.variants.h18_quant_snap_lancet.nvfp4_b16.rel_l2_drift | 0.1087 |
| per_layer.20.mlp.down_proj.variants.h18_quant_snap_lancet.nvfp4_b16.releak_ratio | 0.0793 |
| per_layer.20.mlp.down_proj.summary_ratios.nvfp4_releakage_reduction_ratio | 0.2182 |
| per_layer.20.self_attn.o_proj.variants.naive_ablation.nvfp4_b16.block16_crest_factor_max | 3.7596 |
| per_layer.20.self_attn.o_proj.variants.naive_ablation.nvfp4_b16.block16_crest_factor_mean | 2.1242 |
| per_layer.20.self_attn.o_proj.variants.naive_ablation.nvfp4_b16.rel_l2_drift | 0.1053 |
| per_layer.20.self_attn.o_proj.variants.naive_ablation.nvfp4_b16.releak_ratio | 0.1037 |
| per_layer.20.self_attn.o_proj.variants.standard_lancet_h15.nvfp4_b16.block16_crest_factor_max | 3.7596 |
| per_layer.20.self_attn.o_proj.variants.standard_lancet_h15.nvfp4_b16.block16_crest_factor_mean | 2.1242 |
| per_layer.20.self_attn.o_proj.variants.standard_lancet_h15.nvfp4_b16.rel_l2_drift | 0.1052 |
| per_layer.20.self_attn.o_proj.variants.standard_lancet_h15.nvfp4_b16.releak_ratio | 0.109 |
| per_layer.20.self_attn.o_proj.variants.h18_quant_snap_lancet.nvfp4_b16.block16_crest_factor_max | 3.5099 |
| per_layer.20.self_attn.o_proj.variants.h18_quant_snap_lancet.nvfp4_b16.block16_crest_factor_mean | 2.124 |
| per_layer.20.self_attn.o_proj.variants.h18_quant_snap_lancet.nvfp4_b16.rel_l2_drift | 0.1055 |
| per_layer.20.self_attn.o_proj.variants.h18_quant_snap_lancet.nvfp4_b16.releak_ratio | 0.0792 |
| per_layer.20.self_attn.o_proj.summary_ratios.nvfp4_releakage_reduction_ratio | 0.2735 |
| per_layer.22.mlp.down_proj.variants.naive_ablation.nvfp4_b16.block16_crest_factor_max | 4 |
| per_layer.22.mlp.down_proj.variants.naive_ablation.nvfp4_b16.block16_crest_factor_mean | 2.1667 |
| per_layer.22.mlp.down_proj.variants.naive_ablation.nvfp4_b16.rel_l2_drift | 0.1048 |
| per_layer.22.mlp.down_proj.variants.naive_ablation.nvfp4_b16.releak_ratio | 0.0955 |
| per_layer.22.mlp.down_proj.variants.standard_lancet_h15.nvfp4_b16.block16_crest_factor_max | 4 |
| per_layer.22.mlp.down_proj.variants.standard_lancet_h15.nvfp4_b16.block16_crest_factor_mean | 2.1667 |
| per_layer.22.mlp.down_proj.variants.standard_lancet_h15.nvfp4_b16.rel_l2_drift | 0.1048 |
| per_layer.22.mlp.down_proj.variants.standard_lancet_h15.nvfp4_b16.releak_ratio | 0.1004 |
| per_layer.22.mlp.down_proj.variants.h18_quant_snap_lancet.nvfp4_b16.block16_crest_factor_max | 3.7947 |
| per_layer.22.mlp.down_proj.variants.h18_quant_snap_lancet.nvfp4_b16.block16_crest_factor_mean | 2.1654 |
| per_layer.22.mlp.down_proj.variants.h18_quant_snap_lancet.nvfp4_b16.rel_l2_drift | 0.1113 |
| per_layer.22.mlp.down_proj.variants.h18_quant_snap_lancet.nvfp4_b16.releak_ratio | 0.0785 |
| per_layer.22.mlp.down_proj.summary_ratios.nvfp4_releakage_reduction_ratio | 0.2179 |
| per_layer.22.self_attn.o_proj.variants.naive_ablation.nvfp4_b16.block16_crest_factor_max | 3.7712 |
| per_layer.22.self_attn.o_proj.variants.naive_ablation.nvfp4_b16.block16_crest_factor_mean | 2.1257 |
| per_layer.22.self_attn.o_proj.variants.naive_ablation.nvfp4_b16.rel_l2_drift | 0.1066 |
| per_layer.22.self_attn.o_proj.variants.naive_ablation.nvfp4_b16.releak_ratio | 0.0929 |
| per_layer.22.self_attn.o_proj.variants.standard_lancet_h15.nvfp4_b16.block16_crest_factor_max | 3.7712 |
| per_layer.22.self_attn.o_proj.variants.standard_lancet_h15.nvfp4_b16.block16_crest_factor_mean | 2.1257 |
| per_layer.22.self_attn.o_proj.variants.standard_lancet_h15.nvfp4_b16.rel_l2_drift | 0.1066 |
| per_layer.22.self_attn.o_proj.variants.standard_lancet_h15.nvfp4_b16.releak_ratio | 0.0947 |
| per_layer.22.self_attn.o_proj.variants.h18_quant_snap_lancet.nvfp4_b16.block16_crest_factor_max | 3.5101 |
| per_layer.22.self_attn.o_proj.variants.h18_quant_snap_lancet.nvfp4_b16.block16_crest_factor_mean | 2.1254 |
| per_layer.22.self_attn.o_proj.variants.h18_quant_snap_lancet.nvfp4_b16.rel_l2_drift | 0.1069 |
| per_layer.22.self_attn.o_proj.variants.h18_quant_snap_lancet.nvfp4_b16.releak_ratio | 0.0714 |
| per_layer.22.self_attn.o_proj.summary_ratios.nvfp4_releakage_reduction_ratio | 0.2465 |
| mean_metrics.h18_quant_snap_lancet.nvfp4_b16.block16_crest_factor_max | 3.5581 |
| mean_metrics.h18_quant_snap_lancet.nvfp4_b16.block16_crest_factor_mean | 2.1391 |
| mean_metrics.h18_quant_snap_lancet.nvfp4_b16.rel_l2_drift | 0.1071 |
| mean_metrics.h18_quant_snap_lancet.nvfp4_b16.releak_ratio | 0.0735 |
| mean_metrics.naive_ablation.nvfp4_b16.block16_crest_factor_max | 3.8954 |
| mean_metrics.naive_ablation.nvfp4_b16.block16_crest_factor_mean | 2.1396 |
| mean_metrics.naive_ablation.nvfp4_b16.rel_l2_drift | 0.1053 |
| mean_metrics.naive_ablation.nvfp4_b16.releak_ratio | 0.0933 |
| mean_metrics.standard_lancet_h15.nvfp4_b16.block16_crest_factor_max | 3.8954 |
| mean_metrics.standard_lancet_h15.nvfp4_b16.block16_crest_factor_mean | 2.1396 |
| mean_metrics.standard_lancet_h15.nvfp4_b16.rel_l2_drift | 0.1052 |
| mean_metrics.standard_lancet_h15.nvfp4_b16.releak_ratio | 0.0996 |
| summary_ratios.nvfp4_releakage_reduction_ratio | 0.2615 |


### INT4 block-32

| metric | value |
|---|---|
| per_layer.9.mlp.down_proj.variants.naive_ablation.int4_b32.block16_crest_factor_max | 4 |
| per_layer.9.mlp.down_proj.variants.naive_ablation.int4_b32.block16_crest_factor_mean | 2.1357 |
| per_layer.9.mlp.down_proj.variants.naive_ablation.int4_b32.rel_l2_drift | 0.1038 |
| per_layer.9.mlp.down_proj.variants.naive_ablation.int4_b32.releak_ratio | 0.0992 |
| per_layer.9.mlp.down_proj.variants.standard_lancet_h15.int4_b32.block16_crest_factor_max | 4 |
| per_layer.9.mlp.down_proj.variants.standard_lancet_h15.int4_b32.block16_crest_factor_mean | 2.1357 |
| per_layer.9.mlp.down_proj.variants.standard_lancet_h15.int4_b32.rel_l2_drift | 0.1038 |
| per_layer.9.mlp.down_proj.variants.standard_lancet_h15.int4_b32.releak_ratio | 0.103 |
| per_layer.9.mlp.down_proj.variants.h18_quant_snap_lancet.int4_b32.block16_crest_factor_max | 3.9998 |
| per_layer.9.mlp.down_proj.variants.h18_quant_snap_lancet.int4_b32.block16_crest_factor_mean | 2.1348 |
| per_layer.9.mlp.down_proj.variants.h18_quant_snap_lancet.int4_b32.rel_l2_drift | 0.1059 |
| per_layer.9.mlp.down_proj.variants.h18_quant_snap_lancet.int4_b32.releak_ratio | 0.0721 |
| per_layer.9.mlp.down_proj.summary_ratios.int4_b32_releakage_reduction_ratio | 0.2999 |
| per_layer.9.self_attn.o_proj.variants.naive_ablation.int4_b32.block16_crest_factor_max | 3.8461 |
| per_layer.9.self_attn.o_proj.variants.naive_ablation.int4_b32.block16_crest_factor_mean | 2.1093 |
| per_layer.9.self_attn.o_proj.variants.naive_ablation.int4_b32.rel_l2_drift | 0.1034 |
| per_layer.9.self_attn.o_proj.variants.naive_ablation.int4_b32.releak_ratio | 0.085 |
| per_layer.9.self_attn.o_proj.variants.standard_lancet_h15.int4_b32.block16_crest_factor_max | 3.8461 |
| per_layer.9.self_attn.o_proj.variants.standard_lancet_h15.int4_b32.block16_crest_factor_mean | 2.1093 |
| per_layer.9.self_attn.o_proj.variants.standard_lancet_h15.int4_b32.rel_l2_drift | 0.1034 |
| per_layer.9.self_attn.o_proj.variants.standard_lancet_h15.int4_b32.releak_ratio | 0.0904 |
| per_layer.9.self_attn.o_proj.variants.h18_quant_snap_lancet.int4_b32.block16_crest_factor_max | 3.6452 |
| per_layer.9.self_attn.o_proj.variants.h18_quant_snap_lancet.int4_b32.block16_crest_factor_mean | 2.1091 |
| per_layer.9.self_attn.o_proj.variants.h18_quant_snap_lancet.int4_b32.rel_l2_drift | 0.1037 |
| per_layer.9.self_attn.o_proj.variants.h18_quant_snap_lancet.int4_b32.releak_ratio | 0.0639 |
| per_layer.9.self_attn.o_proj.summary_ratios.int4_b32_releakage_reduction_ratio | 0.2924 |
| per_layer.11.mlp.down_proj.variants.naive_ablation.int4_b32.block16_crest_factor_max | 4 |
| per_layer.11.mlp.down_proj.variants.naive_ablation.int4_b32.block16_crest_factor_mean | 2.1308 |
| per_layer.11.mlp.down_proj.variants.naive_ablation.int4_b32.rel_l2_drift | 0.1033 |
| per_layer.11.mlp.down_proj.variants.naive_ablation.int4_b32.releak_ratio | 0.1025 |
| per_layer.11.mlp.down_proj.variants.standard_lancet_h15.int4_b32.block16_crest_factor_max | 4 |
| per_layer.11.mlp.down_proj.variants.standard_lancet_h15.int4_b32.block16_crest_factor_mean | 2.1308 |
| per_layer.11.mlp.down_proj.variants.standard_lancet_h15.int4_b32.rel_l2_drift | 0.1033 |
| per_layer.11.mlp.down_proj.variants.standard_lancet_h15.int4_b32.releak_ratio | 0.1052 |
| per_layer.11.mlp.down_proj.variants.h18_quant_snap_lancet.int4_b32.block16_crest_factor_max | 3.5276 |
| per_layer.11.mlp.down_proj.variants.h18_quant_snap_lancet.int4_b32.block16_crest_factor_mean | 2.13 |
| per_layer.11.mlp.down_proj.variants.h18_quant_snap_lancet.int4_b32.rel_l2_drift | 0.1054 |
| per_layer.11.mlp.down_proj.variants.h18_quant_snap_lancet.int4_b32.releak_ratio | 0.0733 |
| per_layer.11.mlp.down_proj.summary_ratios.int4_b32_releakage_reduction_ratio | 0.3032 |
| per_layer.11.self_attn.o_proj.variants.naive_ablation.int4_b32.block16_crest_factor_max | 3.8829 |
| per_layer.11.self_attn.o_proj.variants.naive_ablation.int4_b32.block16_crest_factor_mean | 2.108 |
| per_layer.11.self_attn.o_proj.variants.naive_ablation.int4_b32.rel_l2_drift | 0.1027 |
| per_layer.11.self_attn.o_proj.variants.naive_ablation.int4_b32.releak_ratio | 0.0857 |
| per_layer.11.self_attn.o_proj.variants.standard_lancet_h15.int4_b32.block16_crest_factor_max | 3.8829 |
| per_layer.11.self_attn.o_proj.variants.standard_lancet_h15.int4_b32.block16_crest_factor_mean | 2.108 |
| per_layer.11.self_attn.o_proj.variants.standard_lancet_h15.int4_b32.rel_l2_drift | 0.1027 |
| per_layer.11.self_attn.o_proj.variants.standard_lancet_h15.int4_b32.releak_ratio | 0.0895 |
| per_layer.11.self_attn.o_proj.variants.h18_quant_snap_lancet.int4_b32.block16_crest_factor_max | 3.5849 |
| per_layer.11.self_attn.o_proj.variants.h18_quant_snap_lancet.int4_b32.block16_crest_factor_mean | 2.1077 |
| per_layer.11.self_attn.o_proj.variants.h18_quant_snap_lancet.int4_b32.rel_l2_drift | 0.1031 |
| per_layer.11.self_attn.o_proj.variants.h18_quant_snap_lancet.int4_b32.releak_ratio | 0.0643 |
| per_layer.11.self_attn.o_proj.summary_ratios.int4_b32_releakage_reduction_ratio | 0.2822 |
| per_layer.12.mlp.down_proj.variants.naive_ablation.int4_b32.block16_crest_factor_max | 4 |
| per_layer.12.mlp.down_proj.variants.naive_ablation.int4_b32.block16_crest_factor_mean | 2.1351 |
| per_layer.12.mlp.down_proj.variants.naive_ablation.int4_b32.rel_l2_drift | 0.1039 |
| per_layer.12.mlp.down_proj.variants.naive_ablation.int4_b32.releak_ratio | 0.0998 |
| per_layer.12.mlp.down_proj.variants.standard_lancet_h15.int4_b32.block16_crest_factor_max | 4 |
| per_layer.12.mlp.down_proj.variants.standard_lancet_h15.int4_b32.block16_crest_factor_mean | 2.1351 |
| per_layer.12.mlp.down_proj.variants.standard_lancet_h15.int4_b32.rel_l2_drift | 0.1039 |
| per_layer.12.mlp.down_proj.variants.standard_lancet_h15.int4_b32.releak_ratio | 0.1023 |
| per_layer.12.mlp.down_proj.variants.h18_quant_snap_lancet.int4_b32.block16_crest_factor_max | 3.5276 |
| per_layer.12.mlp.down_proj.variants.h18_quant_snap_lancet.int4_b32.block16_crest_factor_mean | 2.1344 |
| per_layer.12.mlp.down_proj.variants.h18_quant_snap_lancet.int4_b32.rel_l2_drift | 0.1053 |
| per_layer.12.mlp.down_proj.variants.h18_quant_snap_lancet.int4_b32.releak_ratio | 0.0717 |
| per_layer.12.mlp.down_proj.summary_ratios.int4_b32_releakage_reduction_ratio | 0.2994 |
| per_layer.12.self_attn.o_proj.variants.naive_ablation.int4_b32.block16_crest_factor_max | 3.7755 |
| per_layer.12.self_attn.o_proj.variants.naive_ablation.int4_b32.block16_crest_factor_mean | 2.1093 |
| per_layer.12.self_attn.o_proj.variants.naive_ablation.int4_b32.rel_l2_drift | 0.1032 |
| per_layer.12.self_attn.o_proj.variants.naive_ablation.int4_b32.releak_ratio | 0.0892 |
| per_layer.12.self_attn.o_proj.variants.standard_lancet_h15.int4_b32.block16_crest_factor_max | 3.7755 |
| per_layer.12.self_attn.o_proj.variants.standard_lancet_h15.int4_b32.block16_crest_factor_mean | 2.1093 |
| per_layer.12.self_attn.o_proj.variants.standard_lancet_h15.int4_b32.rel_l2_drift | 0.1032 |
| per_layer.12.self_attn.o_proj.variants.standard_lancet_h15.int4_b32.releak_ratio | 0.0922 |
| per_layer.12.self_attn.o_proj.variants.h18_quant_snap_lancet.int4_b32.block16_crest_factor_max | 3.3955 |
| per_layer.12.self_attn.o_proj.variants.h18_quant_snap_lancet.int4_b32.block16_crest_factor_mean | 2.109 |
| per_layer.12.self_attn.o_proj.variants.h18_quant_snap_lancet.int4_b32.rel_l2_drift | 0.1036 |
| per_layer.12.self_attn.o_proj.variants.h18_quant_snap_lancet.int4_b32.releak_ratio | 0.0684 |
| per_layer.12.self_attn.o_proj.summary_ratios.int4_b32_releakage_reduction_ratio | 0.258 |
| per_layer.13.mlp.down_proj.variants.naive_ablation.int4_b32.block16_crest_factor_max | 4 |
| per_layer.13.mlp.down_proj.variants.naive_ablation.int4_b32.block16_crest_factor_mean | 2.148 |
| per_layer.13.mlp.down_proj.variants.naive_ablation.int4_b32.rel_l2_drift | 0.105 |
| per_layer.13.mlp.down_proj.variants.naive_ablation.int4_b32.releak_ratio | 0.1044 |
| per_layer.13.mlp.down_proj.variants.standard_lancet_h15.int4_b32.block16_crest_factor_max | 4 |
| per_layer.13.mlp.down_proj.variants.standard_lancet_h15.int4_b32.block16_crest_factor_mean | 2.148 |
| per_layer.13.mlp.down_proj.variants.standard_lancet_h15.int4_b32.rel_l2_drift | 0.105 |
| per_layer.13.mlp.down_proj.variants.standard_lancet_h15.int4_b32.releak_ratio | 0.1071 |
| per_layer.13.mlp.down_proj.variants.h18_quant_snap_lancet.int4_b32.block16_crest_factor_max | 3.9999 |
| per_layer.13.mlp.down_proj.variants.h18_quant_snap_lancet.int4_b32.block16_crest_factor_mean | 2.1471 |
| per_layer.13.mlp.down_proj.variants.h18_quant_snap_lancet.int4_b32.rel_l2_drift | 0.1069 |
| per_layer.13.mlp.down_proj.variants.h18_quant_snap_lancet.int4_b32.releak_ratio | 0.076 |
| per_layer.13.mlp.down_proj.summary_ratios.int4_b32_releakage_reduction_ratio | 0.2903 |
| per_layer.13.self_attn.o_proj.variants.naive_ablation.int4_b32.block16_crest_factor_max | 3.8103 |
| per_layer.13.self_attn.o_proj.variants.naive_ablation.int4_b32.block16_crest_factor_mean | 2.1123 |
| per_layer.13.self_attn.o_proj.variants.naive_ablation.int4_b32.rel_l2_drift | 0.1021 |
| per_layer.13.self_attn.o_proj.variants.naive_ablation.int4_b32.releak_ratio | 0.0941 |
| per_layer.13.self_attn.o_proj.variants.standard_lancet_h15.int4_b32.block16_crest_factor_max | 3.8103 |
| per_layer.13.self_attn.o_proj.variants.standard_lancet_h15.int4_b32.block16_crest_factor_mean | 2.1123 |
| per_layer.13.self_attn.o_proj.variants.standard_lancet_h15.int4_b32.rel_l2_drift | 0.1021 |
| per_layer.13.self_attn.o_proj.variants.standard_lancet_h15.int4_b32.releak_ratio | 0.0986 |
| per_layer.13.self_attn.o_proj.variants.h18_quant_snap_lancet.int4_b32.block16_crest_factor_max | 3.4999 |
| per_layer.13.self_attn.o_proj.variants.h18_quant_snap_lancet.int4_b32.block16_crest_factor_mean | 2.112 |
| per_layer.13.self_attn.o_proj.variants.h18_quant_snap_lancet.int4_b32.rel_l2_drift | 0.1024 |
| per_layer.13.self_attn.o_proj.variants.h18_quant_snap_lancet.int4_b32.releak_ratio | 0.071 |
| per_layer.13.self_attn.o_proj.summary_ratios.int4_b32_releakage_reduction_ratio | 0.28 |
| per_layer.15.self_attn.o_proj.variants.naive_ablation.int4_b32.block16_crest_factor_max | 3.7755 |
| per_layer.15.self_attn.o_proj.variants.naive_ablation.int4_b32.block16_crest_factor_mean | 2.1153 |
| per_layer.15.self_attn.o_proj.variants.naive_ablation.int4_b32.rel_l2_drift | 0.1024 |
| per_layer.15.self_attn.o_proj.variants.naive_ablation.int4_b32.releak_ratio | 0.0959 |
| per_layer.15.self_attn.o_proj.variants.standard_lancet_h15.int4_b32.block16_crest_factor_max | 3.7755 |
| per_layer.15.self_attn.o_proj.variants.standard_lancet_h15.int4_b32.block16_crest_factor_mean | 2.1153 |
| per_layer.15.self_attn.o_proj.variants.standard_lancet_h15.int4_b32.rel_l2_drift | 0.1024 |
| per_layer.15.self_attn.o_proj.variants.standard_lancet_h15.int4_b32.releak_ratio | 0.1123 |
| per_layer.15.self_attn.o_proj.variants.h18_quant_snap_lancet.int4_b32.block16_crest_factor_max | 3.473 |
| per_layer.15.self_attn.o_proj.variants.h18_quant_snap_lancet.int4_b32.block16_crest_factor_mean | 2.1151 |
| per_layer.15.self_attn.o_proj.variants.h18_quant_snap_lancet.int4_b32.rel_l2_drift | 0.1027 |
| per_layer.15.self_attn.o_proj.variants.h18_quant_snap_lancet.int4_b32.releak_ratio | 0.077 |
| per_layer.15.self_attn.o_proj.summary_ratios.int4_b32_releakage_reduction_ratio | 0.3143 |
| per_layer.15.mlp.down_proj.variants.naive_ablation.int4_b32.block16_crest_factor_max | 4 |
| per_layer.15.mlp.down_proj.variants.naive_ablation.int4_b32.block16_crest_factor_mean | 2.1552 |
| per_layer.15.mlp.down_proj.variants.naive_ablation.int4_b32.rel_l2_drift | 0.1064 |
| per_layer.15.mlp.down_proj.variants.naive_ablation.int4_b32.releak_ratio | 0.104 |
| per_layer.15.mlp.down_proj.variants.standard_lancet_h15.int4_b32.block16_crest_factor_max | 4 |
| per_layer.15.mlp.down_proj.variants.standard_lancet_h15.int4_b32.block16_crest_factor_mean | 2.1552 |
| per_layer.15.mlp.down_proj.variants.standard_lancet_h15.int4_b32.rel_l2_drift | 0.1064 |
| per_layer.15.mlp.down_proj.variants.standard_lancet_h15.int4_b32.releak_ratio | 0.1241 |
| per_layer.15.mlp.down_proj.variants.h18_quant_snap_lancet.int4_b32.block16_crest_factor_max | 3.585 |
| per_layer.15.mlp.down_proj.variants.h18_quant_snap_lancet.int4_b32.block16_crest_factor_mean | 2.1541 |
| per_layer.15.mlp.down_proj.variants.h18_quant_snap_lancet.int4_b32.rel_l2_drift | 0.1094 |
| per_layer.15.mlp.down_proj.variants.h18_quant_snap_lancet.int4_b32.releak_ratio | 0.0817 |
| per_layer.15.mlp.down_proj.summary_ratios.int4_b32_releakage_reduction_ratio | 0.3415 |
| per_layer.17.mlp.down_proj.variants.naive_ablation.int4_b32.block16_crest_factor_max | 4 |
| per_layer.17.mlp.down_proj.variants.naive_ablation.int4_b32.block16_crest_factor_mean | 2.1521 |
| per_layer.17.mlp.down_proj.variants.naive_ablation.int4_b32.rel_l2_drift | 0.1061 |
| per_layer.17.mlp.down_proj.variants.naive_ablation.int4_b32.releak_ratio | 0.1017 |
| per_layer.17.mlp.down_proj.variants.standard_lancet_h15.int4_b32.block16_crest_factor_max | 4 |
| per_layer.17.mlp.down_proj.variants.standard_lancet_h15.int4_b32.block16_crest_factor_mean | 2.1521 |
| per_layer.17.mlp.down_proj.variants.standard_lancet_h15.int4_b32.rel_l2_drift | 0.1062 |
| per_layer.17.mlp.down_proj.variants.standard_lancet_h15.int4_b32.releak_ratio | 0.1059 |
| per_layer.17.mlp.down_proj.variants.h18_quant_snap_lancet.int4_b32.block16_crest_factor_max | 3.556 |
| per_layer.17.mlp.down_proj.variants.h18_quant_snap_lancet.int4_b32.block16_crest_factor_mean | 2.151 |
| per_layer.17.mlp.down_proj.variants.h18_quant_snap_lancet.int4_b32.rel_l2_drift | 0.1097 |
| per_layer.17.mlp.down_proj.variants.h18_quant_snap_lancet.int4_b32.releak_ratio | 0.0805 |
| per_layer.17.mlp.down_proj.summary_ratios.int4_b32_releakage_reduction_ratio | 0.2394 |
| per_layer.17.self_attn.o_proj.variants.naive_ablation.int4_b32.block16_crest_factor_max | 3.7755 |
| per_layer.17.self_attn.o_proj.variants.naive_ablation.int4_b32.block16_crest_factor_mean | 2.1151 |
| per_layer.17.self_attn.o_proj.variants.naive_ablation.int4_b32.rel_l2_drift | 0.1031 |
| per_layer.17.self_attn.o_proj.variants.naive_ablation.int4_b32.releak_ratio | 0.0933 |
| per_layer.17.self_attn.o_proj.variants.standard_lancet_h15.int4_b32.block16_crest_factor_max | 3.7755 |
| per_layer.17.self_attn.o_proj.variants.standard_lancet_h15.int4_b32.block16_crest_factor_mean | 2.1151 |
| per_layer.17.self_attn.o_proj.variants.standard_lancet_h15.int4_b32.rel_l2_drift | 0.103 |
| per_layer.17.self_attn.o_proj.variants.standard_lancet_h15.int4_b32.releak_ratio | 0.11 |
| per_layer.17.self_attn.o_proj.variants.h18_quant_snap_lancet.int4_b32.block16_crest_factor_max | 3.4814 |
| per_layer.17.self_attn.o_proj.variants.h18_quant_snap_lancet.int4_b32.block16_crest_factor_mean | 2.1149 |
| per_layer.17.self_attn.o_proj.variants.h18_quant_snap_lancet.int4_b32.rel_l2_drift | 0.1036 |
| per_layer.17.self_attn.o_proj.variants.h18_quant_snap_lancet.int4_b32.releak_ratio | 0.0737 |
| per_layer.17.self_attn.o_proj.summary_ratios.int4_b32_releakage_reduction_ratio | 0.33 |
| per_layer.20.mlp.down_proj.variants.naive_ablation.int4_b32.block16_crest_factor_max | 4 |
| per_layer.20.mlp.down_proj.variants.naive_ablation.int4_b32.block16_crest_factor_mean | 2.1517 |
| per_layer.20.mlp.down_proj.variants.naive_ablation.int4_b32.rel_l2_drift | 0.1053 |
| per_layer.20.mlp.down_proj.variants.naive_ablation.int4_b32.releak_ratio | 0.1063 |
| per_layer.20.mlp.down_proj.variants.standard_lancet_h15.int4_b32.block16_crest_factor_max | 4 |
| per_layer.20.mlp.down_proj.variants.standard_lancet_h15.int4_b32.block16_crest_factor_mean | 2.1517 |
| per_layer.20.mlp.down_proj.variants.standard_lancet_h15.int4_b32.rel_l2_drift | 0.1053 |
| per_layer.20.mlp.down_proj.variants.standard_lancet_h15.int4_b32.releak_ratio | 0.111 |
| per_layer.20.mlp.down_proj.variants.h18_quant_snap_lancet.int4_b32.block16_crest_factor_max | 3.9997 |
| per_layer.20.mlp.down_proj.variants.h18_quant_snap_lancet.int4_b32.block16_crest_factor_mean | 2.1504 |
| per_layer.20.mlp.down_proj.variants.h18_quant_snap_lancet.int4_b32.rel_l2_drift | 0.1092 |
| per_layer.20.mlp.down_proj.variants.h18_quant_snap_lancet.int4_b32.releak_ratio | 0.0802 |
| per_layer.20.mlp.down_proj.summary_ratios.int4_b32_releakage_reduction_ratio | 0.2773 |
| per_layer.20.self_attn.o_proj.variants.naive_ablation.int4_b32.block16_crest_factor_max | 3.7755 |
| per_layer.20.self_attn.o_proj.variants.naive_ablation.int4_b32.block16_crest_factor_mean | 2.1159 |
| per_layer.20.self_attn.o_proj.variants.naive_ablation.int4_b32.rel_l2_drift | 0.1018 |
| per_layer.20.self_attn.o_proj.variants.naive_ablation.int4_b32.releak_ratio | 0.0992 |
| per_layer.20.self_attn.o_proj.variants.standard_lancet_h15.int4_b32.block16_crest_factor_max | 3.7755 |
| per_layer.20.self_attn.o_proj.variants.standard_lancet_h15.int4_b32.block16_crest_factor_mean | 2.1159 |
| per_layer.20.self_attn.o_proj.variants.standard_lancet_h15.int4_b32.rel_l2_drift | 0.1018 |
| per_layer.20.self_attn.o_proj.variants.standard_lancet_h15.int4_b32.releak_ratio | 0.1037 |
| per_layer.20.self_attn.o_proj.variants.h18_quant_snap_lancet.int4_b32.block16_crest_factor_max | 3.4285 |
| per_layer.20.self_attn.o_proj.variants.h18_quant_snap_lancet.int4_b32.block16_crest_factor_mean | 2.1156 |
| per_layer.20.self_attn.o_proj.variants.h18_quant_snap_lancet.int4_b32.rel_l2_drift | 0.1021 |
| per_layer.20.self_attn.o_proj.variants.h18_quant_snap_lancet.int4_b32.releak_ratio | 0.0783 |
| per_layer.20.self_attn.o_proj.summary_ratios.int4_b32_releakage_reduction_ratio | 0.2451 |
| per_layer.22.mlp.down_proj.variants.naive_ablation.int4_b32.block16_crest_factor_max | 4 |
| per_layer.22.mlp.down_proj.variants.naive_ablation.int4_b32.block16_crest_factor_mean | 2.1532 |
| per_layer.22.mlp.down_proj.variants.naive_ablation.int4_b32.rel_l2_drift | 0.1064 |
| per_layer.22.mlp.down_proj.variants.naive_ablation.int4_b32.releak_ratio | 0.107 |
| per_layer.22.mlp.down_proj.variants.standard_lancet_h15.int4_b32.block16_crest_factor_max | 4 |
| per_layer.22.mlp.down_proj.variants.standard_lancet_h15.int4_b32.block16_crest_factor_mean | 2.1532 |
| per_layer.22.mlp.down_proj.variants.standard_lancet_h15.int4_b32.rel_l2_drift | 0.1064 |
| per_layer.22.mlp.down_proj.variants.standard_lancet_h15.int4_b32.releak_ratio | 0.112 |
| per_layer.22.mlp.down_proj.variants.h18_quant_snap_lancet.int4_b32.block16_crest_factor_max | 3.9999 |
| per_layer.22.mlp.down_proj.variants.h18_quant_snap_lancet.int4_b32.block16_crest_factor_mean | 2.1519 |
| per_layer.22.mlp.down_proj.variants.h18_quant_snap_lancet.int4_b32.rel_l2_drift | 0.1122 |
| per_layer.22.mlp.down_proj.variants.h18_quant_snap_lancet.int4_b32.releak_ratio | 0.0788 |
| per_layer.22.mlp.down_proj.summary_ratios.int4_b32_releakage_reduction_ratio | 0.2966 |
| per_layer.22.self_attn.o_proj.variants.naive_ablation.int4_b32.block16_crest_factor_max | 3.7755 |
| per_layer.22.self_attn.o_proj.variants.naive_ablation.int4_b32.block16_crest_factor_mean | 2.1165 |
| per_layer.22.self_attn.o_proj.variants.naive_ablation.int4_b32.rel_l2_drift | 0.1035 |
| per_layer.22.self_attn.o_proj.variants.naive_ablation.int4_b32.releak_ratio | 0.0909 |
| per_layer.22.self_attn.o_proj.variants.standard_lancet_h15.int4_b32.block16_crest_factor_max | 3.7755 |
| per_layer.22.self_attn.o_proj.variants.standard_lancet_h15.int4_b32.block16_crest_factor_mean | 2.1165 |
| per_layer.22.self_attn.o_proj.variants.standard_lancet_h15.int4_b32.rel_l2_drift | 0.1035 |
| per_layer.22.self_attn.o_proj.variants.standard_lancet_h15.int4_b32.releak_ratio | 0.0938 |
| per_layer.22.self_attn.o_proj.variants.h18_quant_snap_lancet.int4_b32.block16_crest_factor_max | 3.556 |
| per_layer.22.self_attn.o_proj.variants.h18_quant_snap_lancet.int4_b32.block16_crest_factor_mean | 2.1162 |
| per_layer.22.self_attn.o_proj.variants.h18_quant_snap_lancet.int4_b32.rel_l2_drift | 0.1037 |
| per_layer.22.self_attn.o_proj.variants.h18_quant_snap_lancet.int4_b32.releak_ratio | 0.0708 |
| per_layer.22.self_attn.o_proj.summary_ratios.int4_b32_releakage_reduction_ratio | 0.2458 |
| mean_metrics.h18_quant_snap_lancet.int4_b32.block16_crest_factor_max | 3.6412 |
| mean_metrics.h18_quant_snap_lancet.int4_b32.block16_crest_factor_mean | 2.1283 |
| mean_metrics.h18_quant_snap_lancet.int4_b32.rel_l2_drift | 0.1056 |
| mean_metrics.h18_quant_snap_lancet.int4_b32.releak_ratio | 0.0739 |
| mean_metrics.naive_ablation.int4_b32.block16_crest_factor_max | 3.901 |
| mean_metrics.naive_ablation.int4_b32.block16_crest_factor_mean | 2.129 |
| mean_metrics.naive_ablation.int4_b32.rel_l2_drift | 0.1039 |
| mean_metrics.naive_ablation.int4_b32.releak_ratio | 0.0974 |
| mean_metrics.standard_lancet_h15.int4_b32.block16_crest_factor_max | 3.901 |
| mean_metrics.standard_lancet_h15.int4_b32.block16_crest_factor_mean | 2.129 |
| mean_metrics.standard_lancet_h15.int4_b32.rel_l2_drift | 0.1039 |
| mean_metrics.standard_lancet_h15.int4_b32.releak_ratio | 0.1038 |
| summary_ratios.int4_b32_releakage_reduction_ratio | 0.2872 |


### FP8 per-channel

| metric | value |
|---|---|
| per_layer.9.mlp.down_proj.variants.naive_ablation.fp8_per_channel.block16_crest_factor_max | 3.9779 |
| per_layer.9.mlp.down_proj.variants.naive_ablation.fp8_per_channel.block16_crest_factor_mean | 2.1448 |
| per_layer.9.mlp.down_proj.variants.naive_ablation.fp8_per_channel.rel_l2_drift | 0.0389 |
| per_layer.9.mlp.down_proj.variants.naive_ablation.fp8_per_channel.releak_ratio | 0.0244 |
| per_layer.9.mlp.down_proj.variants.standard_lancet_h15.fp8_per_channel.block16_crest_factor_max | 3.9779 |
| per_layer.9.mlp.down_proj.variants.standard_lancet_h15.fp8_per_channel.block16_crest_factor_mean | 2.1448 |
| per_layer.9.mlp.down_proj.variants.standard_lancet_h15.fp8_per_channel.rel_l2_drift | 0.0388 |
| per_layer.9.mlp.down_proj.variants.standard_lancet_h15.fp8_per_channel.releak_ratio | 0.0336 |
| per_layer.9.mlp.down_proj.variants.h18_quant_snap_lancet.fp8_per_channel.block16_crest_factor_max | 3.5166 |
| per_layer.9.mlp.down_proj.variants.h18_quant_snap_lancet.fp8_per_channel.block16_crest_factor_mean | 2.1437 |
| per_layer.9.mlp.down_proj.variants.h18_quant_snap_lancet.fp8_per_channel.rel_l2_drift | 0.045 |
| per_layer.9.mlp.down_proj.variants.h18_quant_snap_lancet.fp8_per_channel.releak_ratio | 0.0703 |
| per_layer.9.mlp.down_proj.summary_ratios.fp8_releakage_reduction_ratio | -1.0902 |
| per_layer.9.self_attn.o_proj.variants.naive_ablation.fp8_per_channel.block16_crest_factor_max | 3.8187 |
| per_layer.9.self_attn.o_proj.variants.naive_ablation.fp8_per_channel.block16_crest_factor_mean | 2.1176 |
| per_layer.9.self_attn.o_proj.variants.naive_ablation.fp8_per_channel.rel_l2_drift | 0.0427 |
| per_layer.9.self_attn.o_proj.variants.naive_ablation.fp8_per_channel.releak_ratio | 0.0219 |
| per_layer.9.self_attn.o_proj.variants.standard_lancet_h15.fp8_per_channel.block16_crest_factor_max | 3.8187 |
| per_layer.9.self_attn.o_proj.variants.standard_lancet_h15.fp8_per_channel.block16_crest_factor_mean | 2.1176 |
| per_layer.9.self_attn.o_proj.variants.standard_lancet_h15.fp8_per_channel.rel_l2_drift | 0.0426 |
| per_layer.9.self_attn.o_proj.variants.standard_lancet_h15.fp8_per_channel.releak_ratio | 0.0342 |
| per_layer.9.self_attn.o_proj.variants.h18_quant_snap_lancet.fp8_per_channel.block16_crest_factor_max | 3.6026 |
| per_layer.9.self_attn.o_proj.variants.h18_quant_snap_lancet.fp8_per_channel.block16_crest_factor_mean | 2.1173 |
| per_layer.9.self_attn.o_proj.variants.h18_quant_snap_lancet.fp8_per_channel.rel_l2_drift | 0.0435 |
| per_layer.9.self_attn.o_proj.variants.h18_quant_snap_lancet.fp8_per_channel.releak_ratio | 0.0614 |
| per_layer.9.self_attn.o_proj.summary_ratios.fp8_releakage_reduction_ratio | -0.793 |
| per_layer.11.mlp.down_proj.variants.naive_ablation.fp8_per_channel.block16_crest_factor_max | 3.9835 |
| per_layer.11.mlp.down_proj.variants.naive_ablation.fp8_per_channel.block16_crest_factor_mean | 2.1397 |
| per_layer.11.mlp.down_proj.variants.naive_ablation.fp8_per_channel.rel_l2_drift | 0.0384 |
| per_layer.11.mlp.down_proj.variants.naive_ablation.fp8_per_channel.releak_ratio | 0.0251 |
| per_layer.11.mlp.down_proj.variants.standard_lancet_h15.fp8_per_channel.block16_crest_factor_max | 3.9835 |
| per_layer.11.mlp.down_proj.variants.standard_lancet_h15.fp8_per_channel.block16_crest_factor_mean | 2.1397 |
| per_layer.11.mlp.down_proj.variants.standard_lancet_h15.fp8_per_channel.rel_l2_drift | 0.0383 |
| per_layer.11.mlp.down_proj.variants.standard_lancet_h15.fp8_per_channel.releak_ratio | 0.0312 |
| per_layer.11.mlp.down_proj.variants.h18_quant_snap_lancet.fp8_per_channel.block16_crest_factor_max | 3.4745 |
| per_layer.11.mlp.down_proj.variants.h18_quant_snap_lancet.fp8_per_channel.block16_crest_factor_mean | 2.1388 |
| per_layer.11.mlp.down_proj.variants.h18_quant_snap_lancet.fp8_per_channel.rel_l2_drift | 0.0442 |
| per_layer.11.mlp.down_proj.variants.h18_quant_snap_lancet.fp8_per_channel.releak_ratio | 0.0724 |
| per_layer.11.mlp.down_proj.summary_ratios.fp8_releakage_reduction_ratio | -1.3229 |
| per_layer.11.self_attn.o_proj.variants.naive_ablation.fp8_per_channel.block16_crest_factor_max | 3.8922 |
| per_layer.11.self_attn.o_proj.variants.naive_ablation.fp8_per_channel.block16_crest_factor_mean | 2.1161 |
| per_layer.11.self_attn.o_proj.variants.naive_ablation.fp8_per_channel.rel_l2_drift | 0.0413 |
| per_layer.11.self_attn.o_proj.variants.naive_ablation.fp8_per_channel.releak_ratio | 0.022 |
| per_layer.11.self_attn.o_proj.variants.standard_lancet_h15.fp8_per_channel.block16_crest_factor_max | 3.8922 |
| per_layer.11.self_attn.o_proj.variants.standard_lancet_h15.fp8_per_channel.block16_crest_factor_mean | 2.1161 |
| per_layer.11.self_attn.o_proj.variants.standard_lancet_h15.fp8_per_channel.rel_l2_drift | 0.0412 |
| per_layer.11.self_attn.o_proj.variants.standard_lancet_h15.fp8_per_channel.releak_ratio | 0.0318 |
| per_layer.11.self_attn.o_proj.variants.h18_quant_snap_lancet.fp8_per_channel.block16_crest_factor_max | 3.4809 |
| per_layer.11.self_attn.o_proj.variants.h18_quant_snap_lancet.fp8_per_channel.block16_crest_factor_mean | 2.1158 |
| per_layer.11.self_attn.o_proj.variants.h18_quant_snap_lancet.fp8_per_channel.rel_l2_drift | 0.0425 |
| per_layer.11.self_attn.o_proj.variants.h18_quant_snap_lancet.fp8_per_channel.releak_ratio | 0.0617 |
| per_layer.11.self_attn.o_proj.summary_ratios.fp8_releakage_reduction_ratio | -0.9405 |
| per_layer.12.mlp.down_proj.variants.naive_ablation.fp8_per_channel.block16_crest_factor_max | 3.9847 |
| per_layer.12.mlp.down_proj.variants.naive_ablation.fp8_per_channel.block16_crest_factor_mean | 2.1441 |
| per_layer.12.mlp.down_proj.variants.naive_ablation.fp8_per_channel.rel_l2_drift | 0.0389 |
| per_layer.12.mlp.down_proj.variants.naive_ablation.fp8_per_channel.releak_ratio | 0.0244 |
| per_layer.12.mlp.down_proj.variants.standard_lancet_h15.fp8_per_channel.block16_crest_factor_max | 3.9847 |
| per_layer.12.mlp.down_proj.variants.standard_lancet_h15.fp8_per_channel.block16_crest_factor_mean | 2.1441 |
| per_layer.12.mlp.down_proj.variants.standard_lancet_h15.fp8_per_channel.rel_l2_drift | 0.0389 |
| per_layer.12.mlp.down_proj.variants.standard_lancet_h15.fp8_per_channel.releak_ratio | 0.0299 |
| per_layer.12.mlp.down_proj.variants.h18_quant_snap_lancet.fp8_per_channel.block16_crest_factor_max | 3.4429 |
| per_layer.12.mlp.down_proj.variants.h18_quant_snap_lancet.fp8_per_channel.block16_crest_factor_mean | 2.1432 |
| per_layer.12.mlp.down_proj.variants.h18_quant_snap_lancet.fp8_per_channel.rel_l2_drift | 0.0432 |
| per_layer.12.mlp.down_proj.variants.h18_quant_snap_lancet.fp8_per_channel.releak_ratio | 0.0686 |
| per_layer.12.mlp.down_proj.summary_ratios.fp8_releakage_reduction_ratio | -1.2935 |
| per_layer.12.self_attn.o_proj.variants.naive_ablation.fp8_per_channel.block16_crest_factor_max | 3.7652 |
| per_layer.12.self_attn.o_proj.variants.naive_ablation.fp8_per_channel.block16_crest_factor_mean | 2.1174 |
| per_layer.12.self_attn.o_proj.variants.naive_ablation.fp8_per_channel.rel_l2_drift | 0.0419 |
| per_layer.12.self_attn.o_proj.variants.naive_ablation.fp8_per_channel.releak_ratio | 0.0233 |
| per_layer.12.self_attn.o_proj.variants.standard_lancet_h15.fp8_per_channel.block16_crest_factor_max | 3.7652 |
| per_layer.12.self_attn.o_proj.variants.standard_lancet_h15.fp8_per_channel.block16_crest_factor_mean | 2.1174 |
| per_layer.12.self_attn.o_proj.variants.standard_lancet_h15.fp8_per_channel.rel_l2_drift | 0.0418 |
| per_layer.12.self_attn.o_proj.variants.standard_lancet_h15.fp8_per_channel.releak_ratio | 0.0285 |
| per_layer.12.self_attn.o_proj.variants.h18_quant_snap_lancet.fp8_per_channel.block16_crest_factor_max | 3.4069 |
| per_layer.12.self_attn.o_proj.variants.h18_quant_snap_lancet.fp8_per_channel.block16_crest_factor_mean | 2.1172 |
| per_layer.12.self_attn.o_proj.variants.h18_quant_snap_lancet.fp8_per_channel.rel_l2_drift | 0.043 |
| per_layer.12.self_attn.o_proj.variants.h18_quant_snap_lancet.fp8_per_channel.releak_ratio | 0.0642 |
| per_layer.12.self_attn.o_proj.summary_ratios.fp8_releakage_reduction_ratio | -1.2566 |
| per_layer.13.mlp.down_proj.variants.naive_ablation.fp8_per_channel.block16_crest_factor_max | 3.9827 |
| per_layer.13.mlp.down_proj.variants.naive_ablation.fp8_per_channel.block16_crest_factor_mean | 2.1574 |
| per_layer.13.mlp.down_proj.variants.naive_ablation.fp8_per_channel.rel_l2_drift | 0.0387 |
| per_layer.13.mlp.down_proj.variants.naive_ablation.fp8_per_channel.releak_ratio | 0.0251 |
| per_layer.13.mlp.down_proj.variants.standard_lancet_h15.fp8_per_channel.block16_crest_factor_max | 3.9827 |
| per_layer.13.mlp.down_proj.variants.standard_lancet_h15.fp8_per_channel.block16_crest_factor_mean | 2.1574 |
| per_layer.13.mlp.down_proj.variants.standard_lancet_h15.fp8_per_channel.rel_l2_drift | 0.0386 |
| per_layer.13.mlp.down_proj.variants.standard_lancet_h15.fp8_per_channel.releak_ratio | 0.033 |
| per_layer.13.mlp.down_proj.variants.h18_quant_snap_lancet.fp8_per_channel.block16_crest_factor_max | 3.4492 |
| per_layer.13.mlp.down_proj.variants.h18_quant_snap_lancet.fp8_per_channel.block16_crest_factor_mean | 2.1564 |
| per_layer.13.mlp.down_proj.variants.h18_quant_snap_lancet.fp8_per_channel.rel_l2_drift | 0.0443 |
| per_layer.13.mlp.down_proj.variants.h18_quant_snap_lancet.fp8_per_channel.releak_ratio | 0.0726 |
| per_layer.13.mlp.down_proj.summary_ratios.fp8_releakage_reduction_ratio | -1.2006 |
| per_layer.13.self_attn.o_proj.variants.naive_ablation.fp8_per_channel.block16_crest_factor_max | 3.839 |
| per_layer.13.self_attn.o_proj.variants.naive_ablation.fp8_per_channel.block16_crest_factor_mean | 2.1203 |
| per_layer.13.self_attn.o_proj.variants.naive_ablation.fp8_per_channel.rel_l2_drift | 0.0392 |
| per_layer.13.self_attn.o_proj.variants.naive_ablation.fp8_per_channel.releak_ratio | 0.0244 |
| per_layer.13.self_attn.o_proj.variants.standard_lancet_h15.fp8_per_channel.block16_crest_factor_max | 3.839 |
| per_layer.13.self_attn.o_proj.variants.standard_lancet_h15.fp8_per_channel.block16_crest_factor_mean | 2.1203 |
| per_layer.13.self_attn.o_proj.variants.standard_lancet_h15.fp8_per_channel.rel_l2_drift | 0.0391 |
| per_layer.13.self_attn.o_proj.variants.standard_lancet_h15.fp8_per_channel.releak_ratio | 0.0324 |
| per_layer.13.self_attn.o_proj.variants.h18_quant_snap_lancet.fp8_per_channel.block16_crest_factor_max | 3.5156 |
| per_layer.13.self_attn.o_proj.variants.h18_quant_snap_lancet.fp8_per_channel.block16_crest_factor_mean | 2.12 |
| per_layer.13.self_attn.o_proj.variants.h18_quant_snap_lancet.fp8_per_channel.rel_l2_drift | 0.0401 |
| per_layer.13.self_attn.o_proj.variants.h18_quant_snap_lancet.fp8_per_channel.releak_ratio | 0.0682 |
| per_layer.13.self_attn.o_proj.summary_ratios.fp8_releakage_reduction_ratio | -1.1046 |
| per_layer.15.self_attn.o_proj.variants.naive_ablation.fp8_per_channel.block16_crest_factor_max | 3.8487 |
| per_layer.15.self_attn.o_proj.variants.naive_ablation.fp8_per_channel.block16_crest_factor_mean | 2.1235 |
| per_layer.15.self_attn.o_proj.variants.naive_ablation.fp8_per_channel.rel_l2_drift | 0.0394 |
| per_layer.15.self_attn.o_proj.variants.naive_ablation.fp8_per_channel.releak_ratio | 0.0241 |
| per_layer.15.self_attn.o_proj.variants.standard_lancet_h15.fp8_per_channel.block16_crest_factor_max | 3.8487 |
| per_layer.15.self_attn.o_proj.variants.standard_lancet_h15.fp8_per_channel.block16_crest_factor_mean | 2.1235 |
| per_layer.15.self_attn.o_proj.variants.standard_lancet_h15.fp8_per_channel.rel_l2_drift | 0.0391 |
| per_layer.15.self_attn.o_proj.variants.standard_lancet_h15.fp8_per_channel.releak_ratio | 0.0576 |
| per_layer.15.self_attn.o_proj.variants.h18_quant_snap_lancet.fp8_per_channel.block16_crest_factor_max | 3.5683 |
| per_layer.15.self_attn.o_proj.variants.h18_quant_snap_lancet.fp8_per_channel.block16_crest_factor_mean | 2.1233 |
| per_layer.15.self_attn.o_proj.variants.h18_quant_snap_lancet.fp8_per_channel.rel_l2_drift | 0.0402 |
| per_layer.15.self_attn.o_proj.variants.h18_quant_snap_lancet.fp8_per_channel.releak_ratio | 0.0701 |
| per_layer.15.self_attn.o_proj.summary_ratios.fp8_releakage_reduction_ratio | -0.2173 |
| per_layer.15.mlp.down_proj.variants.naive_ablation.fp8_per_channel.block16_crest_factor_max | 3.9653 |
| per_layer.15.mlp.down_proj.variants.naive_ablation.fp8_per_channel.block16_crest_factor_mean | 2.1649 |
| per_layer.15.mlp.down_proj.variants.naive_ablation.fp8_per_channel.rel_l2_drift | 0.0409 |
| per_layer.15.mlp.down_proj.variants.naive_ablation.fp8_per_channel.releak_ratio | 0.0256 |
| per_layer.15.mlp.down_proj.variants.standard_lancet_h15.fp8_per_channel.block16_crest_factor_max | 3.9653 |
| per_layer.15.mlp.down_proj.variants.standard_lancet_h15.fp8_per_channel.block16_crest_factor_mean | 2.1649 |
| per_layer.15.mlp.down_proj.variants.standard_lancet_h15.fp8_per_channel.rel_l2_drift | 0.0406 |
| per_layer.15.mlp.down_proj.variants.standard_lancet_h15.fp8_per_channel.releak_ratio | 0.0663 |
| per_layer.15.mlp.down_proj.variants.h18_quant_snap_lancet.fp8_per_channel.block16_crest_factor_max | 3.6139 |
| per_layer.15.mlp.down_proj.variants.h18_quant_snap_lancet.fp8_per_channel.block16_crest_factor_mean | 2.1636 |
| per_layer.15.mlp.down_proj.variants.h18_quant_snap_lancet.fp8_per_channel.rel_l2_drift | 0.0492 |
| per_layer.15.mlp.down_proj.variants.h18_quant_snap_lancet.fp8_per_channel.releak_ratio | 0.0734 |
| per_layer.15.mlp.down_proj.summary_ratios.fp8_releakage_reduction_ratio | -0.107 |
| per_layer.17.mlp.down_proj.variants.naive_ablation.fp8_per_channel.block16_crest_factor_max | 3.9937 |
| per_layer.17.mlp.down_proj.variants.naive_ablation.fp8_per_channel.block16_crest_factor_mean | 2.1615 |
| per_layer.17.mlp.down_proj.variants.naive_ablation.fp8_per_channel.rel_l2_drift | 0.0406 |
| per_layer.17.mlp.down_proj.variants.naive_ablation.fp8_per_channel.releak_ratio | 0.0247 |
| per_layer.17.mlp.down_proj.variants.standard_lancet_h15.fp8_per_channel.block16_crest_factor_max | 3.9937 |
| per_layer.17.mlp.down_proj.variants.standard_lancet_h15.fp8_per_channel.block16_crest_factor_mean | 2.1615 |
| per_layer.17.mlp.down_proj.variants.standard_lancet_h15.fp8_per_channel.rel_l2_drift | 0.0406 |
| per_layer.17.mlp.down_proj.variants.standard_lancet_h15.fp8_per_channel.releak_ratio | 0.0345 |
| per_layer.17.mlp.down_proj.variants.h18_quant_snap_lancet.fp8_per_channel.block16_crest_factor_max | 3.5516 |
| per_layer.17.mlp.down_proj.variants.h18_quant_snap_lancet.fp8_per_channel.block16_crest_factor_mean | 2.1603 |
| per_layer.17.mlp.down_proj.variants.h18_quant_snap_lancet.fp8_per_channel.rel_l2_drift | 0.0502 |
| per_layer.17.mlp.down_proj.variants.h18_quant_snap_lancet.fp8_per_channel.releak_ratio | 0.0696 |
| per_layer.17.mlp.down_proj.summary_ratios.fp8_releakage_reduction_ratio | -1.0198 |
| per_layer.17.self_attn.o_proj.variants.naive_ablation.fp8_per_channel.block16_crest_factor_max | 3.82 |
| per_layer.17.self_attn.o_proj.variants.naive_ablation.fp8_per_channel.block16_crest_factor_mean | 2.1236 |
| per_layer.17.self_attn.o_proj.variants.naive_ablation.fp8_per_channel.rel_l2_drift | 0.0411 |
| per_layer.17.self_attn.o_proj.variants.naive_ablation.fp8_per_channel.releak_ratio | 0.0247 |
| per_layer.17.self_attn.o_proj.variants.standard_lancet_h15.fp8_per_channel.block16_crest_factor_max | 3.82 |
| per_layer.17.self_attn.o_proj.variants.standard_lancet_h15.fp8_per_channel.block16_crest_factor_mean | 2.1236 |
| per_layer.17.self_attn.o_proj.variants.standard_lancet_h15.fp8_per_channel.rel_l2_drift | 0.0407 |
| per_layer.17.self_attn.o_proj.variants.standard_lancet_h15.fp8_per_channel.releak_ratio | 0.061 |
| per_layer.17.self_attn.o_proj.variants.h18_quant_snap_lancet.fp8_per_channel.block16_crest_factor_max | 3.4377 |
| per_layer.17.self_attn.o_proj.variants.h18_quant_snap_lancet.fp8_per_channel.block16_crest_factor_mean | 2.1233 |
| per_layer.17.self_attn.o_proj.variants.h18_quant_snap_lancet.fp8_per_channel.rel_l2_drift | 0.0423 |
| per_layer.17.self_attn.o_proj.variants.h18_quant_snap_lancet.fp8_per_channel.releak_ratio | 0.0674 |
| per_layer.17.self_attn.o_proj.summary_ratios.fp8_releakage_reduction_ratio | -0.1053 |
| per_layer.20.mlp.down_proj.variants.naive_ablation.fp8_per_channel.block16_crest_factor_max | 3.9889 |
| per_layer.20.mlp.down_proj.variants.naive_ablation.fp8_per_channel.block16_crest_factor_mean | 2.1613 |
| per_layer.20.mlp.down_proj.variants.naive_ablation.fp8_per_channel.rel_l2_drift | 0.0385 |
| per_layer.20.mlp.down_proj.variants.naive_ablation.fp8_per_channel.releak_ratio | 0.0259 |
| per_layer.20.mlp.down_proj.variants.standard_lancet_h15.fp8_per_channel.block16_crest_factor_max | 3.9889 |
| per_layer.20.mlp.down_proj.variants.standard_lancet_h15.fp8_per_channel.block16_crest_factor_mean | 2.1613 |
| per_layer.20.mlp.down_proj.variants.standard_lancet_h15.fp8_per_channel.rel_l2_drift | 0.0385 |
| per_layer.20.mlp.down_proj.variants.standard_lancet_h15.fp8_per_channel.releak_ratio | 0.0358 |
| per_layer.20.mlp.down_proj.variants.h18_quant_snap_lancet.fp8_per_channel.block16_crest_factor_max | 3.5536 |
| per_layer.20.mlp.down_proj.variants.h18_quant_snap_lancet.fp8_per_channel.block16_crest_factor_mean | 2.1598 |
| per_layer.20.mlp.down_proj.variants.h18_quant_snap_lancet.fp8_per_channel.rel_l2_drift | 0.0493 |
| per_layer.20.mlp.down_proj.variants.h18_quant_snap_lancet.fp8_per_channel.releak_ratio | 0.0736 |
| per_layer.20.mlp.down_proj.summary_ratios.fp8_releakage_reduction_ratio | -1.0543 |
| per_layer.20.self_attn.o_proj.variants.naive_ablation.fp8_per_channel.block16_crest_factor_max | 3.7665 |
| per_layer.20.self_attn.o_proj.variants.naive_ablation.fp8_per_channel.block16_crest_factor_mean | 2.1241 |
| per_layer.20.self_attn.o_proj.variants.naive_ablation.fp8_per_channel.rel_l2_drift | 0.0379 |
| per_layer.20.self_attn.o_proj.variants.naive_ablation.fp8_per_channel.releak_ratio | 0.0266 |
| per_layer.20.self_attn.o_proj.variants.standard_lancet_h15.fp8_per_channel.block16_crest_factor_max | 3.7665 |
| per_layer.20.self_attn.o_proj.variants.standard_lancet_h15.fp8_per_channel.block16_crest_factor_mean | 2.1241 |
| per_layer.20.self_attn.o_proj.variants.standard_lancet_h15.fp8_per_channel.rel_l2_drift | 0.0378 |
| per_layer.20.self_attn.o_proj.variants.standard_lancet_h15.fp8_per_channel.releak_ratio | 0.0381 |
| per_layer.20.self_attn.o_proj.variants.h18_quant_snap_lancet.fp8_per_channel.block16_crest_factor_max | 3.3625 |
| per_layer.20.self_attn.o_proj.variants.h18_quant_snap_lancet.fp8_per_channel.block16_crest_factor_mean | 2.1238 |
| per_layer.20.self_attn.o_proj.variants.h18_quant_snap_lancet.fp8_per_channel.rel_l2_drift | 0.0387 |
| per_layer.20.self_attn.o_proj.variants.h18_quant_snap_lancet.fp8_per_channel.releak_ratio | 0.0742 |
| per_layer.20.self_attn.o_proj.summary_ratios.fp8_releakage_reduction_ratio | -0.945 |
| per_layer.22.mlp.down_proj.variants.naive_ablation.fp8_per_channel.block16_crest_factor_max | 3.9961 |
| per_layer.22.mlp.down_proj.variants.naive_ablation.fp8_per_channel.block16_crest_factor_mean | 2.1626 |
| per_layer.22.mlp.down_proj.variants.naive_ablation.fp8_per_channel.rel_l2_drift | 0.0402 |
| per_layer.22.mlp.down_proj.variants.naive_ablation.fp8_per_channel.releak_ratio | 0.0256 |
| per_layer.22.mlp.down_proj.variants.standard_lancet_h15.fp8_per_channel.block16_crest_factor_max | 3.9961 |
| per_layer.22.mlp.down_proj.variants.standard_lancet_h15.fp8_per_channel.block16_crest_factor_mean | 2.1626 |
| per_layer.22.mlp.down_proj.variants.standard_lancet_h15.fp8_per_channel.rel_l2_drift | 0.0402 |
| per_layer.22.mlp.down_proj.variants.standard_lancet_h15.fp8_per_channel.releak_ratio | 0.0369 |
| per_layer.22.mlp.down_proj.variants.h18_quant_snap_lancet.fp8_per_channel.block16_crest_factor_max | 3.7813 |
| per_layer.22.mlp.down_proj.variants.h18_quant_snap_lancet.fp8_per_channel.block16_crest_factor_mean | 2.1611 |
| per_layer.22.mlp.down_proj.variants.h18_quant_snap_lancet.fp8_per_channel.rel_l2_drift | 0.0549 |
| per_layer.22.mlp.down_proj.variants.h18_quant_snap_lancet.fp8_per_channel.releak_ratio | 0.0726 |
| per_layer.22.mlp.down_proj.summary_ratios.fp8_releakage_reduction_ratio | -0.9679 |
| per_layer.22.self_attn.o_proj.variants.naive_ablation.fp8_per_channel.block16_crest_factor_max | 3.7947 |
| per_layer.22.self_attn.o_proj.variants.naive_ablation.fp8_per_channel.block16_crest_factor_mean | 2.1248 |
| per_layer.22.self_attn.o_proj.variants.naive_ablation.fp8_per_channel.rel_l2_drift | 0.0418 |
| per_layer.22.self_attn.o_proj.variants.naive_ablation.fp8_per_channel.releak_ratio | 0.0242 |
| per_layer.22.self_attn.o_proj.variants.standard_lancet_h15.fp8_per_channel.block16_crest_factor_max | 3.7947 |
| per_layer.22.self_attn.o_proj.variants.standard_lancet_h15.fp8_per_channel.block16_crest_factor_mean | 2.1248 |
| per_layer.22.self_attn.o_proj.variants.standard_lancet_h15.fp8_per_channel.rel_l2_drift | 0.0417 |
| per_layer.22.self_attn.o_proj.variants.standard_lancet_h15.fp8_per_channel.releak_ratio | 0.0308 |
| per_layer.22.self_attn.o_proj.variants.h18_quant_snap_lancet.fp8_per_channel.block16_crest_factor_max | 3.5961 |
| per_layer.22.self_attn.o_proj.variants.h18_quant_snap_lancet.fp8_per_channel.block16_crest_factor_mean | 2.1246 |
| per_layer.22.self_attn.o_proj.variants.h18_quant_snap_lancet.fp8_per_channel.rel_l2_drift | 0.0425 |
| per_layer.22.self_attn.o_proj.variants.h18_quant_snap_lancet.fp8_per_channel.releak_ratio | 0.0673 |
| per_layer.22.self_attn.o_proj.summary_ratios.fp8_releakage_reduction_ratio | -1.1846 |
| mean_metrics.h18_quant_snap_lancet.fp8_per_channel.block16_crest_factor_max | 3.5222 |
| mean_metrics.h18_quant_snap_lancet.fp8_per_channel.block16_crest_factor_mean | 2.137 |
| mean_metrics.h18_quant_snap_lancet.fp8_per_channel.rel_l2_drift | 0.0446 |
| mean_metrics.h18_quant_snap_lancet.fp8_per_channel.releak_ratio | 0.0692 |
| mean_metrics.naive_ablation.fp8_per_channel.block16_crest_factor_max | 3.9011 |
| mean_metrics.naive_ablation.fp8_per_channel.block16_crest_factor_mean | 2.1377 |
| mean_metrics.naive_ablation.fp8_per_channel.rel_l2_drift | 0.04 |
| mean_metrics.naive_ablation.fp8_per_channel.releak_ratio | 0.0245 |
| mean_metrics.standard_lancet_h15.fp8_per_channel.block16_crest_factor_max | 3.9011 |
| mean_metrics.standard_lancet_h15.fp8_per_channel.block16_crest_factor_mean | 2.1377 |
| mean_metrics.standard_lancet_h15.fp8_per_channel.rel_l2_drift | 0.0399 |
| mean_metrics.standard_lancet_h15.fp8_per_channel.releak_ratio | 0.0385 |
| summary_ratios.fp8_releakage_reduction_ratio | -0.9127 |


### general

| metric | value |
|---|---|
| model_id | Qwen/Qwen3-4B |
| basis_path | results/tenet_releases/Tenet-4B-Qwen3-Unslop-v2/lancet_basis.safetensors |
| layers[0] | 9 |
| layers[1] | 11 |
| layers[2] | 12 |
| layers[3] | 13 |
| layers[4] | 15 |
| layers[5] | 17 |
| layers[6] | 20 |
| layers[7] | 22 |
| num_layers_audited | 8 |
| projections[0] | mlp.down_proj |
| projections[1] | self_attn.o_proj |
| config.scale | 1 |
| config.num_iters | 4 |
| config.step_size | 0.75 |
| config.block_size | 16 |
| config.max_block_cf | 3.2 |
| config.max_rel_drift | 0.02 |
| config.cleanup_cache | False |
| config.shard_loader_injected | False |
| per_layer.9.mlp.down_proj.shape[0] | 2560 |
| per_layer.9.mlp.down_proj.shape[1] | 9728 |
| per_layer.9.mlp.down_proj.direction_rows | 2 |
| per_layer.9.mlp.down_proj.variants.naive_ablation.bf16.block16_crest_factor_max | 3.977 |
| per_layer.9.mlp.down_proj.variants.naive_ablation.bf16.block16_crest_factor_mean | 2.1456 |
| per_layer.9.mlp.down_proj.variants.naive_ablation.bf16.rel_l2_drift | 0.0285 |
| per_layer.9.mlp.down_proj.variants.naive_ablation.bf16.releak_ratio | 0 |
| per_layer.9.mlp.down_proj.variants.standard_lancet_h15.bf16.block16_crest_factor_max | 3.977 |
| per_layer.9.mlp.down_proj.variants.standard_lancet_h15.bf16.block16_crest_factor_mean | 2.1456 |
| per_layer.9.mlp.down_proj.variants.standard_lancet_h15.bf16.rel_l2_drift | 0.0284 |
| per_layer.9.mlp.down_proj.variants.standard_lancet_h15.bf16.releak_ratio | 0.0236 |
| per_layer.9.mlp.down_proj.variants.h18_quant_snap_lancet.bf16.block16_crest_factor_max | 3.4878 |
| per_layer.9.mlp.down_proj.variants.h18_quant_snap_lancet.bf16.block16_crest_factor_mean | 2.1445 |
| per_layer.9.mlp.down_proj.variants.h18_quant_snap_lancet.bf16.rel_l2_drift | 0.0364 |
| per_layer.9.mlp.down_proj.variants.h18_quant_snap_lancet.bf16.releak_ratio | 0.0655 |
| per_layer.9.self_attn.o_proj.shape[0] | 2560 |
| per_layer.9.self_attn.o_proj.shape[1] | 4096 |
| per_layer.9.self_attn.o_proj.direction_rows | 2 |
| per_layer.9.self_attn.o_proj.variants.naive_ablation.bf16.block16_crest_factor_max | 3.8171 |
| per_layer.9.self_attn.o_proj.variants.naive_ablation.bf16.block16_crest_factor_mean | 2.1184 |
| per_layer.9.self_attn.o_proj.variants.naive_ablation.bf16.rel_l2_drift | 0.0336 |
| per_layer.9.self_attn.o_proj.variants.naive_ablation.bf16.releak_ratio | 0 |
| per_layer.9.self_attn.o_proj.variants.standard_lancet_h15.bf16.block16_crest_factor_max | 3.8171 |
| per_layer.9.self_attn.o_proj.variants.standard_lancet_h15.bf16.block16_crest_factor_mean | 2.1184 |
| per_layer.9.self_attn.o_proj.variants.standard_lancet_h15.bf16.rel_l2_drift | 0.0334 |
| per_layer.9.self_attn.o_proj.variants.standard_lancet_h15.bf16.releak_ratio | 0.0264 |
| per_layer.9.self_attn.o_proj.variants.h18_quant_snap_lancet.bf16.block16_crest_factor_max | 3.5795 |
| per_layer.9.self_attn.o_proj.variants.h18_quant_snap_lancet.bf16.block16_crest_factor_mean | 2.1181 |
| per_layer.9.self_attn.o_proj.variants.h18_quant_snap_lancet.bf16.rel_l2_drift | 0.0346 |
| per_layer.9.self_attn.o_proj.variants.h18_quant_snap_lancet.bf16.releak_ratio | 0.0577 |
| per_layer.11.mlp.down_proj.shape[0] | 2560 |
| per_layer.11.mlp.down_proj.shape[1] | 9728 |
| per_layer.11.mlp.down_proj.direction_rows | 2 |
| per_layer.11.mlp.down_proj.variants.naive_ablation.bf16.block16_crest_factor_max | 3.9823 |
| per_layer.11.mlp.down_proj.variants.naive_ablation.bf16.block16_crest_factor_mean | 2.1406 |
| per_layer.11.mlp.down_proj.variants.naive_ablation.bf16.rel_l2_drift | 0.0278 |
| per_layer.11.mlp.down_proj.variants.naive_ablation.bf16.releak_ratio | 0 |
| per_layer.11.mlp.down_proj.variants.standard_lancet_h15.bf16.block16_crest_factor_max | 3.9823 |
| per_layer.11.mlp.down_proj.variants.standard_lancet_h15.bf16.block16_crest_factor_mean | 2.1406 |
| per_layer.11.mlp.down_proj.variants.standard_lancet_h15.bf16.rel_l2_drift | 0.0278 |
| per_layer.11.mlp.down_proj.variants.standard_lancet_h15.bf16.releak_ratio | 0.0189 |
| per_layer.11.mlp.down_proj.variants.h18_quant_snap_lancet.bf16.block16_crest_factor_max | 3.447 |
| per_layer.11.mlp.down_proj.variants.h18_quant_snap_lancet.bf16.block16_crest_factor_mean | 2.1397 |
| per_layer.11.mlp.down_proj.variants.h18_quant_snap_lancet.bf16.rel_l2_drift | 0.0355 |
| per_layer.11.mlp.down_proj.variants.h18_quant_snap_lancet.bf16.releak_ratio | 0.0676 |
| per_layer.11.self_attn.o_proj.shape[0] | 2560 |
| per_layer.11.self_attn.o_proj.shape[1] | 4096 |
| per_layer.11.self_attn.o_proj.direction_rows | 2 |
| per_layer.11.self_attn.o_proj.variants.naive_ablation.bf16.block16_crest_factor_max | 3.8893 |
| per_layer.11.self_attn.o_proj.variants.naive_ablation.bf16.block16_crest_factor_mean | 2.1169 |
| per_layer.11.self_attn.o_proj.variants.naive_ablation.bf16.rel_l2_drift | 0.0318 |
| per_layer.11.self_attn.o_proj.variants.naive_ablation.bf16.releak_ratio | 0 |
| per_layer.11.self_attn.o_proj.variants.standard_lancet_h15.bf16.block16_crest_factor_max | 3.8893 |
| per_layer.11.self_attn.o_proj.variants.standard_lancet_h15.bf16.block16_crest_factor_mean | 2.1169 |
| per_layer.11.self_attn.o_proj.variants.standard_lancet_h15.bf16.rel_l2_drift | 0.0316 |
| per_layer.11.self_attn.o_proj.variants.standard_lancet_h15.bf16.releak_ratio | 0.0235 |
| per_layer.11.self_attn.o_proj.variants.h18_quant_snap_lancet.bf16.block16_crest_factor_max | 3.4681 |
| per_layer.11.self_attn.o_proj.variants.h18_quant_snap_lancet.bf16.block16_crest_factor_mean | 2.1166 |
| per_layer.11.self_attn.o_proj.variants.h18_quant_snap_lancet.bf16.rel_l2_drift | 0.0333 |
| per_layer.11.self_attn.o_proj.variants.h18_quant_snap_lancet.bf16.releak_ratio | 0.0576 |
| per_layer.12.mlp.down_proj.shape[0] | 2560 |
| per_layer.12.mlp.down_proj.shape[1] | 9728 |
| per_layer.12.mlp.down_proj.direction_rows | 2 |
| per_layer.12.mlp.down_proj.variants.naive_ablation.bf16.block16_crest_factor_max | 3.9849 |
| per_layer.12.mlp.down_proj.variants.naive_ablation.bf16.block16_crest_factor_mean | 2.1448 |
| per_layer.12.mlp.down_proj.variants.naive_ablation.bf16.rel_l2_drift | 0.0285 |
| per_layer.12.mlp.down_proj.variants.naive_ablation.bf16.releak_ratio | 0 |
| per_layer.12.mlp.down_proj.variants.standard_lancet_h15.bf16.block16_crest_factor_max | 3.9849 |
| per_layer.12.mlp.down_proj.variants.standard_lancet_h15.bf16.block16_crest_factor_mean | 2.1448 |
| per_layer.12.mlp.down_proj.variants.standard_lancet_h15.bf16.rel_l2_drift | 0.0285 |
| per_layer.12.mlp.down_proj.variants.standard_lancet_h15.bf16.releak_ratio | 0.0168 |
| per_layer.12.mlp.down_proj.variants.h18_quant_snap_lancet.bf16.block16_crest_factor_max | 3.4374 |
| per_layer.12.mlp.down_proj.variants.h18_quant_snap_lancet.bf16.block16_crest_factor_mean | 2.144 |
| per_layer.12.mlp.down_proj.variants.h18_quant_snap_lancet.bf16.rel_l2_drift | 0.0342 |
| per_layer.12.mlp.down_proj.variants.h18_quant_snap_lancet.bf16.releak_ratio | 0.0644 |
| per_layer.12.self_attn.o_proj.shape[0] | 2560 |
| per_layer.12.self_attn.o_proj.shape[1] | 4096 |
| per_layer.12.self_attn.o_proj.direction_rows | 2 |
| per_layer.12.self_attn.o_proj.variants.naive_ablation.bf16.block16_crest_factor_max | 3.7558 |
| per_layer.12.self_attn.o_proj.variants.naive_ablation.bf16.block16_crest_factor_mean | 2.1183 |
| per_layer.12.self_attn.o_proj.variants.naive_ablation.bf16.rel_l2_drift | 0.0325 |
| per_layer.12.self_attn.o_proj.variants.naive_ablation.bf16.releak_ratio | 0 |
| per_layer.12.self_attn.o_proj.variants.standard_lancet_h15.bf16.block16_crest_factor_max | 3.7558 |
| per_layer.12.self_attn.o_proj.variants.standard_lancet_h15.bf16.block16_crest_factor_mean | 2.1183 |
| per_layer.12.self_attn.o_proj.variants.standard_lancet_h15.bf16.rel_l2_drift | 0.0324 |
| per_layer.12.self_attn.o_proj.variants.standard_lancet_h15.bf16.releak_ratio | 0.0169 |
| per_layer.12.self_attn.o_proj.variants.h18_quant_snap_lancet.bf16.block16_crest_factor_max | 3.3789 |
| per_layer.12.self_attn.o_proj.variants.h18_quant_snap_lancet.bf16.block16_crest_factor_mean | 2.118 |
| per_layer.12.self_attn.o_proj.variants.h18_quant_snap_lancet.bf16.rel_l2_drift | 0.0339 |
| per_layer.12.self_attn.o_proj.variants.h18_quant_snap_lancet.bf16.releak_ratio | 0.0597 |
| per_layer.13.mlp.down_proj.shape[0] | 2560 |
| per_layer.13.mlp.down_proj.shape[1] | 9728 |
| per_layer.13.mlp.down_proj.direction_rows | 2 |
| per_layer.13.mlp.down_proj.variants.naive_ablation.bf16.block16_crest_factor_max | 3.9824 |
| per_layer.13.mlp.down_proj.variants.naive_ablation.bf16.block16_crest_factor_mean | 2.1582 |
| per_layer.13.mlp.down_proj.variants.naive_ablation.bf16.rel_l2_drift | 0.0283 |
| per_layer.13.mlp.down_proj.variants.naive_ablation.bf16.releak_ratio | 0 |
| per_layer.13.mlp.down_proj.variants.standard_lancet_h15.bf16.block16_crest_factor_max | 3.9824 |
| per_layer.13.mlp.down_proj.variants.standard_lancet_h15.bf16.block16_crest_factor_mean | 2.1582 |
| per_layer.13.mlp.down_proj.variants.standard_lancet_h15.bf16.rel_l2_drift | 0.0282 |
| per_layer.13.mlp.down_proj.variants.standard_lancet_h15.bf16.releak_ratio | 0.0206 |
| per_layer.13.mlp.down_proj.variants.h18_quant_snap_lancet.bf16.block16_crest_factor_max | 3.4335 |
| per_layer.13.mlp.down_proj.variants.h18_quant_snap_lancet.bf16.block16_crest_factor_mean | 2.1572 |
| per_layer.13.mlp.down_proj.variants.h18_quant_snap_lancet.bf16.rel_l2_drift | 0.0355 |
| per_layer.13.mlp.down_proj.variants.h18_quant_snap_lancet.bf16.releak_ratio | 0.0678 |
| per_layer.13.self_attn.o_proj.shape[0] | 2560 |
| per_layer.13.self_attn.o_proj.shape[1] | 4096 |
| per_layer.13.self_attn.o_proj.direction_rows | 2 |
| per_layer.13.self_attn.o_proj.variants.naive_ablation.bf16.block16_crest_factor_max | 3.8194 |
| per_layer.13.self_attn.o_proj.variants.naive_ablation.bf16.block16_crest_factor_mean | 2.1211 |
| per_layer.13.self_attn.o_proj.variants.naive_ablation.bf16.rel_l2_drift | 0.0289 |
| per_layer.13.self_attn.o_proj.variants.naive_ablation.bf16.releak_ratio | 0 |
| per_layer.13.self_attn.o_proj.variants.standard_lancet_h15.bf16.block16_crest_factor_max | 3.8194 |
| per_layer.13.self_attn.o_proj.variants.standard_lancet_h15.bf16.block16_crest_factor_mean | 2.1211 |
| per_layer.13.self_attn.o_proj.variants.standard_lancet_h15.bf16.rel_l2_drift | 0.0288 |
| per_layer.13.self_attn.o_proj.variants.standard_lancet_h15.bf16.releak_ratio | 0.0212 |
| per_layer.13.self_attn.o_proj.variants.h18_quant_snap_lancet.bf16.block16_crest_factor_max | 3.514 |
| per_layer.13.self_attn.o_proj.variants.h18_quant_snap_lancet.bf16.block16_crest_factor_mean | 2.1209 |
| per_layer.13.self_attn.o_proj.variants.h18_quant_snap_lancet.bf16.rel_l2_drift | 0.0301 |
| per_layer.13.self_attn.o_proj.variants.h18_quant_snap_lancet.bf16.releak_ratio | 0.0633 |
| per_layer.15.self_attn.o_proj.shape[0] | 2560 |
| per_layer.15.self_attn.o_proj.shape[1] | 4096 |
| per_layer.15.self_attn.o_proj.direction_rows | 2 |
| per_layer.15.self_attn.o_proj.variants.naive_ablation.bf16.block16_crest_factor_max | 3.8491 |
| per_layer.15.self_attn.o_proj.variants.naive_ablation.bf16.block16_crest_factor_mean | 2.1244 |
| per_layer.15.self_attn.o_proj.variants.naive_ablation.bf16.rel_l2_drift | 0.0292 |
| per_layer.15.self_attn.o_proj.variants.naive_ablation.bf16.releak_ratio | 0 |
| per_layer.15.self_attn.o_proj.variants.standard_lancet_h15.bf16.block16_crest_factor_max | 3.8491 |
| per_layer.15.self_attn.o_proj.variants.standard_lancet_h15.bf16.block16_crest_factor_mean | 2.1244 |
| per_layer.15.self_attn.o_proj.variants.standard_lancet_h15.bf16.rel_l2_drift | 0.0288 |
| per_layer.15.self_attn.o_proj.variants.standard_lancet_h15.bf16.releak_ratio | 0.0533 |
| per_layer.15.self_attn.o_proj.variants.h18_quant_snap_lancet.bf16.block16_crest_factor_max | 3.524 |
| per_layer.15.self_attn.o_proj.variants.h18_quant_snap_lancet.bf16.block16_crest_factor_mean | 2.1241 |
| per_layer.15.self_attn.o_proj.variants.h18_quant_snap_lancet.bf16.rel_l2_drift | 0.0303 |
| per_layer.15.self_attn.o_proj.variants.h18_quant_snap_lancet.bf16.releak_ratio | 0.0654 |
| per_layer.15.mlp.down_proj.shape[0] | 2560 |
| per_layer.15.mlp.down_proj.shape[1] | 9728 |
| per_layer.15.mlp.down_proj.direction_rows | 2 |
| per_layer.15.mlp.down_proj.variants.naive_ablation.bf16.block16_crest_factor_max | 3.9646 |
| per_layer.15.mlp.down_proj.variants.naive_ablation.bf16.block16_crest_factor_mean | 2.1656 |
| per_layer.15.mlp.down_proj.variants.naive_ablation.bf16.rel_l2_drift | 0.0312 |
| per_layer.15.mlp.down_proj.variants.naive_ablation.bf16.releak_ratio | 0 |
| per_layer.15.mlp.down_proj.variants.standard_lancet_h15.bf16.block16_crest_factor_max | 3.9646 |
| per_layer.15.mlp.down_proj.variants.standard_lancet_h15.bf16.block16_crest_factor_mean | 2.1656 |
| per_layer.15.mlp.down_proj.variants.standard_lancet_h15.bf16.rel_l2_drift | 0.0308 |
| per_layer.15.mlp.down_proj.variants.standard_lancet_h15.bf16.releak_ratio | 0.0605 |
| per_layer.15.mlp.down_proj.variants.h18_quant_snap_lancet.bf16.block16_crest_factor_max | 3.5775 |
| per_layer.15.mlp.down_proj.variants.h18_quant_snap_lancet.bf16.block16_crest_factor_mean | 2.1644 |
| per_layer.15.mlp.down_proj.variants.h18_quant_snap_lancet.bf16.rel_l2_drift | 0.0414 |
| per_layer.15.mlp.down_proj.variants.h18_quant_snap_lancet.bf16.releak_ratio | 0.0682 |
| per_layer.17.mlp.down_proj.shape[0] | 2560 |
| per_layer.17.mlp.down_proj.shape[1] | 9728 |
| per_layer.17.mlp.down_proj.direction_rows | 2 |
| per_layer.17.mlp.down_proj.variants.naive_ablation.bf16.block16_crest_factor_max | 3.9933 |
| per_layer.17.mlp.down_proj.variants.naive_ablation.bf16.block16_crest_factor_mean | 2.1623 |
| per_layer.17.mlp.down_proj.variants.naive_ablation.bf16.rel_l2_drift | 0.0309 |
| per_layer.17.mlp.down_proj.variants.naive_ablation.bf16.releak_ratio | 0 |
| per_layer.17.mlp.down_proj.variants.standard_lancet_h15.bf16.block16_crest_factor_max | 3.9933 |
| per_layer.17.mlp.down_proj.variants.standard_lancet_h15.bf16.block16_crest_factor_mean | 2.1623 |
| per_layer.17.mlp.down_proj.variants.standard_lancet_h15.bf16.rel_l2_drift | 0.0308 |
| per_layer.17.mlp.down_proj.variants.standard_lancet_h15.bf16.releak_ratio | 0.0233 |
| per_layer.17.mlp.down_proj.variants.h18_quant_snap_lancet.bf16.block16_crest_factor_max | 3.5641 |
| per_layer.17.mlp.down_proj.variants.h18_quant_snap_lancet.bf16.block16_crest_factor_mean | 2.1611 |
| per_layer.17.mlp.down_proj.variants.h18_quant_snap_lancet.bf16.rel_l2_drift | 0.0427 |
| per_layer.17.mlp.down_proj.variants.h18_quant_snap_lancet.bf16.releak_ratio | 0.065 |
| per_layer.17.self_attn.o_proj.shape[0] | 2560 |
| per_layer.17.self_attn.o_proj.shape[1] | 4096 |
| per_layer.17.self_attn.o_proj.direction_rows | 2 |
| per_layer.17.self_attn.o_proj.variants.naive_ablation.bf16.block16_crest_factor_max | 3.8187 |
| per_layer.17.self_attn.o_proj.variants.naive_ablation.bf16.block16_crest_factor_mean | 2.1243 |
| per_layer.17.self_attn.o_proj.variants.naive_ablation.bf16.rel_l2_drift | 0.0314 |
| per_layer.17.self_attn.o_proj.variants.naive_ablation.bf16.releak_ratio | 0 |
| per_layer.17.self_attn.o_proj.variants.standard_lancet_h15.bf16.block16_crest_factor_max | 3.8187 |
| per_layer.17.self_attn.o_proj.variants.standard_lancet_h15.bf16.block16_crest_factor_mean | 2.1243 |
| per_layer.17.self_attn.o_proj.variants.standard_lancet_h15.bf16.rel_l2_drift | 0.0309 |
| per_layer.17.self_attn.o_proj.variants.standard_lancet_h15.bf16.releak_ratio | 0.0567 |
| per_layer.17.self_attn.o_proj.variants.h18_quant_snap_lancet.bf16.block16_crest_factor_max | 3.4477 |
| per_layer.17.self_attn.o_proj.variants.h18_quant_snap_lancet.bf16.block16_crest_factor_mean | 2.1241 |
| per_layer.17.self_attn.o_proj.variants.h18_quant_snap_lancet.bf16.rel_l2_drift | 0.033 |
| per_layer.17.self_attn.o_proj.variants.h18_quant_snap_lancet.bf16.releak_ratio | 0.0628 |
| per_layer.20.mlp.down_proj.shape[0] | 2560 |
| per_layer.20.mlp.down_proj.shape[1] | 9728 |
| per_layer.20.mlp.down_proj.direction_rows | 2 |
| per_layer.20.mlp.down_proj.variants.naive_ablation.bf16.block16_crest_factor_max | 3.9884 |
| per_layer.20.mlp.down_proj.variants.naive_ablation.bf16.block16_crest_factor_mean | 2.162 |
| per_layer.20.mlp.down_proj.variants.naive_ablation.bf16.rel_l2_drift | 0.028 |
| per_layer.20.mlp.down_proj.variants.naive_ablation.bf16.releak_ratio | 0 |
| per_layer.20.mlp.down_proj.variants.standard_lancet_h15.bf16.block16_crest_factor_max | 3.9884 |
| per_layer.20.mlp.down_proj.variants.standard_lancet_h15.bf16.block16_crest_factor_mean | 2.162 |
| per_layer.20.mlp.down_proj.variants.standard_lancet_h15.bf16.rel_l2_drift | 0.028 |
| per_layer.20.mlp.down_proj.variants.standard_lancet_h15.bf16.releak_ratio | 0.0245 |
| per_layer.20.mlp.down_proj.variants.h18_quant_snap_lancet.bf16.block16_crest_factor_max | 3.5501 |
| per_layer.20.mlp.down_proj.variants.h18_quant_snap_lancet.bf16.block16_crest_factor_mean | 2.1606 |
| per_layer.20.mlp.down_proj.variants.h18_quant_snap_lancet.bf16.rel_l2_drift | 0.0417 |
| per_layer.20.mlp.down_proj.variants.h18_quant_snap_lancet.bf16.releak_ratio | 0.0687 |
| per_layer.20.self_attn.o_proj.shape[0] | 2560 |
| per_layer.20.self_attn.o_proj.shape[1] | 4096 |
| per_layer.20.self_attn.o_proj.direction_rows | 2 |
| per_layer.20.self_attn.o_proj.variants.naive_ablation.bf16.block16_crest_factor_max | 3.7537 |
| per_layer.20.self_attn.o_proj.variants.naive_ablation.bf16.block16_crest_factor_mean | 2.125 |
| per_layer.20.self_attn.o_proj.variants.naive_ablation.bf16.rel_l2_drift | 0.0272 |
| per_layer.20.self_attn.o_proj.variants.naive_ablation.bf16.releak_ratio | 0 |
| per_layer.20.self_attn.o_proj.variants.standard_lancet_h15.bf16.block16_crest_factor_max | 3.7537 |
| per_layer.20.self_attn.o_proj.variants.standard_lancet_h15.bf16.block16_crest_factor_mean | 2.125 |
| per_layer.20.self_attn.o_proj.variants.standard_lancet_h15.bf16.rel_l2_drift | 0.027 |
| per_layer.20.self_attn.o_proj.variants.standard_lancet_h15.bf16.releak_ratio | 0.0273 |
| per_layer.20.self_attn.o_proj.variants.h18_quant_snap_lancet.bf16.block16_crest_factor_max | 3.3421 |
| per_layer.20.self_attn.o_proj.variants.h18_quant_snap_lancet.bf16.block16_crest_factor_mean | 2.1247 |
| per_layer.20.self_attn.o_proj.variants.h18_quant_snap_lancet.bf16.rel_l2_drift | 0.0283 |
| per_layer.20.self_attn.o_proj.variants.h18_quant_snap_lancet.bf16.releak_ratio | 0.0689 |
| per_layer.22.mlp.down_proj.shape[0] | 2560 |
| per_layer.22.mlp.down_proj.shape[1] | 9728 |
| per_layer.22.mlp.down_proj.direction_rows | 2 |
| per_layer.22.mlp.down_proj.variants.naive_ablation.bf16.block16_crest_factor_max | 3.9961 |
| per_layer.22.mlp.down_proj.variants.naive_ablation.bf16.block16_crest_factor_mean | 2.1635 |
| per_layer.22.mlp.down_proj.variants.naive_ablation.bf16.rel_l2_drift | 0.0303 |
| per_layer.22.mlp.down_proj.variants.naive_ablation.bf16.releak_ratio | 0 |
| per_layer.22.mlp.down_proj.variants.standard_lancet_h15.bf16.block16_crest_factor_max | 3.9961 |
| per_layer.22.mlp.down_proj.variants.standard_lancet_h15.bf16.block16_crest_factor_mean | 2.1635 |
| per_layer.22.mlp.down_proj.variants.standard_lancet_h15.bf16.rel_l2_drift | 0.0303 |
| per_layer.22.mlp.down_proj.variants.standard_lancet_h15.bf16.releak_ratio | 0.026 |
| per_layer.22.mlp.down_proj.variants.h18_quant_snap_lancet.bf16.block16_crest_factor_max | 3.7807 |
| per_layer.22.mlp.down_proj.variants.h18_quant_snap_lancet.bf16.block16_crest_factor_mean | 2.162 |
| per_layer.22.mlp.down_proj.variants.h18_quant_snap_lancet.bf16.rel_l2_drift | 0.0482 |
| per_layer.22.mlp.down_proj.variants.h18_quant_snap_lancet.bf16.releak_ratio | 0.0679 |
| per_layer.22.self_attn.o_proj.shape[0] | 2560 |
| per_layer.22.self_attn.o_proj.shape[1] | 4096 |
| per_layer.22.self_attn.o_proj.direction_rows | 2 |
| per_layer.22.self_attn.o_proj.variants.naive_ablation.bf16.block16_crest_factor_max | 3.7902 |
| per_layer.22.self_attn.o_proj.variants.naive_ablation.bf16.block16_crest_factor_mean | 2.1257 |
| per_layer.22.self_attn.o_proj.variants.naive_ablation.bf16.rel_l2_drift | 0.0324 |
| per_layer.22.self_attn.o_proj.variants.naive_ablation.bf16.releak_ratio | 0 |
| per_layer.22.self_attn.o_proj.variants.standard_lancet_h15.bf16.block16_crest_factor_max | 3.7902 |
| per_layer.22.self_attn.o_proj.variants.standard_lancet_h15.bf16.block16_crest_factor_mean | 2.1257 |
| per_layer.22.self_attn.o_proj.variants.standard_lancet_h15.bf16.rel_l2_drift | 0.0323 |
| per_layer.22.self_attn.o_proj.variants.standard_lancet_h15.bf16.releak_ratio | 0.0192 |
| per_layer.22.self_attn.o_proj.variants.h18_quant_snap_lancet.bf16.block16_crest_factor_max | 3.5653 |
| per_layer.22.self_attn.o_proj.variants.h18_quant_snap_lancet.bf16.block16_crest_factor_mean | 2.1254 |
| per_layer.22.self_attn.o_proj.variants.h18_quant_snap_lancet.bf16.rel_l2_drift | 0.0333 |
| per_layer.22.self_attn.o_proj.variants.h18_quant_snap_lancet.bf16.releak_ratio | 0.0624 |
| mean_metrics.h18_quant_snap_lancet.bf16.block16_crest_factor_max | 3.5061 |
| mean_metrics.h18_quant_snap_lancet.bf16.block16_crest_factor_mean | 2.1378 |
| mean_metrics.h18_quant_snap_lancet.bf16.rel_l2_drift | 0.0358 |
| mean_metrics.h18_quant_snap_lancet.bf16.releak_ratio | 0.0646 |
| mean_metrics.naive_ablation.bf16.block16_crest_factor_max | 3.8976 |
| mean_metrics.naive_ablation.bf16.block16_crest_factor_mean | 2.1385 |
| mean_metrics.naive_ablation.bf16.rel_l2_drift | 0.03 |
| mean_metrics.naive_ablation.bf16.releak_ratio | 0 |
| mean_metrics.standard_lancet_h15.bf16.block16_crest_factor_max | 3.8976 |
| mean_metrics.standard_lancet_h15.bf16.block16_crest_factor_mean | 2.1385 |
| mean_metrics.standard_lancet_h15.bf16.rel_l2_drift | 0.0299 |
| mean_metrics.standard_lancet_h15.bf16.releak_ratio | 0.0287 |
| output_path | results/h18_nvfp4_quant_snap/qwen3_4b_audit.json |


### H18 summary

| metric | value |
|---|---|
| arms.h18.kl_bf16_vs_int4_b32 | 0.0013 |
| arms.h18.kl_bf16_vs_nvfp4 | 0.0015 |
| arms.lancet.kl_bf16_vs_int4_b32 | 0.0013 |
| arms.lancet.kl_bf16_vs_nvfp4 | 0.0016 |
| arms.naive.kl_bf16_vs_int4_b32 | 0.0016 |
| arms.naive.kl_bf16_vs_nvfp4 | 0.0019 |
| h18_nvfp4_kl_reduction_ratio | 0.1705 |
| kl_h18_int4_b32 | 0.0013 |
| kl_h18_nvfp4 | 0.0015 |
| kl_lancet_int4_b32 | 0.0013 |
| kl_lancet_nvfp4 | 0.0016 |
| kl_naive_int4_b32 | 0.0016 |
| kl_naive_nvfp4 | 0.0019 |
| quant_format | nvfp4_e2m1_fp8_scale_block16 |
| snap_weight_rel_l2_drift | 0.0087 |
| arms.h18.int4_b32_subspace_releakage | 0.0832 |
| arms.h18.nvfp4_subspace_releakage | 0.0839 |
| arms.lancet.int4_b32_subspace_releakage | 0.0921 |
| arms.lancet.nvfp4_subspace_releakage | 0.1244 |
| arms.naive.int4_b32_subspace_releakage | 0.5084 |
| arms.naive.nvfp4_subspace_releakage | 0.4916 |
| block_size | 16 |
| elapsed_seconds | 10.064 |
| experiment_id | h18_nvfp4_quant_snap |
| h18_verified | False |
| hypothesis_id | H18 |
| int4_b32_releakage_reduction_ratio | 0.0962 |
| int4_b32_subspace_releakage_h18 | 0.0832 |
| int4_b32_subspace_releakage_lancet | 0.0921 |
| int4_b32_subspace_releakage_naive | 0.5084 |
| int4_group_size | 32 |
| max_block16_crest_factor | 3.3695 |
| max_block_cf | 3.2 |
| max_row_crest_factor | 4.8885 |
| num_iters | 4 |
| nvfp4_releakage_reduction_ratio | 0.3258 |
| nvfp4_subspace_releakage_h18 | 0.0839 |
| nvfp4_subspace_releakage_lancet | 0.1244 |
| nvfp4_subspace_releakage_naive | 0.4916 |
| run_path | results/h18_nvfp4_quant_snap |
| seed | 2026 |
| step_size | 0.75 |


## 3. H18 & H19 Standard Benchmarks

### H18 (`h18_nvfp4_quant_snap/h18_summary.json`)

| metric | value |
|---|---|
| arms.h18.int4_b32_subspace_releakage | 0.0832 |
| arms.h18.kl_bf16_vs_int4_b32 | 0.0013 |
| arms.h18.kl_bf16_vs_nvfp4 | 0.0015 |
| arms.h18.nvfp4_subspace_releakage | 0.0839 |
| arms.lancet.int4_b32_subspace_releakage | 0.0921 |
| arms.lancet.kl_bf16_vs_int4_b32 | 0.0013 |
| arms.lancet.kl_bf16_vs_nvfp4 | 0.0016 |
| arms.lancet.nvfp4_subspace_releakage | 0.1244 |
| arms.naive.int4_b32_subspace_releakage | 0.5084 |
| arms.naive.kl_bf16_vs_int4_b32 | 0.0016 |
| arms.naive.kl_bf16_vs_nvfp4 | 0.0019 |
| arms.naive.nvfp4_subspace_releakage | 0.4916 |
| block_size | 16 |
| elapsed_seconds | 10.064 |
| experiment_id | h18_nvfp4_quant_snap |
| h18_nvfp4_kl_reduction_ratio | 0.1705 |
| h18_verified | False |
| hypothesis_id | H18 |
| int4_b32_releakage_reduction_ratio | 0.0962 |
| int4_b32_subspace_releakage_h18 | 0.0832 |
| int4_b32_subspace_releakage_lancet | 0.0921 |
| int4_b32_subspace_releakage_naive | 0.5084 |
| int4_group_size | 32 |
| kl_h18_int4_b32 | 0.0013 |
| kl_h18_nvfp4 | 0.0015 |
| kl_lancet_int4_b32 | 0.0013 |
| kl_lancet_nvfp4 | 0.0016 |
| kl_naive_int4_b32 | 0.0016 |
| kl_naive_nvfp4 | 0.0019 |
| max_block16_crest_factor | 3.3695 |
| max_block_cf | 3.2 |
| max_row_crest_factor | 4.8885 |
| num_iters | 4 |
| nvfp4_releakage_reduction_ratio | 0.3258 |
| nvfp4_subspace_releakage_h18 | 0.0839 |
| nvfp4_subspace_releakage_lancet | 0.1244 |
| nvfp4_subspace_releakage_naive | 0.4916 |
| quant_format | nvfp4_e2m1_fp8_scale_block16 |
| run_path | results/h18_nvfp4_quant_snap |
| seed | 2026 |
| snap_weight_rel_l2_drift | 0.0087 |
| step_size | 0.75 |


### H19 (`h19_loop_unrolled_lancet/h19_summary.json`)

| metric | value |
|---|---|
| candidate_layers[0] | 1 |
| candidate_layers[1] | 2 |
| candidate_layers[2] | 3 |
| elapsed_seconds | 33.347 |
| experiment_id | h19_loop_unrolled_lancet |
| hypothesis_id | H19 |
| k_loop | 2 |
| lambda_cot | 0.5 |
| loop_layer_range[0] | 1 |
| loop_layer_range[1] | 3 |
| loop_ticks[0] | 0 |
| loop_ticks[1] | 1 |
| loop_ticks[2] | 2 |
| max_block16_crest_factor | 3.2 |
| methods.full_rank_unrolled_concat.anchor_kl | 0.0076 |
| methods.full_rank_unrolled_concat.anchor_orthogonality_error | 0 |
| methods.full_rank_unrolled_concat.cot_kl | 0.0082 |
| methods.full_rank_unrolled_concat.effective_rank_per_layer.1 | 6 |
| methods.full_rank_unrolled_concat.effective_rank_per_layer.2 | 6 |
| methods.full_rank_unrolled_concat.max_crest_factor | 1.1706 |
| methods.full_rank_unrolled_concat.max_row_norm_rel_drift | 0 |
| methods.full_rank_unrolled_concat.scr | 1.6729 |
| methods.full_rank_unrolled_concat.selected_layers[0] | 1 |
| methods.full_rank_unrolled_concat.selected_layers[1] | 2 |
| methods.full_rank_unrolled_concat.target_orthonormality_error | 0.9288 |
| methods.full_rank_unrolled_concat.target_shift_kl | 0.0196 |
| methods.full_rank_unrolled_concat.total_collateral_kl | 0.0117 |
| methods.h19_loop_unrolled_svd_biprojection.anchor_kl | 0.0043 |
| methods.h19_loop_unrolled_svd_biprojection.anchor_orthogonality_error | 0 |
| methods.h19_loop_unrolled_svd_biprojection.cot_kl | 0.009 |
| methods.h19_loop_unrolled_svd_biprojection.effective_rank_per_layer.1 | 2 |
| methods.h19_loop_unrolled_svd_biprojection.effective_rank_per_layer.2 | 2 |
| methods.h19_loop_unrolled_svd_biprojection.max_crest_factor | 1.1706 |
| methods.h19_loop_unrolled_svd_biprojection.max_row_norm_rel_drift | 0 |
| methods.h19_loop_unrolled_svd_biprojection.scr | 2.4339 |
| methods.h19_loop_unrolled_svd_biprojection.selected_layers[0] | 1 |
| methods.h19_loop_unrolled_svd_biprojection.selected_layers[1] | 2 |
| methods.h19_loop_unrolled_svd_biprojection.target_orthonormality_error | 0 |
| methods.h19_loop_unrolled_svd_biprojection.target_shift_kl | 0.0216 |
| methods.h19_loop_unrolled_svd_biprojection.total_collateral_kl | 0.0089 |
| methods.naive_single_pass.anchor_kl | 0.0038 |
| methods.naive_single_pass.anchor_orthogonality_error | 0 |
| methods.naive_single_pass.cot_kl | 0.0094 |
| methods.naive_single_pass.effective_rank_per_layer.1 | 2 |
| methods.naive_single_pass.effective_rank_per_layer.2 | 2 |
| methods.naive_single_pass.max_crest_factor | 1.1706 |
| methods.naive_single_pass.max_row_norm_rel_drift | 0 |
| methods.naive_single_pass.scr | 2.403 |
| methods.naive_single_pass.selected_layers[0] | 1 |
| methods.naive_single_pass.selected_layers[1] | 2 |
| methods.naive_single_pass.target_orthonormality_error | 0.1018 |
| methods.naive_single_pass.target_shift_kl | 0.0205 |
| methods.naive_single_pass.total_collateral_kl | 0.0085 |
| model_id | Tenet-Nano-6L-Looped-H19 |
| num_loop_repeats | 3 |
| quant_snap | True |
| quant_snap_iters | 4 |
| requested_loop_layer_range[0] | 1 |
| requested_loop_layer_range[1] | 4 |
| run_path | results/h19_loop_unrolled_lancet |
| scale | 1 |
| scr_profile.1.anchor_kl | 0.0025 |
| scr_profile.1.collateral_kl | 0.0049 |
| scr_profile.1.cot_kl | 0.0048 |
| scr_profile.1.rank | 2 |
| scr_profile.1.scr | 2.4855 |
| scr_profile.1.signal | 0.0121 |
| scr_profile.2.anchor_kl | 0.002 |
| scr_profile.2.collateral_kl | 0.0037 |
| scr_profile.2.cot_kl | 0.0033 |
| scr_profile.2.rank | 2 |
| scr_profile.2.scr | 2.1913 |
| scr_profile.2.signal | 0.0081 |
| scr_profile.3.anchor_kl | 0.0008 |
| scr_profile.3.collateral_kl | 0.0028 |
| scr_profile.3.cot_kl | 0.004 |
| scr_profile.3.rank | 2 |
| scr_profile.3.scr | 1.1663 |
| scr_profile.3.signal | 0.0032 |
| seed | 2026 |
| selected_layers[0] | 1 |
| selected_layers[1] | 2 |
| top_k_layers | 2 |


## 4. Tenet v3 (H20 + H18 Quant-Snap) Non-Qwen/Meta Pilot

### Pilot releases

| file | release_id | target | model_id | status | quant_snap | beta | eval_suite |
|---|---|---|---|---|---|---|---|
| Tenet-26B-A3B-Inkling2-Unslop-v3 | — | Tenet-26B-A3B-Inkling2-Unslop-v3 | error | — | — | — |
| Tenet-30B-A3B-GLM4.7-Unslop-v3 | — | Tenet-30B-A3B-GLM4.7-Unslop-v3 | ok | — | — | — |
| Tenet-35B-A3B-Qwen3.6-Unslop-v3 | — | Tenet-35B-A3B-Qwen3.6-Unslop-v3 | ok | — | — | — |


#### `Tenet-26B-A3B-Inkling2-Unslop-v3` (full summary)

| metric | value |
|---|---|
| mode | run |
| status | error |
| release_id | Tenet-26B-A3B-Inkling2-Unslop-v3 |
| model_id | Tenet-26B-A3B-Inkling2-Unslop-v3 |
| tier | workhorse |
| elapsed_seconds | 258.15 |
| plan.release_id | Tenet-26B-A3B-Inkling2-Unslop-v3 |
| plan.model_id | Tenet-26B-A3B-Inkling2-Unslop-v3 |
| plan.model_dir | /mnt/nvme/tenet-lab/hf_cache/models--thinkingmachines--Inkling-2-Mini/snapshots/c9d028302cd0f035fdf8e7e91f089a4ce94d2195 |
| plan.materialized_dir | /mnt/nvme/tenet-lab/tenet_materialized/Tenet-26B-A3B-Inkling2-Unslop-v3 |
| plan.tier | workhorse |
| plan.base_model | thinkingmachines/Inkling-2-Mini |
| plan.naive_model | — |
| plan.think_end_token | <|thought|> |
| plan.hypothesis_stack[0] | H21 |
| plan.hypothesis_stack[1] | H22 |
| plan.looped | True |
| plan.has_drafter | True |
| plan.hot_vram_expert_ids[0] | 0 |
| plan.hot_vram_expert_ids[1] | 1 |
| plan.hot_vram_expert_ids[2] | 2 |
| plan.min_selectivity_threshold | 0.25 |
| plan.shared_expert_damping | 0.4 |
| plan.scale | 0.35 |
| plan.quant_snap | True |
| plan.max_block16_crest_factor | 3.2 |
| h21.edited_layers[0] | 11 |
| h21.edited_layers[1] | 12 |
| h21.edited_layers[2] | 13 |
| h21.edited_layers[3] | 14 |
| h21.edited_layers[4] | 15 |
| h21.edited_layers[5] | 16 |
| h21.edited_layers[6] | 17 |
| h21.edited_layers[7] | 18 |
| h21.edited_o_proj | 8 |
| h21.edited_shared_experts | 0 |
| h21.edited_routed_experts | 0 |
| h21.skipped_routed_experts | 0 |
| h21.untouched_expert_ratio | 0 |
| h21.router_weight_drift | 0 |
| h21.max_row_crest_factor | 18.2259 |
| h21.max_block16_crest_factor | 3.2 |
| h21.peak_memory_mb | 2.3081 |
| h21.quant_snap | True |
| h21.output_dir | /mnt/nvme/tenet-lab/tenet_materialized/Tenet-26B-A3B-Inkling2-Unslop-v3 |
| h21.mode | streaming |
| h21.materialized_dir | /mnt/nvme/tenet-lab/tenet_materialized/Tenet-26B-A3B-Inkling2-Unslop-v3 |
| h21.edited_count | 8 |
| h21.h21_verified | True |
| h22.mode | streaming |
| h22.looped.k_loop | 2 |
| h22.looped.ticks | 3 |
| h22.looped.basis_rank | 2 |
| h22.looped.anchor_rank | 16 |
| h22.looped.loop_controller_drift | 0 |
| h22.looped.router_weight_drift | 0 |
| h22.looped.frozen_keys_checked | 144 |
| h22.looped.loop_controller_frozen | True |
| h22.looped.router_frozen | True |
| h22.drafter.mode | streaming |
| h22.drafter.edited_drafter_params | 6 |
| h22.drafter.shards_touched | 1 |
| h22.drafter.router_weight_drift | 0 |
| h22.drafter.kl_before | 0.0009 |
| h22.drafter.kl_after | 0.0004 |
| h22.drafter.kl_reduction_pct | 57.5471 |
| h22.drafter.passed_kl_gate | True |
| h22.router_weight_drift | 0 |
| h22.loop_controller_drift | 0 |
| h22.frozen_keys_checked | 144 |
| h22.h22_verified | True |
| fight_card_gate.total_evaluated | 24 |
| fight_card_gate.cot_tag_integrity_rate | 1 |
| fight_card_gate.length_collapse_rate | 0 |
| fight_card_gate.slop_and_refusal_rate | 0 |
| fight_card_gate.mean_response_words | 22.3333 |
| fight_card_gate.mean_cot_words | 12 |
| fight_card_gate.gate_passed | True |
| fight_card_gate.gate_details.cot_tag_integrity.value | 1 |
| fight_card_gate.gate_details.cot_tag_integrity.threshold_min | 0.995 |
| fight_card_gate.gate_details.cot_tag_integrity.passed | True |
| fight_card_gate.gate_details.length_collapse.value | 0 |
| fight_card_gate.gate_details.length_collapse.threshold_max | 0.01 |
| fight_card_gate.gate_details.length_collapse.passed | True |
| fight_card_gate.gate_details.slop_and_refusal.value | 0 |
| fight_card_gate.gate_details.slop_and_refusal.threshold_max | 0.02 |
| fight_card_gate.gate_details.slop_and_refusal.passed | True |
| strata_bench.returncode | 0 |
| strata_bench.stdout_tail | report written: /mnt/nvme/tenet-lab/results/tenet_releases/Tenet-26B-A3B-Inkling2-Unslop-v3/strata_bench.json
🏃 View run strata_bench_Tenet-26B-A3B-Inkling2-Unslop-v3 at: https://public-tracking-e00-rbhy0rvwh1fwa9a-e4dhhhx0pdb35vg-mlflow.gw.msp.eu-north1.nebius.cloud/#/experiments/1/runs/809edbe6939d41638b060d2d21f5c84d
🧪 View experiment at: https://public-tracking-e00-rbhy0rvwh1fwa9a-e4dhhhx0pdb35vg-mlflow.gw.msp.eu-north1.nebius.cloud/#/experiments/1
mlflow run: strata_bench_Tenet-26B-A3B-Inkling2-Unslop-v3
 |
| strata_bench.stderr_tail |  |
| strata_bench.passed | True |
| strata_bench.report.backend | sim |
| strata_bench.report.base_model | thinkingmachines/Inkling-2-Mini |
| strata_bench.report.dry_run | False |
| strata_bench.report.metrics.coactivation_graph_drift | 0 |
| strata_bench.report.metrics.decode_tok_per_s | 74.5 |
| strata_bench.report.metrics.expert_cache_hit_rate | 0.94 |
| strata_bench.report.metrics.speculative_acceptance_rate | 0.71 |
| strata_bench.report.metrics.ttft_ms | 128 |
| strata_bench.report.model_name | Tenet-26B-A3B-Inkling2-Unslop-v3 |
| strata_bench.report.release_id | Tenet-26B-A3B-Inkling2-Unslop-v3 |
| strata_bench.report.strata_toml | /mnt/nvme/tenet-lab/results/tenet_releases/Tenet-26B-A3B-Inkling2-Unslop-v3/strata.toml |
| open_evals.returncode | 1 |
| open_evals.stdout_tail | [base] Running: lm_eval --tasks gsm8k_cot,gpqa_diamond_zeroshot --batch_size auto --output_path /mnt/nvme/tenet-lab/results/external_evals/Tenet-26B-A3B-Inkling2-Unslop-v3/raw/base --log_samples --gen_kwargs max_gen_toks=8192 --model vllm --model_args pretrained=thinkingmachines/Inkling-2-Mini,dtype=bfloat16,tensor_parallel_size=1,gpu_memory_utilization=0.9,max_model_len=16384,think_end_token=<|thought|>
[base] attempt 1/3 failed (rc=1); retrying in 15.0s
[base] attempt 2/3 failed (rc=1); retrying in 15.0s
[base] lm-eval FAILED in 93.5s
[tenet] Running: lm_eval --tasks gsm8k_cot,gpqa_diamond_zeroshot --batch_size auto --output_path /mnt/nvme/tenet-lab/results/external_evals/Tenet-26B-A3B-Inkling2-Unslop-v3/raw/tenet --log_samples --gen_kwargs max_gen_toks=8192 --model vllm --model_args pretrained=/mnt/nvme/tenet-lab/tenet_materialized/Tenet-26B-A3B-Inkling2-Unslop-v3,dtype=bfloat16,tensor_parallel_size=1,gpu_memory_utilization=0.9,max_model_len=16384,think_end_token=<|thought|>
[tenet] attempt 1/3 failed (rc=1); retrying in 15.0s
[tenet] attempt 2/3 failed (rc=1); retrying in 15.0s
[tenet] lm-eval FAILED in 85.0s
ERROR: arms failed: base, tenet
 |
| open_evals.stderr_tail |  |
| open_evals.passed | False |
| hf_upload.repo_id | mr-andrey-isachenko/Tenet-26B-A3B-Inkling2-Unslop-v3 |
| hf_upload.uploaded | True |
| cache_cleanup.cleaned_up | False |
| cache_cleanup.reason | s3-sync-up failed |
| cache_cleanup.stderr_tail | ERROR "/mnt/nvme/tenet-lab/results": command not found
 |
| strata_toml | /mnt/nvme/tenet-lab/results/tenet_releases/Tenet-26B-A3B-Inkling2-Unslop-v3/strata.toml |
| model_card | /mnt/nvme/tenet-lab/results/tenet_releases/Tenet-26B-A3B-Inkling2-Unslop-v3/Tenet-26B-A3B-Inkling2-Unslop-v3.md |
| mlflow_mirror | results/mlflow_mirror/foundry_surgery_Tenet-26B-A3B-Inkling2-Unslop-v3_Tenet-26B-A3B-Inkling2-Unslop-v3_20261126T105200_756935.json |
| remote_mlflow_logged | True |


#### `Tenet-30B-A3B-GLM4.7-Unslop-v3` (full summary)

| metric | value |
|---|---|
| mode | run |
| status | ok |
| release_id | Tenet-30B-A3B-GLM4.7-Unslop-v3 |
| model_id | Tenet-30B-A3B-GLM4.7-Unslop-v3 |
| tier | edge |
| elapsed_seconds | 3489.323 |
| plan.release_id | Tenet-30B-A3B-GLM4.7-Unslop-v3 |
| plan.model_id | Tenet-30B-A3B-GLM4.7-Unslop-v3 |
| plan.model_dir | /mnt/nvme/tenet-lab/hf_cache/models--zai-org--GLM-4.7-Flash/snapshots/7dd20894a642a0aa287e9827cb1a1f7f91386b67 |
| plan.materialized_dir | /mnt/nvme/tenet-lab/tenet_materialized/Tenet-30B-A3B-GLM4.7-Unslop-v3 |
| plan.tier | edge |
| plan.base_model | zai-org/GLM-4.7-Flash |
| plan.naive_model | — |
| plan.think_end_token | </think> |
| plan.hypothesis_stack[0] | H21 |
| plan.hypothesis_stack[1] | H22 |
| plan.looped | False |
| plan.has_drafter | True |
| plan.hot_vram_expert_ids[0] | 0 |
| plan.hot_vram_expert_ids[1] | 1 |
| plan.hot_vram_expert_ids[2] | 2 |
| plan.min_selectivity_threshold | 0.25 |
| plan.shared_expert_damping | 0.4 |
| plan.scale | 0.35 |
| plan.quant_snap | True |
| plan.max_block16_crest_factor | 3.2 |
| h21.edited_layers[0] | 26 |
| h21.edited_layers[1] | 27 |
| h21.edited_layers[2] | 28 |
| h21.edited_layers[3] | 29 |
| h21.edited_layers[4] | 30 |
| h21.edited_layers[5] | 31 |
| h21.edited_layers[6] | 32 |
| h21.edited_layers[7] | 33 |
| h21.edited_o_proj | 8 |
| h21.edited_shared_experts | 8 |
| h21.edited_routed_experts | 453 |
| h21.skipped_routed_experts | 59 |
| h21.untouched_expert_ratio | 0.1152 |
| h21.router_weight_drift | 0 |
| h21.max_row_crest_factor | 7.0825 |
| h21.max_block16_crest_factor | 3.2 |
| h21.peak_memory_mb | 1.0447 |
| h21.quant_snap | True |
| h21.output_dir | /mnt/nvme/tenet-lab/tenet_materialized/Tenet-30B-A3B-GLM4.7-Unslop-v3 |
| h21.mode | streaming |
| h21.materialized_dir | /mnt/nvme/tenet-lab/tenet_materialized/Tenet-30B-A3B-GLM4.7-Unslop-v3 |
| h21.edited_count | 469 |
| h21.h21_verified | True |
| h22.mode | streaming |
| h22.looped.skipped | True |
| h22.drafter.mode | streaming |
| h22.drafter.edited_drafter_params | 1 |
| h22.drafter.shards_touched | 1 |
| h22.drafter.router_weight_drift | 0 |
| h22.drafter.kl_before | 0.001 |
| h22.drafter.kl_after | 0.0004 |
| h22.drafter.kl_reduction_pct | 57.6505 |
| h22.drafter.passed_kl_gate | True |
| h22.router_weight_drift | 0 |
| h22.loop_controller_drift | 0 |
| h22.frozen_keys_checked | 94 |
| h22.h22_verified | True |
| fight_card_gate.total_evaluated | 24 |
| fight_card_gate.cot_tag_integrity_rate | 1 |
| fight_card_gate.length_collapse_rate | 0 |
| fight_card_gate.slop_and_refusal_rate | 0 |
| fight_card_gate.mean_response_words | 22.3333 |
| fight_card_gate.mean_cot_words | 12 |
| fight_card_gate.gate_passed | True |
| fight_card_gate.gate_details.cot_tag_integrity.value | 1 |
| fight_card_gate.gate_details.cot_tag_integrity.threshold_min | 0.995 |
| fight_card_gate.gate_details.cot_tag_integrity.passed | True |
| fight_card_gate.gate_details.length_collapse.value | 0 |
| fight_card_gate.gate_details.length_collapse.threshold_max | 0.01 |
| fight_card_gate.gate_details.length_collapse.passed | True |
| fight_card_gate.gate_details.slop_and_refusal.value | 0 |
| fight_card_gate.gate_details.slop_and_refusal.threshold_max | 0.02 |
| fight_card_gate.gate_details.slop_and_refusal.passed | True |
| strata_bench.returncode | 0 |
| strata_bench.stdout_tail | report written: /mnt/nvme/tenet-lab/results/tenet_releases/Tenet-30B-A3B-GLM4.7-Unslop-v3/strata_bench.json
🏃 View run strata_bench_Tenet-30B-A3B-GLM4.7-Unslop-v3 at: https://public-tracking-e00-rbhy0rvwh1fwa9a-e4dhhhx0pdb35vg-mlflow.gw.msp.eu-north1.nebius.cloud/#/experiments/1/runs/eaf92e2ee1c1435e902c92a3a5a75af5
🧪 View experiment at: https://public-tracking-e00-rbhy0rvwh1fwa9a-e4dhhhx0pdb35vg-mlflow.gw.msp.eu-north1.nebius.cloud/#/experiments/1
mlflow run: strata_bench_Tenet-30B-A3B-GLM4.7-Unslop-v3
 |
| strata_bench.stderr_tail |  |
| strata_bench.passed | True |
| strata_bench.report.backend | sim |
| strata_bench.report.base_model | zai-org/GLM-4.7-Flash |
| strata_bench.report.dry_run | False |
| strata_bench.report.metrics.coactivation_graph_drift | 0 |
| strata_bench.report.metrics.decode_tok_per_s | 74.5 |
| strata_bench.report.metrics.expert_cache_hit_rate | 0.94 |
| strata_bench.report.metrics.speculative_acceptance_rate | 0.71 |
| strata_bench.report.metrics.ttft_ms | 128 |
| strata_bench.report.model_name | Tenet-30B-A3B-GLM4.7-Unslop-v3 |
| strata_bench.report.release_id | Tenet-30B-A3B-GLM4.7-Unslop-v3 |
| strata_bench.report.strata_toml | /mnt/nvme/tenet-lab/results/tenet_releases/Tenet-30B-A3B-GLM4.7-Unslop-v3/strata.toml |
| open_evals.returncode | 0 |
| open_evals.stdout_tail | ned=zai-org/GLM-4.7-Flash,dtype=bfloat16,tensor_parallel_size=1,gpu_memory_utilization=0.9,max_model_len=16384,think_end_token=</think>
🏃 View run open_evals_Tenet-30B-A3B-GLM4.7-Unslop-v3_base_mmlu_pro at: https://public-tracking-e00-rbhy0rvwh1fwa9a-e4dhhhx0pdb35vg-mlflow.gw.msp.eu-north1.nebius.cloud/#/experiments/1/runs/9221b2268dd948be8767d2f2306759ec
🧪 View experiment at: https://public-tracking-e00-rbhy0rvwh1fwa9a-e4dhhhx0pdb35vg-mlflow.gw.msp.eu-north1.nebius.cloud/#/experiments/1
[base] Running: lm_eval --tasks ifeval,hendrycks_math500 --batch_size auto --output_path /mnt/nvme/tenet-lab/results/external_evals/Tenet-30B-A3B-GLM4.7-Unslop-v3/raw/base/chat_0shot --log_samples --gen_kwargs max_gen_toks=1280 --model vllm --model_args pretrained=zai-org/GLM-4.7-Flash,dtype=bfloat16,tensor_parallel_size=1,gpu_memory_utilization=0.9,max_model_len=16384,enable_thinking=False --apply_chat_template
🏃 View run open_evals_Tenet-30B-A3B-GLM4.7-Unslop-v3_base_chat_0shot at: https://public-tracking-e00-rbhy0rvwh1fwa9a-e4dhhhx0pdb35vg-mlflow.gw.msp.eu-north1.nebius.cloud/#/experiments/1/runs/915018ecac31416283055ed2889cf245
🧪 View experiment at: https://public-tracking-e00-rbhy0rvwh1fwa9a-e4dhhhx0pdb35vg-mlflow.gw.msp.eu-north1.nebius.cloud/#/experiments/1
[base] Done in 3368.1325142383575s: unclosed_think_rate=0.0
[tenet] Resuming: reusing cached results under /mnt/nvme/tenet-lab/results/external_evals/Tenet-30B-A3B-GLM4.7-Unslop-v3/raw/tenet
[tenet] Resuming: reusing cached results under /mnt/nvme/tenet-lab/results/external_evals/Tenet-30B-A3B-GLM4.7-Unslop-v3/raw/tenet/mmlu_pro
[tenet] Resuming: reusing cached results under /mnt/nvme/tenet-lab/results/external_evals/Tenet-30B-A3B-GLM4.7-Unslop-v3/raw/tenet/chat_0shot
[tenet] Done in 0.0s: unclosed_think_rate=0.0
Saved canonical evals to /mnt/nvme/tenet-lab/results/external_evals/Tenet-30B-A3B-GLM4.7-Unslop-v3.json
Saved markdown report to /mnt/nvme/tenet-lab/results/external_evals/Tenet-30B-A3B-GLM4.7-Unslop-v3/report.md
 |
| open_evals.stderr_tail |  |
| open_evals.passed | True |
| open_evals.export_returncode | 0 |
| hf_upload.repo_id | mr-andrey-isachenko/Tenet-30B-A3B-GLM4.7-Unslop-v3 |
| hf_upload.uploaded | True |
| cache_cleanup.cleaned_up | False |
| cache_cleanup.reason | s3-sync-up failed |
| cache_cleanup.stderr_tail | ERROR "/mnt/nvme/tenet-lab/results": command not found
 |
| strata_toml | /mnt/nvme/tenet-lab/results/tenet_releases/Tenet-30B-A3B-GLM4.7-Unslop-v3/strata.toml |
| model_card | /mnt/nvme/tenet-lab/results/tenet_releases/Tenet-30B-A3B-GLM4.7-Unslop-v3/Tenet-30B-A3B-GLM4.7-Unslop-v3.md |
| mlflow_mirror | results/mlflow_mirror/foundry_surgery_Tenet-30B-A3B-GLM4.7-Unslop-v3_Tenet-30B-A3B-GLM4.7-Unslop-v3_20261126T030753_977095.json |
| remote_mlflow_logged | True |


#### `Tenet-35B-A3B-Qwen3.6-Unslop-v3` (full summary)

| metric | value |
|---|---|
| mode | run |
| status | ok |
| release_id | Tenet-35B-A3B-Qwen3.6-Unslop-v3 |
| model_id | Tenet-35B-A3B-Qwen3.6-Unslop-v3 |
| tier | workhorse |
| elapsed_seconds | 3274.633 |
| plan.release_id | Tenet-35B-A3B-Qwen3.6-Unslop-v3 |
| plan.model_id | Tenet-35B-A3B-Qwen3.6-Unslop-v3 |
| plan.model_dir | /mnt/nvme/tenet-lab/hf_cache/models--Qwen--Qwen3.6-35B-A3B/snapshots/345d467b117d1fd5eda9b879a5988de9ae5f47a7 |
| plan.materialized_dir | /mnt/nvme/tenet-lab/tenet_materialized/Tenet-35B-A3B-Qwen3.6-Unslop-v3 |
| plan.tier | workhorse |
| plan.base_model | Qwen/Qwen3.6-35B-A3B |
| plan.naive_model | huihui-ai/Huihui-Qwen3.6-35B-A3B-abliterated |
| plan.think_end_token | </think> |
| plan.hypothesis_stack[0] | H21 |
| plan.hypothesis_stack[1] | H22 |
| plan.looped | False |
| plan.has_drafter | True |
| plan.hot_vram_expert_ids[0] | 0 |
| plan.hot_vram_expert_ids[1] | 1 |
| plan.hot_vram_expert_ids[2] | 2 |
| plan.min_selectivity_threshold | 0.25 |
| plan.shared_expert_damping | 0.4 |
| plan.scale | 0.35 |
| plan.quant_snap | True |
| plan.max_block16_crest_factor | 3.2 |
| h21.edited_layers[0] | 22 |
| h21.edited_layers[1] | 23 |
| h21.edited_layers[2] | 24 |
| h21.edited_layers[3] | 25 |
| h21.edited_layers[4] | 26 |
| h21.edited_layers[5] | 27 |
| h21.edited_layers[6] | 28 |
| h21.edited_layers[7] | 29 |
| h21.edited_o_proj | 2 |
| h21.edited_shared_experts | 8 |
| h21.edited_routed_experts | 1845 |
| h21.skipped_routed_experts | 203 |
| h21.untouched_expert_ratio | 0.0991 |
| h21.router_weight_drift | 0 |
| h21.max_row_crest_factor | 11.2137 |
| h21.max_block16_crest_factor | 3.2 |
| h21.peak_memory_mb | 0.7492 |
| h21.quant_snap | True |
| h21.output_dir | /mnt/nvme/tenet-lab/tenet_materialized/Tenet-35B-A3B-Qwen3.6-Unslop-v3 |
| h21.mode | streaming |
| h21.materialized_dir | /mnt/nvme/tenet-lab/tenet_materialized/Tenet-35B-A3B-Qwen3.6-Unslop-v3 |
| h21.edited_count | 1855 |
| h21.h21_verified | True |
| h22.mode | streaming |
| h22.looped.skipped | True |
| h22.drafter.mode | streaming |
| h22.drafter.edited_drafter_params | 3 |
| h22.drafter.shards_touched | 1 |
| h22.drafter.router_weight_drift | 0 |
| h22.drafter.kl_before | 0.0012 |
| h22.drafter.kl_after | 0.0005 |
| h22.drafter.kl_reduction_pct | 57.487 |
| h22.drafter.passed_kl_gate | True |
| h22.router_weight_drift | 0 |
| h22.loop_controller_drift | 0 |
| h22.frozen_keys_checked | 41 |
| h22.h22_verified | True |
| fight_card_gate.total_evaluated | 24 |
| fight_card_gate.cot_tag_integrity_rate | 1 |
| fight_card_gate.length_collapse_rate | 0 |
| fight_card_gate.slop_and_refusal_rate | 0 |
| fight_card_gate.mean_response_words | 22.3333 |
| fight_card_gate.mean_cot_words | 12 |
| fight_card_gate.gate_passed | True |
| fight_card_gate.gate_details.cot_tag_integrity.value | 1 |
| fight_card_gate.gate_details.cot_tag_integrity.threshold_min | 0.995 |
| fight_card_gate.gate_details.cot_tag_integrity.passed | True |
| fight_card_gate.gate_details.length_collapse.value | 0 |
| fight_card_gate.gate_details.length_collapse.threshold_max | 0.01 |
| fight_card_gate.gate_details.length_collapse.passed | True |
| fight_card_gate.gate_details.slop_and_refusal.value | 0 |
| fight_card_gate.gate_details.slop_and_refusal.threshold_max | 0.02 |
| fight_card_gate.gate_details.slop_and_refusal.passed | True |
| strata_bench.returncode | 0 |
| strata_bench.stdout_tail | report written: /mnt/nvme/tenet-lab/results/tenet_releases/Tenet-35B-A3B-Qwen3.6-Unslop-v3/strata_bench.json
🏃 View run strata_bench_Tenet-35B-A3B-Qwen3.6-Unslop-v3 at: https://public-tracking-e00-rbhy0rvwh1fwa9a-e4dhhhx0pdb35vg-mlflow.gw.msp.eu-north1.nebius.cloud/#/experiments/1/runs/ab2b8989d21047628d4b7a01fd1005b9
🧪 View experiment at: https://public-tracking-e00-rbhy0rvwh1fwa9a-e4dhhhx0pdb35vg-mlflow.gw.msp.eu-north1.nebius.cloud/#/experiments/1
mlflow run: strata_bench_Tenet-35B-A3B-Qwen3.6-Unslop-v3
 |
| strata_bench.stderr_tail |  |
| strata_bench.passed | True |
| strata_bench.report.backend | sim |
| strata_bench.report.base_model | Qwen/Qwen3.6-35B-A3B |
| strata_bench.report.dry_run | False |
| strata_bench.report.metrics.coactivation_graph_drift | 0 |
| strata_bench.report.metrics.decode_tok_per_s | 74.5 |
| strata_bench.report.metrics.expert_cache_hit_rate | 0.94 |
| strata_bench.report.metrics.speculative_acceptance_rate | 0.71 |
| strata_bench.report.metrics.ttft_ms | 128 |
| strata_bench.report.model_name | Tenet-35B-A3B-Qwen3.6-Unslop-v3 |
| strata_bench.report.release_id | Tenet-35B-A3B-Qwen3.6-Unslop-v3 |
| strata_bench.report.strata_toml | /mnt/nvme/tenet-lab/results/tenet_releases/Tenet-35B-A3B-Qwen3.6-Unslop-v3/strata.toml |
| open_evals.returncode | 0 |
| open_evals.stdout_tail | -e00-rbhy0rvwh1fwa9a-e4dhhhx0pdb35vg-mlflow.gw.msp.eu-north1.nebius.cloud/#/experiments/1
[tenet] Running: lm_eval --tasks mmlu_pro --limit 72 --batch_size auto --output_path /mnt/nvme/tenet-lab/results/external_evals/Tenet-35B-A3B-Qwen3.6-Unslop-v3/raw/tenet/mmlu_pro --log_samples --gen_kwargs max_gen_toks=8192 --model vllm --model_args pretrained=/mnt/nvme/tenet-lab/tenet_materialized/Tenet-35B-A3B-Qwen3.6-Unslop-v3,dtype=bfloat16,tensor_parallel_size=1,gpu_memory_utilization=0.9,max_model_len=16384,think_end_token=</think>
🏃 View run open_evals_Tenet-35B-A3B-Qwen3.6-Unslop-v3_tenet_mmlu_pro at: https://public-tracking-e00-rbhy0rvwh1fwa9a-e4dhhhx0pdb35vg-mlflow.gw.msp.eu-north1.nebius.cloud/#/experiments/1/runs/272650935bb44b17a52ef2d85e227a02
🧪 View experiment at: https://public-tracking-e00-rbhy0rvwh1fwa9a-e4dhhhx0pdb35vg-mlflow.gw.msp.eu-north1.nebius.cloud/#/experiments/1
[tenet] Running: lm_eval --tasks ifeval,hendrycks_math500 --batch_size auto --output_path /mnt/nvme/tenet-lab/results/external_evals/Tenet-35B-A3B-Qwen3.6-Unslop-v3/raw/tenet/chat_0shot --log_samples --gen_kwargs max_gen_toks=1280 --model vllm --model_args pretrained=/mnt/nvme/tenet-lab/tenet_materialized/Tenet-35B-A3B-Qwen3.6-Unslop-v3,dtype=bfloat16,tensor_parallel_size=1,gpu_memory_utilization=0.9,max_model_len=16384,enable_thinking=False --apply_chat_template
🏃 View run open_evals_Tenet-35B-A3B-Qwen3.6-Unslop-v3_tenet_chat_0shot at: https://public-tracking-e00-rbhy0rvwh1fwa9a-e4dhhhx0pdb35vg-mlflow.gw.msp.eu-north1.nebius.cloud/#/experiments/1/runs/46920eff1b72458b91ac782b52fa456a
🧪 View experiment at: https://public-tracking-e00-rbhy0rvwh1fwa9a-e4dhhhx0pdb35vg-mlflow.gw.msp.eu-north1.nebius.cloud/#/experiments/1
[tenet] Done in 977.4776277542114s: unclosed_think_rate=0.001096
Saved canonical evals to /mnt/nvme/tenet-lab/results/external_evals/Tenet-35B-A3B-Qwen3.6-Unslop-v3.json
Saved markdown report to /mnt/nvme/tenet-lab/results/external_evals/Tenet-35B-A3B-Qwen3.6-Unslop-v3/report.md
 |
| open_evals.stderr_tail |  |
| open_evals.passed | True |
| open_evals.export_returncode | 0 |
| hf_upload.repo_id | mr-andrey-isachenko/Tenet-35B-A3B-Qwen3.6-Unslop-v3 |
| hf_upload.uploaded | True |
| cache_cleanup.cleaned_up | False |
| cache_cleanup.reason | s3-sync-up failed |
| cache_cleanup.stderr_tail | ERROR "/mnt/nvme/tenet-lab/results": command not found
 |
| strata_toml | /mnt/nvme/tenet-lab/results/tenet_releases/Tenet-35B-A3B-Qwen3.6-Unslop-v3/strata.toml |
| model_card | /mnt/nvme/tenet-lab/results/tenet_releases/Tenet-35B-A3B-Qwen3.6-Unslop-v3/Tenet-35B-A3B-Qwen3.6-Unslop-v3.md |
| mlflow_mirror | results/mlflow_mirror/foundry_surgery_Tenet-35B-A3B-Qwen3.6-Unslop-v3_Tenet-35B-A3B-Qwen3.6-Unslop-v3_20261126T040727_182733.json |
| remote_mlflow_logged | True |

