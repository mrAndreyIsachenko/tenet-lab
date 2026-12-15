#pragma once

#include <torch/torch.h>

void compact_moe_decode_inplace(torch::Tensor &out, torch::Tensor const &hidden_states,
                                torch::Tensor const &gate_up_proj, torch::Tensor const &down_proj,
                                torch::Tensor const &topk_idx, torch::Tensor const &topk_weights,
                                int64_t act_kind);
