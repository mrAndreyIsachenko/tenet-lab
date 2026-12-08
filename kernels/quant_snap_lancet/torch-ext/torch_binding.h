#pragma once

#include <torch/torch.h>

void quant_snap_lancet_inplace(
    torch::Tensor &weights,
    torch::Tensor const &directions,
    torch::Tensor const &expert_scales,
    torch::Tensor &crest_out,
    double max_crest,
    int64_t snap_nvfp4);
