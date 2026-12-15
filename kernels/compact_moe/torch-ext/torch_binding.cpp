#include <torch/library.h>

#include "registration.h"
#include "torch_binding.h"

TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, ops) {
  ops.def(
      "compact_moe_decode_inplace(Tensor! out, Tensor hidden_states, Tensor "
      "gate_up_proj, Tensor down_proj, Tensor topk_idx, Tensor topk_weights, "
      "int act_kind) -> ()");
#if defined(CUDA_KERNEL) || defined(ROCM_KERNEL)
  ops.impl("compact_moe_decode_inplace", torch::kCUDA, &compact_moe_decode_inplace);
#elif defined(METAL_KERNEL)
  ops.impl("compact_moe_decode_inplace", torch::kMPS, &compact_moe_decode_inplace);
#endif
}

REGISTER_EXTENSION(TORCH_EXTENSION_NAME)
