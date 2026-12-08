#include <torch/library.h>

#include "registration.h"
#include "torch_binding.h"

TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, ops) {
  ops.def(
      "quant_snap_lancet_inplace(Tensor! weights, Tensor directions, Tensor "
      "expert_scales, Tensor! crest_out, float max_crest, int snap_nvfp4) -> "
      "()");
#if defined(CUDA_KERNEL) || defined(ROCM_KERNEL)
  ops.impl("quant_snap_lancet_inplace", torch::kCUDA, &quant_snap_lancet_inplace);
#elif defined(METAL_KERNEL)
  ops.impl("quant_snap_lancet_inplace", torch::kMPS, &quant_snap_lancet_inplace);
#endif
}

REGISTER_EXTENSION(TORCH_EXTENSION_NAME)
