// Objective-C++ AOT Metal dispatcher for quant_snap_lancet.
//
// Built by the Hugging Face `kernel-builder` (`cpp-metal`) backend. The
// compiled `.metallib` is embedded as a C header and exposed through
// `EMBEDDED_METALLIB_NAMESPACE::createLibrary`, matching the convention used
// by https://github.com/huggingface/kernels.

#include <torch/torch.h>

#include <Foundation/Foundation.h>
#include <Metal/Metal.h>

#include <ATen/mps/MPSAllocatorInterface.h>
#include <ATen/mps/MPSStream.h>

#ifdef EMBEDDED_METALLIB_HEADER
#include EMBEDDED_METALLIB_HEADER
#endif

#ifndef EMBEDDED_METALLIB_NAMESPACE
#define EMBEDDED_METALLIB_NAMESPACE metal_kernels
#endif

namespace {

inline id<MTLBuffer> mps_buffer(torch::Tensor const &tensor) {
  return (__bridge id<MTLBuffer>)at::mps::getMTLBufferStorage(tensor);
}

inline void check_mps_contiguous(torch::Tensor const &tensor, char const *name) {
  TORCH_CHECK(tensor.is_mps(), name, " must be an MPS tensor");
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

inline char const *select_function(torch::Tensor const &weights) {
  switch (weights.scalar_type()) {
    case at::kFloat:
      return "quant_snap_lancet_float";
    case at::kHalf:
      return "quant_snap_lancet_half";
    case at::kBFloat16:
      return "quant_snap_lancet_bfloat";
    default:
      TORCH_CHECK(false, "weights must be float32, float16 or bfloat16");
  }
  return "";
}

}  // namespace

void quant_snap_lancet_inplace(
    torch::Tensor &weights,
    torch::Tensor const &directions,
    torch::Tensor const &expert_scales,
    torch::Tensor &crest_out,
    double max_crest,
    int64_t snap_nvfp4) {
  check_mps_contiguous(weights, "weights");
  check_mps_contiguous(directions, "directions");
  check_mps_contiguous(expert_scales, "expert_scales");
  check_mps_contiguous(crest_out, "crest_out");

  TORCH_CHECK(weights.dim() == 3, "weights must have shape (E, R, C)");
  TORCH_CHECK(directions.dim() == 2, "directions must have shape (K, C)");
  TORCH_CHECK(expert_scales.dim() == 1, "expert_scales must have shape (E,)");
  TORCH_CHECK(crest_out.dim() == 2, "crest_out must have shape (E, R)");

  int64_t const E = weights.size(0);
  int64_t const R = weights.size(1);
  int64_t const C = weights.size(2);
  int64_t const K = directions.size(0);

  TORCH_CHECK(E > 0 && R > 0 && C > 0, "weights dimensions must be positive");
  TORCH_CHECK(C % 16 == 0, "weights last dimension C must be divisible by 16");
  TORCH_CHECK(K >= 1 && K <= 8, "directions rank K must be in [1, 8]");
  TORCH_CHECK(directions.size(1) == C,
              "directions must have shape (K, C) matching weights");
  TORCH_CHECK(directions.scalar_type() == at::kFloat,
              "directions must be float32");
  TORCH_CHECK(expert_scales.size(0) == E,
              "expert_scales must have shape (E,)");
  TORCH_CHECK(expert_scales.scalar_type() == at::kFloat,
              "expert_scales must be float32");
  TORCH_CHECK(crest_out.size(0) == E && crest_out.size(1) == R,
              "crest_out must have shape (E, R)");
  TORCH_CHECK(crest_out.scalar_type() == at::kFloat,
              "crest_out must be float32");

  auto const dtype = weights.scalar_type();
  TORCH_CHECK(dtype == at::kFloat || dtype == at::kHalf || dtype == at::kBFloat16,
              "weights must be float32, float16 or bfloat16");

  @autoreleasepool {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    TORCH_CHECK(device != nil, "no Metal device available");

    NSError *error = nil;
    id<MTLLibrary> library =
        EMBEDDED_METALLIB_NAMESPACE::createLibrary(device, &error);
    TORCH_CHECK(library != nil, "failed to load embedded metallib: ",
                error != nil ? error.localizedDescription.UTF8String
                             : "unknown error");

    NSString *kernel_name =
        [NSString stringWithUTF8String:select_function(weights)];
    id<MTLFunction> function = [library newFunctionWithName:kernel_name];
    TORCH_CHECK(function != nil, "Metal function not found: ",
                kernel_name.UTF8String);

    id<MTLComputePipelineState> pipeline =
        [device newComputePipelineStateWithFunction:function error:&error];
    TORCH_CHECK(pipeline != nil, "failed to create compute pipeline: ",
                error != nil ? error.localizedDescription.UTF8String
                             : "unknown error");

    id<MTLCommandBuffer> command_buffer = torch::mps::get_command_buffer();
    TORCH_CHECK(command_buffer != nil, "no active MPS command buffer");
    id<MTLComputeCommandEncoder> encoder =
        [command_buffer computeCommandEncoder];
    TORCH_CHECK(encoder != nil, "failed to create compute command encoder");

    [encoder setComputePipelineState:pipeline];

    [encoder setBuffer:mps_buffer(weights) offset:0 atIndex:0];
    [encoder setBuffer:mps_buffer(directions) offset:0 atIndex:1];
    [encoder setBuffer:mps_buffer(expert_scales) offset:0 atIndex:2];
    [encoder setBuffer:mps_buffer(crest_out) offset:0 atIndex:3];

    int R_i = static_cast<int>(R);
    int C_i = static_cast<int>(C);
    int K_i = static_cast<int>(K);
    float max_cf_f = static_cast<float>(max_crest);
    int snap_i = snap_nvfp4 != 0 ? 1 : 0;

    [encoder setBytes:&R_i length:sizeof(int) atIndex:4];
    [encoder setBytes:&C_i length:sizeof(int) atIndex:5];
    [encoder setBytes:&K_i length:sizeof(int) atIndex:6];
    [encoder setBytes:&max_cf_f length:sizeof(float) atIndex:7];
    [encoder setBytes:&snap_i length:sizeof(int) atIndex:8];

    [encoder dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(E * R), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [encoder endEncoding];
    torch::mps::commit();
  }
}
