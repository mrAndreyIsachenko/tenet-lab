// SPDX-License-Identifier: Apache-2.0
//
// AOT Metal dispatcher for the fused Gather-GEMV grouped-MoE decode kernels.
// Built by `kernel-builder` (cpp-metal). The embedded Metallib header is
// provided through `EMBEDDED_METALLIB_HEADER`; when it is absent the library is
// loaded from `COMPACT_MOE_METALLIB` (env var) or a sibling `.metallib` file.

#include <torch/torch.h>

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>

#include <initializer_list>
#include <string>

#include "torch_binding.h"

#ifdef EMBEDDED_METALLIB_HEADER
#include EMBEDDED_METALLIB_HEADER
#endif

namespace {

// ---------------------------------------------------------------------------
// Device / library / pipeline-state singletons
// ---------------------------------------------------------------------------
id<MTLDevice> mtl_device() {
  static id<MTLDevice> device = MTLCreateSystemDefaultDevice();
  TORCH_CHECK(device != nil, "compact_moe: no Metal device available");
  return device;
}

id<MTLCommandQueue> mtl_queue() {
  static id<MTLCommandQueue> queue = [mtl_device() newCommandQueue];
  TORCH_CHECK(queue != nil, "compact_moe: failed to create a Metal command queue");
  return queue;
}

id<MTLLibrary> mtl_library() {
  static id<MTLLibrary> library = nil;
  static dispatch_once_t once;
  dispatch_once(&once, ^{
    NSError* error = nil;
#ifdef EMBEDDED_METALLIB_HEADER
    dispatch_data_t data = dispatch_data_create(
        _metallib, _metallib_len, nil, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    library = [mtl_device() newLibraryWithData:data error:&error];
#else
    NSString* path = [[[NSProcessInfo processInfo] environment]
        objectForKey:@"COMPACT_MOE_METALLIB"];
    if (path == nil) {
      path = [[[NSFileManager defaultManager] currentDirectoryPath]
          stringByAppendingPathComponent:@"compact_moe.metallib"];
    }
    library = [mtl_device() newLibraryWithFile:path error:&error];
#endif
    TORCH_CHECK(library != nil,
                "compact_moe: failed to load the Metallib: ",
                error == nil ? "unknown error"
                             : [[error localizedDescription] UTF8String]);
  });
  return library;
}

id<MTLComputePipelineState> pipeline_state(NSString* name) {
  static NSMutableDictionary<NSString*, id<MTLComputePipelineState>>* cache = nil;
  static dispatch_once_t once;
  dispatch_once(&once, ^{
    cache = [[NSMutableDictionary alloc] init];
  });

  id<MTLComputePipelineState> cached = [cache objectForKey:name];
  if (cached != nil) {
    return cached;
  }

  NSError* error = nil;
  id<MTLFunction> function = [mtl_library() newFunctionWithName:name];
  TORCH_CHECK(function != nil,
              "compact_moe: kernel not found in the Metallib: ",
              [name UTF8String]);
  id<MTLComputePipelineState> state =
      [mtl_device() newComputePipelineStateWithFunction:function error:&error];
  TORCH_CHECK(state != nil,
              "compact_moe: failed to build the pipeline state for ",
              [name UTF8String],
              ": ",
              error == nil ? "unknown error"
                           : [[error localizedDescription] UTF8String]);
  [cache setObject:state forKey:name];
  return state;
}

// ---------------------------------------------------------------------------
// Tensor helpers
// ---------------------------------------------------------------------------
id<MTLBuffer> buffer_for(const torch::Tensor& tensor, const char* what) {
  TORCH_CHECK(tensor.is_contiguous(), "compact_moe: ", what, " must be contiguous");
  TORCH_CHECK(tensor.device().is_mps(), "compact_moe: ", what, " must live on MPS");
  void* data = tensor.data_ptr();
  const NSUInteger length = static_cast<NSUInteger>(tensor.nbytes());
  TORCH_CHECK(length > 0 && data != nullptr, "compact_moe: empty ", what);
  id<MTLBuffer> buffer = [mtl_device() newBufferWithBytesNoCopy:data
                                                        length:length
                                                       options:MTLResourceStorageModeShared
                                                   deallocator:nil];
  TORCH_CHECK(buffer != nil, "compact_moe: failed to wrap ", what, " as an MTLBuffer");
  return buffer;
}

NSString* kernel_suffix(const torch::Tensor& tensor) {
  if (tensor.scalar_type() == torch::kFloat32) {
    return @"float";
  }
  if (tensor.scalar_type() == torch::kFloat16) {
    return @"half";
  }
  if (tensor.scalar_type() == torch::kBFloat16) {
    return @"bfloat";
  }
  TORCH_CHECK(false, "compact_moe: unsupported activation dtype ", tensor.scalar_type());
}

void encode_ints(id<MTLComputeCommandEncoder> encoder,
                 int first_index,
                 std::initializer_list<int> values) {
  int index = first_index;
  for (int value : values) {
    [encoder setBytes:&value length:sizeof(int) atIndex:static_cast<NSUInteger>(index)];
    ++index;
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------
void compact_moe_decode_inplace(torch::Tensor& out,
                                torch::Tensor const& hidden_states,
                                torch::Tensor const& gate_up_proj,
                                torch::Tensor const& down_proj,
                                torch::Tensor const& topk_idx,
                                torch::Tensor const& topk_weights,
                                int64_t act_kind) {
  TORCH_CHECK(hidden_states.dim() == 2, "compact_moe: hidden_states must be 2D");
  TORCH_CHECK(topk_idx.dim() == 2, "compact_moe: topk_idx must be (T, K)");
  TORCH_CHECK(out.is_contiguous() && out.is_mps(),
              "compact_moe: `out` must be a contiguous MPS tensor");

  const int64_t tokens = hidden_states.size(0);
  const int64_t hidden = hidden_states.size(1);
  const int64_t top_k = topk_idx.size(1);
  const int64_t experts = gate_up_proj.size(0);
  const int64_t inter = gate_up_proj.size(1) / 2;
  TORCH_CHECK(gate_up_proj.size(1) == 2 * inter, "compact_moe: bad gate_up shape");
  TORCH_CHECK(topk_idx.scalar_type() == torch::kInt32,
              "compact_moe: topk_idx must be int32");
  TORCH_CHECK(topk_weights.scalar_type() == torch::kFloat32,
              "compact_moe: topk_weights must be float32");
  TORCH_CHECK(topk_weights.numel() == tokens * top_k,
              "compact_moe: topk_weights must hold T * K routing weights");

  @autoreleasepool {
    const int H = static_cast<int>(hidden);
    const int I = static_cast<int>(inter);
    const int K = static_cast<int>(top_k);
    const int E = static_cast<int>(experts);
    const int act = static_cast<int>(act_kind);
    NSString* suffix = kernel_suffix(hidden_states);

    // Stage 1: gather gate/up GEMV + activation -> fp32 intermediate.
    torch::Tensor inter_out =
        torch::empty({tokens * top_k, inter},
                     torch::TensorOptions().dtype(torch::kFloat32).device(
                         hidden_states.device()));

    id<MTLCommandBuffer> command_buffer = [mtl_queue() commandBuffer];
    TORCH_CHECK(command_buffer != nil, "compact_moe: failed to create a command buffer");

    {
      id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
      [encoder setComputePipelineState:pipeline_state(
                                           [@"moe_gate_up_act_" stringByAppendingString:suffix])];
      [encoder setBuffer:buffer_for(hidden_states, "hidden_states") offset:0 atIndex:0];
      [encoder setBuffer:buffer_for(gate_up_proj, "gate_up_proj") offset:0 atIndex:1];
      [encoder setBuffer:buffer_for(topk_idx, "topk_idx") offset:0 atIndex:2];
      [encoder setBuffer:buffer_for(inter_out, "inter_out") offset:0 atIndex:3];
      encode_ints(encoder, 4, {H, I, K, E, act});
      [encoder dispatchThreadgroups:MTLSizeMake((I + 7) / 8, tokens * top_k, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [encoder endEncoding];
    }

    // Stage 2: weighted down-projection reduction over the K routed experts.
    {
      id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
      [encoder setComputePipelineState:pipeline_state(
                                           [@"moe_down_reduce_" stringByAppendingString:suffix])];
      [encoder setBuffer:buffer_for(inter_out, "inter_out") offset:0 atIndex:0];
      [encoder setBuffer:buffer_for(down_proj, "down_proj") offset:0 atIndex:1];
      [encoder setBuffer:buffer_for(topk_idx, "topk_idx") offset:0 atIndex:2];
      [encoder setBuffer:buffer_for(topk_weights, "topk_weights") offset:0 atIndex:3];
      [encoder setBuffer:buffer_for(out, "out") offset:0 atIndex:4];
      encode_ints(encoder, 5, {H, I, K, E});
      [encoder dispatchThreadgroups:MTLSizeMake((H + 7) / 8, tokens, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [encoder endEncoding];
    }

    [command_buffer commit];
    [command_buffer waitUntilCompleted];
    TORCH_CHECK(command_buffer.status == MTLCommandBufferStatusCompleted,
                "compact_moe: Metal command buffer did not complete");
  }
}
