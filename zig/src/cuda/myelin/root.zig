//! Cross-Vendor CUDA NVRTC Myelin module: PTX JIT, 0-ULP GPU gate, and Day-0 auto-evolving CUDA engine.
pub const nvrtc = @import("nvrtc.zig");
pub const launch_spec = @import("launch_spec.zig");
pub const kernels = @import("kernels.zig");
pub const sandbox = @import("sandbox.zig");
pub const day0_admit = @import("day0_cuda_admit.zig");
pub const day0_kernels = @import("day0_cuda_kernels.zig");
pub const day0_quant_kernels = @import("day0_cuda_quant_kernels.zig");
pub const day0_prefill_kernels = @import("day0_cuda_prefill_kernels.zig");
pub const day0_deltanet_kernels = @import("day0_cuda_deltanet_kernels.zig");
pub const day0_codegen = @import("day0_cuda_codegen.zig");
pub const day0_codegen_hw = @import("day0_cuda_codegen_hw.zig");
pub const day0_replay = @import("day0_cuda_replay.zig");
pub const day0_verify = @import("day0_cuda_verify.zig");
pub const day0_cache = @import("day0_cuda_cache.zig");
pub const day0_tuner = @import("day0_cuda_tuner.zig");
pub const day0_safetensors = @import("day0_cuda_safetensors.zig");
pub const day0_model = @import("day0_cuda_model.zig");
pub const day0_ops = @import("day0_cuda_ops.zig");
pub const day0_backend = @import("day0_cuda_backend.zig");

test {
    _ = nvrtc;
    _ = launch_spec;
    _ = kernels;
    _ = sandbox;
    _ = @import("day0_cuda_test.zig");
    _ = @import("day0_cuda_hw_test.zig");
}
