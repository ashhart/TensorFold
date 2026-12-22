//! NemoChonk (Mistral 5 Nano) on a HIP device: EXL3 weights, mixers, the FFN branch, the forward, their GPU checks.
pub const config = @import("config.zig");
pub const config_hf = @import("config_hf.zig");
pub const embed = @import("hip/embed.zig");
pub const weights = @import("hip/weights.zig");
pub const state = @import("hip/state.zig");
pub const mixer = @import("hip/mixer.zig");
pub const ffn = @import("hip/ffn.zig");
pub const forward = @import("hip/forward.zig");

test {
    _ = weights;
    _ = @import("hip/gpu_test.zig");
    _ = @import("hip/gpu_mixer_test.zig");
    _ = @import("hip/gpu_parity_test.zig");
    _ = @import("hip/gpu_copy_test.zig");
    _ = @import("hip/gpu_grouped_test.zig");
    _ = @import("hip/gpu_wmma_test.zig");
}
