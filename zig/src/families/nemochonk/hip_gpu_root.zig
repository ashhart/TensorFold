//! NemoChonk (Mistral 5 Nano) on a HIP device: EXL3 weights, the FFN branch, the forward, and their GPU checks.
pub const config = @import("config.zig");
pub const config_hf = @import("config_hf.zig");
pub const embed = @import("hip/embed.zig");
pub const weights = @import("hip/weights.zig");
pub const ffn = @import("hip/ffn.zig");
pub const forward = @import("hip/forward.zig");

test {
    _ = @import("hip/gpu_test.zig");
}
