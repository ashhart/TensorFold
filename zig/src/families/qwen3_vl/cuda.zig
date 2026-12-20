//! Qwen3-VL CUDA family root module: exports config, kernels, weights, model, pass, backend, and native decls.
const std = @import("std");

pub const config = @import("config.zig");
pub const kernels = @import("cuda_kernels.zig");
pub const weights = @import("cuda_weights.zig");
pub const model = @import("cuda_model.zig");
pub const media = @import("cuda_media.zig");
pub const pass = @import("cuda_pass.zig");
pub const snapshot = @import("cuda_snapshot.zig");
pub const backend = @import("cuda_backend.zig");
pub const vision = @import("qwen_vision");
pub const native = @import("cuda_native.zig");

test {
    _ = config;
    const hooks = .{ &native.open, &native.attach, &native.fits, &native.ledgerPool, &native.textWeightBytes, &native.visionBytes };
    inline for (hooks) |h| try std.testing.expect(@intFromPtr(h) != 0);
    try std.testing.expectEqualStrings("qwen3_vl", native.model_type);
    try std.testing.expect(native.reasoning);
    try std.testing.expect(native.keeps_copied_prefixes);
    try std.testing.expect(native.snap_cut_invariant);
    try std.testing.expect(native.snap_fork);
    try std.testing.expectEqual(@as(u32, 3), native.default_image_tokens / 1365);
}

test "Qwen3-VL BF16 and FP8-block128 textWeightBytes reflect quantization compression accurately" {
    const bf16_cfg: config.Config = .{
        .hidden = 2560,
        .intermediate = 9728,
        .layers = 36,
        .heads = 32,
        .kv_heads = 8,
        .head_dim = 128,
        .vocab = 151936,
        .eps = 1e-6,
        .context = 262144,
        .theta = 5000000.0,
        .tie_word_embeddings = true,
        .mrope_section = .{ 24, 20, 20 },
        .quant = .bf16,
        .deepstack_len = 3,
        .deepstack = .{ 5, 11, 17, 0 },
    };
    var fp8_cfg = bf16_cfg;
    fp8_cfg.quant = .fp8_block128;

    const bf16_bytes = weights.textBytes(bf16_cfg);
    const fp8_bytes = weights.textBytes(fp8_cfg);
    try std.testing.expect(fp8_bytes < bf16_bytes);
    try std.testing.expect(bf16_bytes > 6_000_000_000);
    try std.testing.expect(fp8_bytes > 4_000_000_000);
}
