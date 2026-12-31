//! Validated config.json parser for NemoChonk-Nano-95B DFlash2DraftModel on CUDA.
const std = @import("std");
const nc_cfg = @import("../config.zig");
const shared = @import("../dflash2_config.zig");

pub const global_window = shared.global_window;
pub const max_layers = shared.max_layers;
pub const max_block = shared.max_block;
pub const max_taps = shared.max_taps;
pub const head_dim = shared.head_dim;
pub const Config = shared.Config;
pub const Error = shared.Error;

const cuda_limits: shared.Limits = .{
    .max_gqa_ratio = 4,
    .allow_wide_residual_readout = false,
};

pub fn parse(gpa: std.mem.Allocator, bytes: []const u8, target: *const nc_cfg.Config) Error!Config {
    return shared.parseWithLimits(gpa, bytes, target, cuda_limits);
}

pub fn loadFromDir(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, target: *const nc_cfg.Config) !Config {
    return shared.loadFromDirWithLimits(gpa, io, dir, target, cuda_limits);
}

test "parse locked NemoChonk DFlash2DraftModel config.json on CUDA" {
    const t = std.testing;
    const target = nc_cfg.Config{ .hidden = 3072, .vocab = 262144, .num_blocks = 40 };
    const sample =
        \\{
        \\  "architectures": ["DFlash2DraftModel"],
        \\  "attention_bias": false,
        \\  "dflash_config": {
        \\    "block_size": 16, "conv_group_size": 16, "conv_kernel_size": 4,
        \\    "mask_token_id": 999, "selector_rank": 256, "selector_top_k": 32,
        \\    "tap_mode": "block_readout", "target_layer_ids": [0, 10, 19, 29, 39]
        \\  },
        \\  "head_dim": 128, "hidden_size": 3072, "intermediate_size": 12288, "is_causal": false,
        \\  "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
        \\  "no_rope_layers": [4], "num_attention_heads": 24, "num_hidden_layers": 5,
        \\  "num_key_value_heads": 8, "num_target_layers": 40, "rms_norm_eps": 1e-6,
        \\  "rope_theta": 10000.0, "sliding_window": 4096, "vocab_size": 262144
        \\}
    ;
    const c = try parse(t.allocator, sample, &target);
    try t.expectEqual(@as(u32, 5), c.layers);
    try t.expectEqual(@as(u32, 1536), c.dyn());
    try t.expectEqual(@as(u32, 4224), c.ring(0));
    try t.expectEqual(@as(u32, 16512), c.ring(4));
    try t.expectEqualSlices(u32, &.{ 0, 10, 19, 29, 39 }, c.tapSlice());

    // CUDA rejects wide_residual_readout and GQA ratios above 4.
    const wide_tap =
        \\{
        \\  "architectures": ["DFlash2DraftModel"], "attention_bias": false, "is_causal": false,
        \\  "dflash_config": {
        \\    "block_size": 16, "conv_group_size": 16, "conv_kernel_size": 4,
        \\    "mask_token_id": 999, "selector_rank": 256, "selector_top_k": 32,
        \\    "tap_mode": "wide_residual_readout", "target_layer_ids": [0, 10, 19, 29, 39]
        \\  },
        \\  "head_dim": 128, "hidden_size": 3072, "intermediate_size": 12288,
        \\  "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
        \\  "no_rope_layers": [4], "num_attention_heads": 24, "num_hidden_layers": 5,
        \\  "num_key_value_heads": 8, "num_target_layers": 40, "rms_norm_eps": 1e-6,
        \\  "rope_theta": 10000.0, "sliding_window": 4096, "vocab_size": 262144
        \\}
    ;
    try t.expectError(error.UnsupportedNemochonkDFlash2, parse(t.allocator, wide_tap, &target));

    const flash_target = nc_cfg.Config{ .hidden = 5632, .vocab = 262144, .num_blocks = 52 };
    const high_gqa =
        \\{
        \\  "architectures": ["DFlash2DraftModel"], "attention_bias": false, "is_causal": false,
        \\  "dflash_config": {
        \\    "block_size": 16, "conv_group_size": 16, "conv_kernel_size": 4,
        \\    "mask_token_id": 999, "selector_rank": 256, "selector_top_k": 32,
        \\    "tap_mode": "block_readout", "target_layer_ids": [0, 13, 25, 38, 51]
        \\  },
        \\  "head_dim": 128, "hidden_size": 5632, "intermediate_size": 22528,
        \\  "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
        \\  "no_rope_layers": [4], "num_attention_heads": 44, "num_hidden_layers": 5,
        \\  "num_key_value_heads": 4, "num_target_layers": 52, "rms_norm_eps": 1e-6,
        \\  "rope_theta": 10000.0, "sliding_window": 4096, "vocab_size": 262144
        \\}
    ;
    try t.expectError(error.UnsupportedNemochonkDFlash2, parse(t.allocator, high_gqa, &flash_target));
}
