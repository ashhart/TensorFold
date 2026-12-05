//! Fixed geometries used to specialize the Flash Next CUDA engine.
const std = @import("std");

pub const Geometry = struct {
    layers: usize,
    hidden: usize,
    hc_lowrank: usize,
    query_heads: usize,
    value_heads: usize,
    experts: usize,
    routed: usize,
    expert_width: usize,
    window: usize,
};

pub const qwen38: Geometry = .{
    .layers = 48,
    .hidden = 2560,
    .hc_lowrank = 320,
    .query_heads = 24,
    .value_heads = 48,
    .experts = 512,
    .routed = 10,
    .expert_width = 640,
    .window = 262144,
};

pub const qwen4_35b: Geometry = .{
    .layers = 40,
    .hidden = 2048,
    .hc_lowrank = 256,
    .query_heads = 16,
    .value_heads = 32,
    .experts = 256,
    .routed = 8,
    .expert_width = 512,
    .window = 1048576,
};

// The isolated CUDA bring-up builds one specialization per binary.
pub const active = if (@import("cuda").kernels.flashnext_qwen4_35b) qwen4_35b else qwen38;

pub fn attentionProjection(g: Geometry, head_dim: usize, kv_heads: usize, index_outputs: usize) usize {
    return (2 * g.query_heads + 2 * kv_heads) * head_dim + index_outputs;
}

test "Flash Next and Qwen4 keep their own fused attention projection widths" {
    try std.testing.expectEqual(@as(usize, 13952), attentionProjection(qwen38, 256, 2, 640));
    try std.testing.expectEqual(@as(usize, 9856), attentionProjection(qwen4_35b, 256, 2, 640));
}
