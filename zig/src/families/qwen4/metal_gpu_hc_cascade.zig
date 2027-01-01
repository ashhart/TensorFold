//! Metal GPU dispatch helpers for HC-Cascade v4.0 kernels and routed-only Hop-2 MoE execution.
const std = @import("std");
const metal_cascade = @import("metal_hc_cascade.zig");

fn view(comptime V: type, t: anytype) !V {
    return .{ .buffer = t.buffer, .offset = t.offset, .len = try t.bytes() };
}

pub fn routerRefine(g: anytype, w: anytype, refine_idx: usize, hc_norm: anytype, base_logits: anytype, phase_mask: anytype, mid: anytype, out_logits: anytype) !void {
    const k = if (g.hc_cascade) |*v| v else return error.Qwen4HcCascadeMissing;
    const V = metal_cascade.Kernels(@TypeOf(g.*).Metal).View;
    try k.encodeRouterRefine(
        try g.encoder(),
        w.adapter,
        hc_norm.rows,
        w.buffer,
        w.layout,
        refine_idx,
        try view(V, hc_norm),
        try view(V, base_logits),
        try view(V, phase_mask),
        try view(V, mid),
        try view(V, out_logits),
    );
}

pub fn hop2Query(g: anytype, w: anytype, hop2_idx: usize, h_post1: anytype, phase_mask: anytype, h_unit: anytype, u_t: anytype, q_mid: anytype, q_hop2: anytype) !void {
    const k = if (g.hc_cascade) |*v| v else return error.Qwen4HcCascadeMissing;
    const V = metal_cascade.Kernels(@TypeOf(g.*).Metal).View;
    try k.encodeHop2Query(
        try g.encoder(),
        w.adapter,
        h_post1.rows,
        w.buffer,
        w.layout,
        hop2_idx,
        try view(V, h_post1),
        try view(V, phase_mask),
        try view(V, h_unit),
        try view(V, u_t),
        try view(V, q_mid),
        try view(V, q_hop2),
    );
}

pub fn hop2Route(g: anytype, w: anytype, hop2_idx: usize, q_hop2: anytype, base_logits: anytype, r_mid: anytype, picks: anytype, weights: anytype) !void {
    const k = if (g.hc_cascade) |*v| v else return error.Qwen4HcCascadeMissing;
    const V = metal_cascade.Kernels(@TypeOf(g.*).Metal).View;
    try k.encodeHop2Route(
        try g.encoder(),
        w.adapter,
        q_hop2.rows,
        w.buffer,
        w.layout,
        hop2_idx,
        try view(V, q_hop2),
        try view(V, base_logits),
        try view(V, r_mid),
        try view(V, picks),
        try view(V, weights),
    );
}

pub fn hop2Inject(g: anytype, w: anytype, hop2_idx: usize, exp_out: anytype, u_t: anytype, phase_mask: anytype, exp_unit: anytype, out_mid: anytype, h_inout: anytype) !void {
    const k = if (g.hc_cascade) |*v| v else return error.Qwen4HcCascadeMissing;
    const V = metal_cascade.Kernels(@TypeOf(g.*).Metal).View;
    try k.encodeHop2Inject(
        try g.encoder(),
        w.adapter,
        exp_out.rows,
        w.buffer,
        w.layout,
        hop2_idx,
        try view(V, exp_out),
        try view(V, u_t),
        try view(V, phase_mask),
        try view(V, exp_unit),
        try view(V, out_mid),
        try view(V, h_inout),
    );
}

/// Dispatch routed-only top-k MoE experts (no shared expert) using pre-computed `(picks, weights)`.
pub fn expertsRoutedOnly(g: anytype, layer: usize, x: anytype, picks: anytype, weights: anytype, acts: anytype, expert_out: anytype, y: anytype) !void {
    const G = @TypeOf(g.*);
    if (comptime @hasDecl(G, "UtqWeights") and G.UtqWeights != void) {
        if (g.utq != null) return @import("metal_utq_ops.zig").routedOnly(g, layer, x, picks, weights, acts, expert_out, y);
    }
    const exl3_t = @TypeOf(g.exl3);
    if (comptime exl3_t != ?void) if (g.exl3) |*v| {
        return v.forwardRoutedOnly(g, layer, x, picks, weights, acts, y);
    };
    const bf16_t = @TypeOf(g.bf16_moe);
    if (comptime bf16_t != ?void) if (g.bf16_moe) |*v| {
        return v.forwardRoutedOnly(g, layer, x, picks, weights, acts, expert_out, y);
    };
    const exlr8_t = @TypeOf(g.exlr8);
    if (comptime exlr8_t != ?void) if (g.exlr8) |*v| {
        return v.forwardRoutedOnly(g, layer, x, picks, weights, acts, expert_out, y);
    };
    const tfp6_t = @TypeOf(g.tfp6);
    if (comptime tfp6_t != ?void) if (g.tfp6) |*v| {
        return v.forwardRoutedOnly(g, layer, x, picks, weights, acts, expert_out, y);
    };
    const exp_t = @TypeOf(g.experts);
    if (comptime exp_t != ?void) if (g.experts) |*v| {
        return v.forwardRoutedOnly(g, layer, x, picks, weights, acts, expert_out, y);
    };
    return error.Qwen4RoutedLayer;
}

/// Encode routed-only BF16 or F32 weighted expert combine via the loaded HC-Cascade Metal library.
pub fn encodeRoutedMix(g: anytype, rows: usize, hidden: usize, top_k: usize, experts: anytype, weights: anytype, out: anytype, f32_experts: bool) !void {
    const k = if (g.hc_cascade) |*v| v else return error.Qwen4HcCascadeMissing;
    const V = metal_cascade.Kernels(@TypeOf(g.*).Metal).View;
    try k.encodeRoutedMix(try g.encoder(), rows, hidden, top_k, try view(V, experts), try view(V, weights), try view(V, out), f32_experts);
}
