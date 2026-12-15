//! Fused hyper-connection and MTP draft kernels: one additive runtime library and its host launch admission.
const std = @import("std");

pub const name = "hc-mtp-fused";
/// SHA-256 of `source`; the runtime registry and the host contract both pin these bytes.
pub const digest = "e3cab18f4bcb81827a72edd27f87702d5175cf8b01ae5ded8ae4cb1c839c234d";
const marker = "// TF_WEIGHT_ONLY_HEADER";
const prelude = @embedFile("../../../kernels/metal/qwen4/hc_mtp_fused.metal");
pub const header = @embedFile("../../../kernels/metal/core/weight_only.h");
pub const parts = [_][]const u8{
    @embedFile("../../../kernels/metal/qwen4/hc_fused_norm.metal"),
    @embedFile("../../../kernels/metal/qwen4/hc_fused_proj.metal"),
    @embedFile("../../../kernels/metal/qwen4/mtp_fused.metal"),
};
pub const source: []const u8 = blk: {
    @setEvalBranchQuota(200_000);
    const at = std.mem.indexOf(u8, prelude, marker) orelse @compileError("fused HC/MTP prelude lost its header marker");
    if (std.mem.indexOfPos(u8, prelude, at + marker.len, marker) != null) @compileError("fused HC/MTP prelude repeats its header marker");
    break :blk prelude[0..at] ++ header ++ prelude[at + marker.len ..] ++ parts[0] ++ parts[1] ++ parts[2];
};

/// Entrypoints in source order.
pub const Kernel = enum { hc_norm, hc_wb_norm, hc_moe_mix_wb_norm, hc_down_inject_act, hc_up_mix, mtp_route, mtp_gu_swiglu, mtp_down_mix, buf_copy, mtp_embed_norm, embed_streams };
pub const Entry = struct { function: []const u8, max_threads: u32, buffers: u32 };
pub fn entry(kernel: Kernel) Entry {
    return switch (kernel) {
        .hc_norm => .{ .function = "tf_hc_norm_fused", .max_threads = 256, .buffers = 4 },
        .hc_wb_norm => .{ .function = "tf_hc_wb_norm_fused", .max_threads = 512, .buffers = 6 },
        .hc_moe_mix_wb_norm => .{ .function = "tf_hc_moe_mix_wb_norm_fused", .max_threads = 512, .buffers = 9 },
        .hc_down_inject_act => .{ .function = "tf_hc_down_inject_act_fused", .max_threads = 256, .buffers = 10 },
        .hc_up_mix => .{ .function = "tf_hc_up_mix_fused", .max_threads = 256, .buffers = 7 },
        .mtp_route => .{ .function = "tf_mtp_route_f32", .max_threads = 32, .buffers = 4 },
        .mtp_gu_swiglu => .{ .function = "tf_mtp_bf16_gu_swiglu", .max_threads = 128, .buffers = 5 },
        .mtp_down_mix => .{ .function = "tf_mtp_bf16_down_mix", .max_threads = 128, .buffers = 8 },
        .buf_copy => .{ .function = "tf_buf_copy_u4", .max_threads = 256, .buffers = 3 },
        .mtp_embed_norm => .{ .function = "tf_mtp_embed_norm", .max_threads = 256, .buffers = 7 },
        .embed_streams => .{ .function = "tf_embed_streams", .max_threads = 256, .buffers = 6 },
    };
}

/// Weight layouts the projection and embedding kernels read: BF16 rows, or u8 codes with BF16 scale/bias per 64.
pub const Format = enum(u32) { bf16 = 0, q8_g64 = 2 };
pub const HcNormP = extern struct { rows: u32, hidden: u32, streams: u32, eps: f32 };
pub const HcWbNormP = extern struct { rows: u32, hidden: u32, streams: u32, round_mid: u32, eps: f32, pad0: u32 = 0, pad1: u32 = 0, pad2: u32 = 0 };
pub const HcMoeMixWbNormP = extern struct { rows: u32, hidden: u32, streams: u32, top: u32, round_mid: u32, eps: f32, pad0: u32 = 0, pad1: u32 = 0 };
pub const HcDownInjP = extern struct { rows: u32, k: u32, n_down: u32, n_inj: u32, format: u32, streams: u32, pad0: u32 = 0, pad1: u32 = 0 };
pub const HcUpMixP = extern struct { rows: u32, hidden: u32, k: u32, streams: u32, format: u32, pad0: u32 = 0, pad1: u32 = 0, pad2: u32 = 0 };
pub const MtpRouteP = extern struct { width: u32, top_k: u32, pad0: u32 = 0, pad1: u32 = 0 };
pub const MtpMoeP = extern struct { k: u32, inter: u32, hidden: u32, top_k: u32 };
pub const MtpEmbedNormP = extern struct { rows: u32, hidden: u32, group: u32, format: u32, tok_offset: u32, eps: f32, pad0: u32 = 0, pad1: u32 = 0 };
pub const EmbedStreamsP = extern struct { rows: u32, hidden: u32, streams: u32, group: u32, format: u32, use_buf: u32, tok_offset: u32, vocab: u32, tokens: [16]u32 = @splat(0) };

/// Threadgroup counts per grid axis and threads per threadgroup along x.
pub const Launch = struct { groups: [3]u32, threads: u32 };
pub const Error = error{ Qwen4FusedShape, Qwen4FusedOverflow };
/// The fused up projection reads exactly 256 low-rank inputs per row as four 64-wide groups.
pub const up_rank = 256;
pub const route_width_max = 256;
pub const route_top_max = 16;
pub const inline_tokens_max = 16;

fn need(ok: bool) Error!void {
    if (!ok) return error.Qwen4FusedShape;
}
fn word(value: u64) Error!u32 {
    return std.math.cast(u32, value) orelse error.Qwen4FusedOverflow;
}
fn product(factors: []const u32) Error!u64 {
    var total: u64 = 1;
    for (factors) |f| total = std.math.mul(u64, total, f) catch return error.Qwen4FusedOverflow;
    return total;
}
// Kernels form group.x * span + lane in 32 bits, so the rounded-up extent must fit as well.
fn groupsOf(count: u32, span: u32) Error!u32 {
    _ = try word(@as(u64, count) + span - 1);
    return count / span + @intFromBool(count % span != 0);
}
/// A shader loop `i < extent; i += step` from a lane's start stays in 32 bits only if its last step fits too.
fn strided(extent: u32, step: u32) Error!void {
    _ = try word(@as(u64, extent) + step - 1);
}
fn format(raw: u32) Error!Format {
    return std.enums.fromInt(Format, raw) orelse error.Qwen4FusedShape;
}
fn eps(value: f32) Error!void {
    try need(std.math.isFinite(value) and value >= 0);
}
fn norm(rows: u32, hidden: u32, streams: u32, value: f32) Error!void {
    try need(rows > 0 and hidden > 0 and streams > 0);
    try eps(value);
    _ = try word(@as(u64, streams) * hidden);
}
fn writebackThreads(hidden: u32) u32 {
    return if (hidden == 2048) 512 else 256;
}

pub fn hcNorm(p: HcNormP) Error!Launch {
    try norm(p.rows, p.hidden, p.streams, p.eps);
    try strided(p.hidden, 256);
    return .{ .groups = .{ p.streams, p.rows, 1 }, .threads = 256 };
}
pub fn hcWbNorm(p: HcWbNormP) Error!Launch {
    try norm(p.rows, p.hidden, p.streams, p.eps);
    try need(p.round_mid <= 1);
    try strided(p.hidden, writebackThreads(p.hidden));
    return .{ .groups = .{ p.streams, p.rows, 1 }, .threads = writebackThreads(p.hidden) };
}
pub fn hcMoeMixWbNorm(p: HcMoeMixWbNormP) Error!Launch {
    try norm(p.rows, p.hidden, p.streams, p.eps);
    try need(p.round_mid <= 1 and p.top > 0);
    _ = try product(&.{ p.rows, p.top, p.hidden });
    try strided(p.hidden, writebackThreads(p.hidden));
    return .{ .groups = .{ p.streams, p.rows, 1 }, .threads = writebackThreads(p.hidden) };
}
pub fn hcDownInjectAct(p: HcDownInjP) Error!Launch {
    const layout = try format(p.format);
    try need(p.rows > 0 and p.k > 0 and p.streams > 0);
    try need(p.k % @as(u32, if (layout == .q8_g64) 64 else 8) == 0);
    const columns = try word(@as(u64, p.n_down) + p.n_inj);
    try need(columns > 0);
    try strided(p.k, if (layout == .q8_g64 and p.rows == 1) 4096 else 2048); // 16 codes a lane on one Q8 row, else 8
    if (p.rows == 1) return .{ .groups = .{ try groupsOf(columns, 2), 1, 1 }, .threads = 256 };
    return .{ .groups = .{ columns, try groupsOf(p.rows, 4), 1 }, .threads = 256 };
}
pub fn hcUpMix(p: HcUpMixP) Error!Launch {
    _ = try format(p.format);
    try need(p.rows > 0 and p.hidden > 0 and p.streams > 0 and p.k == up_rank);
    _ = try word(@as(u64, p.streams) * p.hidden);
    const rows = if (p.rows == 1) 1 else try groupsOf(p.rows, 4);
    return .{ .groups = .{ try groupsOf(p.hidden, 8), rows, 1 }, .threads = 256 };
}
pub fn mtpRoute(p: MtpRouteP) Error!Launch {
    try need(p.top_k > 0 and p.top_k <= route_top_max and p.top_k <= p.width and p.width <= route_width_max);
    return .{ .groups = .{ 1, 1, 1 }, .threads = 32 };
}
fn moe(p: MtpMoeP, experts: u32) Error!void {
    try need(experts > 0 and p.top_k > 0 and p.top_k <= route_top_max and p.top_k <= experts);
    try need(p.k > 0 and p.k % 8 == 0 and p.inter > 0 and p.inter % 8 == 0 and p.hidden > 0);
    _ = try word(@as(u64, p.inter) * 2);
    try strided(p.k, 256);
    try strided(p.inter, 256);
    _ = try product(&.{ experts, p.inter, 2, p.k, 2 });
    _ = try product(&.{ experts, p.hidden, p.inter, 2 });
}
pub fn mtpGuSwiglu(p: MtpMoeP, experts: u32) Error!Launch {
    try moe(p, experts);
    return .{ .groups = .{ try groupsOf(p.inter, 4), p.top_k, 1 }, .threads = 128 };
}
pub fn mtpDownMix(p: MtpMoeP, experts: u32) Error!Launch {
    try moe(p, experts);
    return .{ .groups = .{ try groupsOf(p.hidden, 4), 1, 1 }, .threads = 128 };
}
/// The router's picks index the expert tables and its weights size the down mix.
pub fn mtpChain(route: MtpRouteP, p: MtpMoeP, experts: u32) Error!void {
    _ = try mtpRoute(route);
    try moe(p, experts);
    try need(route.width == experts and route.top_k == p.top_k);
}
fn embedding(layout: Format, hidden: u32, group: u32, vocab: u32) Error!void {
    try need(hidden > 0 and vocab > 0);
    if (layout == .q8_g64) try need(group > 0 and hidden % group == 0);
    _ = try product(&.{ vocab, hidden, 2 });
    try strided(hidden, 256);
}
pub fn mtpEmbedNorm(p: MtpEmbedNormP, vocab: u32) Error!Launch {
    try need(p.rows > 0);
    try embedding(try format(p.format), p.hidden, p.group, vocab);
    try eps(p.eps);
    _ = try word(@as(u64, p.tok_offset) + p.rows);
    return .{ .groups = .{ p.rows, 1, 1 }, .threads = 256 };
}
pub fn embedStreams(p: EmbedStreamsP) Error!Launch {
    try need(p.rows > 0 and p.streams > 0 and p.use_buf <= 1);
    try embedding(try format(p.format), p.hidden, p.group, p.vocab);
    if (p.use_buf == 0) {
        try need(p.rows <= inline_tokens_max);
    } else {
        _ = try word(@as(u64, p.tok_offset) + p.rows);
    }
    _ = try product(&.{ p.rows, p.streams, p.hidden, 2 });
    return .{ .groups = .{ p.rows, 1, 1 }, .threads = 256 };
}
pub fn bufCopy(words: u32) Error!Launch {
    try need(words > 0);
    return .{ .groups = .{ try groupsOf(words, 256), 1, 1 }, .threads = 256 };
}
