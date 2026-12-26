//! Admission gate: picks an exact snapshot thaw or recompute from tokens, using manifest match and measured rates.
const std = @import("std");
const format = @import("format.zig");

pub const Route = enum { snapshot, recompute };

pub const Reason = enum {
    exact_snapshot,
    model_mismatch,
    contract_mismatch,
    backend_mismatch,
    layout_mismatch,
    shape_mismatch,
    slower_than_recompute,
    deadline_exceeded,
};

pub const Target = struct {
    model_digest: [32]u8,
    contract_digest: [32]u8,
    backend: format.BackendKind,
    kv_layout: format.KvLayout,
    layers: u32,
    kv_heads: u32,
    head_dim: u32,
    vocab_size: u32,
};

pub const Rates = struct {
    prefill_tokens_per_s: f64 = 0,
    snapshot_read_bytes_per_s: f64 = 0,
    snapshot_decode_bytes_per_s: f64 = 0,
    deadline_ms: u64 = 0,
};

pub const Decision = struct {
    route: Route,
    reason: Reason,
    restore_ms: ?u64 = null,
    recompute_ms: ?u64 = null,
};

/// The first manifest field that differs, or null when the snapshot's state can be restored exactly.
pub fn mismatch(header: format.Header, target: Target) ?Reason {
    if (!std.mem.eql(u8, &header.model_digest, &target.model_digest)) return .model_mismatch;
    if (!std.mem.eql(u8, &header.contract_digest, &target.contract_digest)) return .contract_mismatch;
    if (header.backend != target.backend) return .backend_mismatch;
    if (header.kv_layout != target.kv_layout) return .layout_mismatch;
    if (header.layers != target.layers or header.kv_heads != target.kv_heads or
        header.head_dim != target.head_dim or header.vocab_size != target.vocab_size) return .shape_mismatch;
    return null;
}

/// Chooses the route. A matching manifest defaults to the exact snapshot; complete measured rates may overturn it.
pub fn decide(header: format.Header, target: Target, rates: Rates) Decision {
    if (mismatch(header, target)) |reason| return .{ .route = .recompute, .reason = reason };
    if (!measured(rates)) return .{ .route = .snapshot, .reason = .exact_snapshot };
    const restore_ms = restoreCostMs(header, rates);
    const recompute_ms = recomputeCostMs(header.seq_len, rates);
    if (rates.deadline_ms > 0 and restore_ms > rates.deadline_ms and recompute_ms <= rates.deadline_ms)
        return .{ .route = .recompute, .reason = .deadline_exceeded, .restore_ms = restore_ms, .recompute_ms = recompute_ms };
    if (restore_ms >= recompute_ms)
        return .{ .route = .recompute, .reason = .slower_than_recompute, .restore_ms = restore_ms, .recompute_ms = recompute_ms };
    return .{ .route = .snapshot, .reason = .exact_snapshot, .restore_ms = restore_ms, .recompute_ms = recompute_ms };
}

fn measured(rates: Rates) bool {
    return usable(rates.prefill_tokens_per_s) and usable(rates.snapshot_read_bytes_per_s) and usable(rates.snapshot_decode_bytes_per_s);
}

fn usable(value: f64) bool {
    return std.math.isFinite(value) and value > 0;
}

fn restoreCostMs(header: format.Header, rates: Rates) u64 {
    const read_s = @as(f64, @floatFromInt(header.total_file_bytes)) / rates.snapshot_read_bytes_per_s;
    const decode_s = @as(f64, @floatFromInt(header.uncompressed_bytes)) / rates.snapshot_decode_bytes_per_s;
    return milliseconds(read_s + decode_s);
}

fn recomputeCostMs(tokens: u32, rates: Rates) u64 {
    return milliseconds(@as(f64, @floatFromInt(tokens)) / rates.prefill_tokens_per_s);
}

fn milliseconds(seconds: f64) u64 {
    if (std.math.isPositiveInf(seconds)) return std.math.maxInt(u64);
    if (!std.math.isFinite(seconds) or seconds <= 0) return 0;
    const ms = seconds * 1000.0;
    if (ms >= @as(f64, @floatFromInt(std.math.maxInt(u64)))) return std.math.maxInt(u64);
    return @intFromFloat(@ceil(ms));
}

fn testHeader(model: [32]u8, contract: [32]u8, seq_len: u32) format.Header {
    var h: format.Header = undefined;
    h.backend = .cpu_gguf_f32;
    h.kv_layout = .f32_split16;
    h.layers = 2;
    h.kv_heads = 2;
    h.head_dim = 16;
    h.seq_len = seq_len;
    h.vocab_size = 16;
    h.total_file_bytes = 1 << 30;
    h.uncompressed_bytes = 2 << 30;
    h.model_digest = model;
    h.contract_digest = contract;
    return h;
}

test "gate: a matching manifest defaults to the exact snapshot without measured rates" {
    const model: [32]u8 = @splat(1);
    const contract: [32]u8 = @splat(2);
    const header = testHeader(model, contract, 4000);
    const target: Target = .{ .model_digest = model, .contract_digest = contract, .backend = .cpu_gguf_f32, .kv_layout = .f32_split16, .layers = 2, .kv_heads = 2, .head_dim = 16, .vocab_size = 16 };
    const decision = decide(header, target, .{});
    try std.testing.expectEqual(Route.snapshot, decision.route);
    try std.testing.expectEqual(Reason.exact_snapshot, decision.reason);
    try std.testing.expect(decision.restore_ms == null and decision.recompute_ms == null);
}

test "gate: any manifest difference refuses the snapshot and recomputes" {
    const model: [32]u8 = @splat(1);
    const contract: [32]u8 = @splat(2);
    const header = testHeader(model, contract, 4000);
    const cases = [_]struct { Target, Reason }{
        .{ .{ .model_digest = @splat(9), .contract_digest = contract, .backend = .cpu_gguf_f32, .kv_layout = .f32_split16, .layers = 2, .kv_heads = 2, .head_dim = 16, .vocab_size = 16 }, .model_mismatch },
        .{ .{ .model_digest = model, .contract_digest = @splat(9), .backend = .cpu_gguf_f32, .kv_layout = .f32_split16, .layers = 2, .kv_heads = 2, .head_dim = 16, .vocab_size = 16 }, .contract_mismatch },
        .{ .{ .model_digest = model, .contract_digest = contract, .backend = .metal_bf16, .kv_layout = .f32_split16, .layers = 2, .kv_heads = 2, .head_dim = 16, .vocab_size = 16 }, .backend_mismatch },
        .{ .{ .model_digest = model, .contract_digest = contract, .backend = .cpu_gguf_f32, .kv_layout = .bf16, .layers = 2, .kv_heads = 2, .head_dim = 16, .vocab_size = 16 }, .layout_mismatch },
        .{ .{ .model_digest = model, .contract_digest = contract, .backend = .cpu_gguf_f32, .kv_layout = .f32_split16, .layers = 3, .kv_heads = 2, .head_dim = 16, .vocab_size = 16 }, .shape_mismatch },
        .{ .{ .model_digest = model, .contract_digest = contract, .backend = .cpu_gguf_f32, .kv_layout = .f32_split16, .layers = 2, .kv_heads = 4, .head_dim = 16, .vocab_size = 16 }, .shape_mismatch },
        .{ .{ .model_digest = model, .contract_digest = contract, .backend = .cpu_gguf_f32, .kv_layout = .f32_split16, .layers = 2, .kv_heads = 2, .head_dim = 8, .vocab_size = 16 }, .shape_mismatch },
        .{ .{ .model_digest = model, .contract_digest = contract, .backend = .cpu_gguf_f32, .kv_layout = .f32_split16, .layers = 2, .kv_heads = 2, .head_dim = 16, .vocab_size = 32 }, .shape_mismatch },
    };
    for (cases) |case| {
        const decision = decide(header, case[0], .{});
        try std.testing.expectEqual(Route.recompute, decision.route);
        try std.testing.expectEqual(case[1], decision.reason);
    }
}

test "gate: measured rates pick the faster route, ties go to recompute and a deadline can force it" {
    const model: [32]u8 = @splat(1);
    const contract: [32]u8 = @splat(2);
    const header = testHeader(model, contract, 4000);
    const target: Target = .{ .model_digest = model, .contract_digest = contract, .backend = .cpu_gguf_f32, .kv_layout = .f32_split16, .layers = 2, .kv_heads = 2, .head_dim = 16, .vocab_size = 16 };
    // 1 GiB at 1 GiB/s plus 2 GiB at 2 GiB/s = 2000 ms; 4000 tokens at 100 tok/s = 40000 ms.
    const slow_prefill: Rates = .{ .prefill_tokens_per_s = 100, .snapshot_read_bytes_per_s = 1 << 30, .snapshot_decode_bytes_per_s = 2 << 30, .deadline_ms = 0 };
    const fast = decide(header, target, slow_prefill);
    try std.testing.expectEqual(Route.snapshot, fast.route);
    try std.testing.expectEqual(@as(?u64, 2000), fast.restore_ms);
    try std.testing.expectEqual(@as(?u64, 40000), fast.recompute_ms);
    // 4000 tokens at 4000 tok/s = 1000 ms beats the 2000 ms restore.
    const fast_prefill: Rates = .{ .prefill_tokens_per_s = 4000, .snapshot_read_bytes_per_s = 1 << 30, .snapshot_decode_bytes_per_s = 2 << 30 };
    const recomputed = decide(header, target, fast_prefill);
    try std.testing.expectEqual(Route.recompute, recomputed.route);
    try std.testing.expectEqual(Reason.slower_than_recompute, recomputed.reason);
    try std.testing.expectEqual(@as(?u64, 1000), recomputed.recompute_ms);
    // The restore misses a 1500 ms deadline while recompute meets it.
    const deadline: Rates = .{ .prefill_tokens_per_s = 4000, .snapshot_read_bytes_per_s = 1 << 30, .snapshot_decode_bytes_per_s = 2 << 30, .deadline_ms = 1500 };
    const late = decide(header, target, deadline);
    try std.testing.expectEqual(Route.recompute, late.route);
    try std.testing.expectEqual(Reason.deadline_exceeded, late.reason);
    // Equal costs go to recompute so a slower or unpriced snapshot is never assumed free.
    const tie: Rates = .{ .prefill_tokens_per_s = 2000, .snapshot_read_bytes_per_s = 1 << 30, .snapshot_decode_bytes_per_s = 2 << 30 };
    const even = decide(header, target, tie);
    try std.testing.expectEqual(Route.recompute, even.route);
    try std.testing.expectEqual(Reason.slower_than_recompute, even.reason);
    // Incomplete or invalid rates fall back to the exact snapshot.
    const partial: Rates = .{ .prefill_tokens_per_s = 100 };
    try std.testing.expectEqual(Route.snapshot, decide(header, target, partial).route);
    const nan: Rates = .{ .prefill_tokens_per_s = std.math.nan(f64), .snapshot_read_bytes_per_s = 1, .snapshot_decode_bytes_per_s = 1 };
    try std.testing.expectEqual(Route.snapshot, decide(header, target, nan).route);
}

test "gate: tiny positive finite rates saturate overflow to maxInt(u64), never zero" {
    const model: [32]u8 = @splat(1);
    const contract: [32]u8 = @splat(2);
    const header = testHeader(model, contract, 4000);
    const target: Target = .{
        .model_digest = model,
        .contract_digest = contract,
        .backend = .cpu_gguf_f32,
        .kv_layout = .f32_split16,
        .layers = 2,
        .kv_heads = 2,
        .head_dim = 16,
        .vocab_size = 16,
    };
    const tiny_read = decide(header, target, .{
        .prefill_tokens_per_s = 1000,
        .snapshot_read_bytes_per_s = 1e-305,
        .snapshot_decode_bytes_per_s = 1 << 30,
    });
    try std.testing.expectEqual(Route.recompute, tiny_read.route);
    try std.testing.expectEqual(Reason.slower_than_recompute, tiny_read.reason);
    try std.testing.expectEqual(@as(?u64, std.math.maxInt(u64)), tiny_read.restore_ms);
    const tiny_prefill = decide(header, target, .{
        .prefill_tokens_per_s = 1e-305,
        .snapshot_read_bytes_per_s = 1 << 30,
        .snapshot_decode_bytes_per_s = 2 << 30,
    });
    try std.testing.expectEqual(Route.snapshot, tiny_prefill.route);
    try std.testing.expectEqual(@as(?u64, std.math.maxInt(u64)), tiny_prefill.recompute_ms);
}
