//! Roofline draft horizon: the per-round draft depth that maximises a batch's expected goodput.
const std = @import("std");
const ms = @import("multi_stream_spec.zig");

/// One planning question; every hardware figure must be finite and positive.
pub const Inputs = struct {
    batch_size: u32,
    dram_bw_gb_s: f64,
    peak_tflops: f64,
    active_bytes_per_step: f64,
    accept_rate_ewma: f64,
    max_k: u8,
    min_k: u8 = 1,
    kv_headroom_tokens: u64,
    /// FLOPs one verified token spends per weight byte read (2 = one multiply-add per byte).
    flops_per_byte: f64 = 2.0,
};

/// What set the depth: draft cap, KV headroom (first when plain decode cannot fit), compute ridge, or a 0 rate.
pub const Bound = enum(u8) { depth_cap, kv, compute, no_gain };

pub const Plan = struct {
    k: u8,
    bound: Bound,
    rows: u64,
    accept_q16: u32,
    ridge_tokens: f64,
    expected_tokens: f64,
    step_seconds: f64,
    tokens_per_second: f64,
};

pub const Error = error{ BadBatch, NonFinite, NonPositive, AcceptRate, DepthRange, NoKvHeadroom };

/// At 1/65536 accept-rate steps, EWMA values within the same rounding bucket give identical plans.
pub const accept_one: u32 = 1 << 16;

/// The depth `k` in `{0} ∪ [max(min_k, 1), cap]` with the highest roofline goodput; ties keep the smaller `k`.
pub fn plan(in: Inputs) Error!Plan {
    try check(in);
    const b: u64 = in.batch_size;
    const q16 = quantize(in.accept_rate_ewma);
    const alpha = @as(f64, @floatFromInt(q16)) / @as(f64, @floatFromInt(accept_one));
    const ridge = ridgeTokens(in);
    if (!std.math.isFinite(ridge) or !(ridge > 0)) return error.NonFinite;
    const kv_cap: u64 = (in.kv_headroom_tokens / b) -| 1;
    const fits_plain = in.kv_headroom_tokens >= b;
    const cap: u8 = if (!fits_plain) 0 else @intCast(@min(kv_cap, in.max_k));
    var best: u8 = 0;
    var best_score = score(1.0, ridge, b);
    var expected: f64 = 1.0;
    var term: f64 = 1.0;
    var k: u8 = 1;
    while (k <= cap) : (k += 1) {
        term *= alpha;
        expected += term;
        if (k < in.min_k) continue;
        const s = score(expected, ridge, b * (k + 1));
        if (s > best_score) {
            best = k;
            best_score = s;
        }
    }
    const kv_binds = !fits_plain or kv_cap < in.max_k;
    return finish(in, best, boundOf(q16, best, cap, fits_plain, kv_binds), q16, alpha, ridge);
}

/// Fail-closed depth for callers that only need `k`: any refused input plans plain decoding.
pub fn depth(in: Inputs) u8 {
    const p = plan(in) catch return 0;
    return p.k;
}

/// The plan for every batch size 1..64 under one hardware profile; `in.batch_size` is ignored.
pub fn table(in: Inputs) Error![ms.max_batch]Plan {
    var out: [ms.max_batch]Plan = undefined;
    for (&out, 1..) |*p, b| {
        var each = in;
        each.batch_size = @intCast(b);
        p.* = try plan(each);
    }
    return out;
}

/// Tokens one weight pass can verify before compute, not DRAM, sets the step time.
pub fn ridgeTokens(in: Inputs) f64 {
    return (in.peak_tflops * 1000.0) / (in.dram_bw_gb_s * in.flops_per_byte);
}

/// Expected tokens one stream emits for depth `k` at accept rate `alpha`: 1 + alpha + ... + alpha^k.
pub fn expectedTokens(alpha: f64, k: u8) f64 {
    var expected: f64 = 1.0;
    var term: f64 = 1.0;
    for (0..k) |_| {
        term *= alpha;
        expected += term;
    }
    return expected;
}

fn boundOf(q16: u32, best: u8, cap: u8, fits_plain: bool, kv_binds: bool) Bound {
    if (!fits_plain) return .kv;
    if (q16 == 0) return .no_gain;
    if (best < cap) return .compute;
    return if (kv_binds) .kv else .depth_cap;
}

fn score(expected: f64, ridge: f64, rows: u64) f64 {
    return expected / @max(ridge, @as(f64, @floatFromInt(rows)));
}

fn quantize(alpha: f64) u32 {
    return @intFromFloat(@round(alpha * @as(f64, @floatFromInt(accept_one))));
}

fn check(in: Inputs) Error!void {
    if (in.batch_size == 0 or in.batch_size > ms.max_batch) return error.BadBatch;
    for ([_]f64{ in.dram_bw_gb_s, in.peak_tflops, in.active_bytes_per_step, in.flops_per_byte }) |x| {
        if (!std.math.isFinite(x)) return error.NonFinite;
        if (!(x > 0)) return error.NonPositive;
    }
    const a = in.accept_rate_ewma;
    if (!std.math.isFinite(a) or a < 0 or a > 1) return error.AcceptRate;
    if (in.max_k > ms.max_depth or in.min_k > in.max_k) return error.DepthRange;
    if (in.kv_headroom_tokens == 0) return error.NoKvHeadroom;
}

fn finish(in: Inputs, k: u8, bound: Bound, q16: u32, alpha: f64, ridge: f64) Error!Plan {
    const rows = @as(u64, in.batch_size) * (@as(u64, k) + 1);
    const expected = expectedTokens(alpha, k);
    const bytes_per_s = in.dram_bw_gb_s * 1e9;
    const step = in.active_bytes_per_step / bytes_per_s * @max(1.0, @as(f64, @floatFromInt(rows)) / ridge);
    if (!std.math.isFinite(step) or !(step > 0)) return error.NonFinite;
    const throughput = @as(f64, @floatFromInt(in.batch_size)) * expected / step;
    if (!std.math.isFinite(throughput) or !(throughput > 0)) return error.NonFinite;
    return .{
        .k = k,
        .bound = bound,
        .rows = rows,
        .accept_q16 = q16,
        .ridge_tokens = ridge,
        .expected_tokens = expected,
        .step_seconds = step,
        .tokens_per_second = throughput,
    };
}

test "expected tokens is the truncated geometric series" {
    try std.testing.expectEqual(@as(f64, 1), expectedTokens(0.5, 0));
    try std.testing.expectEqual(@as(f64, 1.75), expectedTokens(0.5, 2));
    try std.testing.expectEqual(@as(f64, 5), expectedTokens(1.0, 4));
}
