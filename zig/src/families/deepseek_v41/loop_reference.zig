//! Serial host arithmetic for the R5-A entry and projection deltas.
const std = @import("std");
const bf16 = @import("core").bf16_round;
const adapter = @import("loop_adapter.zig");
const Pair = adapter.Pair;

fn rms(x: []const f32) f32 {
    @setFloatMode(.strict);
    var sum: f32 = 0;
    for (x) |v| sum += v * v;
    return @sqrt(sum / @as(f32, @floatFromInt(x.len)) + 1e-6);
}

/// Ascending K, one FP32 fused multiply-add at each step, with a FP32 accumulator and no intermediate narrowing.
pub fn lowRank(x: []const f32, w: Pair, mid: []f32, out: []f32) !void {
    @setFloatMode(.strict);
    if (x.len != w.a.rows or mid.len != w.a.cols or mid.len != w.b.rows or out.len != w.b.cols)
        return error.BadLoopReferenceShape;
    @memset(mid, 0);
    for (x, 0..) |v, k| for (mid, 0..) |*sum, j| {
        sum.* = @mulAdd(f32, v, w.a.row(k)[j], sum.*);
    };
    @memset(out, 0);
    for (mid, 0..) |v, k| for (out, 0..) |*sum, j| {
        sum.* = @mulAdd(f32, v, w.b.row(k)[j], sum.*);
    };
}

pub const Work = struct { pair: []f32, mid: []f32, delta: []f32 };

/// Entry for one token and one mHC stream. The prior precedes the anchor in A's input.
pub fn entry(anchor: []align(1) const u16, prior: []align(1) const u16, w: adapter.Entry, stream: usize, work: Work, out: []u16) !void {
    @setFloatMode(.strict);
    const d = anchor.len;
    if (d == 0 or prior.len != d or out.len != d or w.gm.cols != d or w.gs.cols != d or
        stream >= w.gm.rows or stream >= w.gs.rows or work.pair.len != 2 * d or work.delta.len != d)
        return error.BadLoopReferenceShape;
    if (w.zero) {
        @memcpy(out, anchor);
        return;
    }
    const ns = work.pair[0..d];
    const na = work.pair[d..];
    for (anchor, prior, na, ns) |a, s, *av, *sv| {
        av.* = bf16.value(a);
        sv.* = bf16.value(s);
    }
    const a_rms = rms(na);
    const s_rms = rms(ns);
    for (na, ns) |*a, *s| {
        a.* /= a_rms;
        s.* /= s_rms;
    }
    const match = a_rms / rms(ns);
    try lowRank(work.pair, w.factor, work.mid, work.delta);
    for (out, anchor, ns, w.gs.row(stream), w.gm.row(stream), work.delta) |*dst, bits, prev, gs, gm, delta| {
        const x = bf16.value(bits);
        const correction = std.math.tanh(gs) * (prev * match - x);
        dst.* = bf16.bits((x + correction) + gm * delta);
    }
}

/// Trainer projection rounding on BF16 output sites, after all inputs to this rank's delta are accounted for.
pub fn deltaBf16(raw: f32, scale: f32) u16 {
    return bf16.bits(raw * scale);
}

/// The reference's BF16 addition with a separate rounding of the adapter projection.
pub fn addBf16(base: u16, delta: u16) u16 {
    return bf16.bits(bf16.value(base) + bf16.value(delta));
}

/// Row-parallel sites with reduce_results sum their two narrowed delta partials before the final BF16 addition.
pub fn addReduced(base: u16, rank0: u16, rank1: u16) u16 {
    return addBf16(base, addBf16(rank0, rank1));
}

test "inner products follow left-to-right FP32 and projection rounding stays separate" {
    const t = std.testing;
    const w: Pair = .{
        .a = .{ .words = &.{ 16777216, 1, -16777216 }, .rows = 3, .cols = 1, .stride = 1 },
        .b = .{ .words = &.{2}, .rows = 1, .cols = 1, .stride = 1 },
    };
    var mid: [1]f32 = undefined;
    var out: [1]f32 = undefined;
    try lowRank(&.{ 1, 1, 1 }, w, &mid, &out);
    try t.expectEqual(@as(f32, 0), out[0]);
    try t.expectEqual(@as(u16, 0x3f81), addBf16(0x3f80, deltaBf16(0x1p-8 + 0x1p-14, 1)));
    try t.expectEqual(@as(u16, 0x3f81), addReduced(0x3f80, 0x3b80, 0x3b80));
}

test "workspace entry keeps zero gates exact and concatenates prior before anchor" {
    const t = std.testing;
    const m = adapter.Matrix;
    var w: adapter.Entry = .{
        .factor = .{
            .a = m{ .words = &.{ 1, 0 }, .rows = 2, .cols = 1, .stride = 1 },
            .b = m{ .words = &.{1}, .rows = 1, .cols = 1, .stride = 1 },
        },
        .gm = m{ .words = &.{1}, .rows = 1, .cols = 1, .stride = 1 },
        .gs = m{ .words = &.{0}, .rows = 1, .cols = 1, .stride = 1 },
        .zero = false,
    };
    var pair: [2]f32 = undefined;
    var mid: [1]f32 = undefined;
    var delta: [1]f32 = undefined;
    var out: [1]u16 = undefined;
    const work: Work = .{ .pair = &pair, .mid = &mid, .delta = &delta };
    try entry(&.{0x3f80}, &.{0xbf80}, w, 0, work, &out);
    try t.expect(@abs(bf16.value(out[0])) < 1e-5);
    w.zero = true;
    try entry(&.{0x8000}, &.{0x7f80}, w, 0, work, &out);
    try t.expectEqual(@as(u16, 0x8000), out[0]);
}
