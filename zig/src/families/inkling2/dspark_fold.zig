//! The DSpark head folded into the target's unembedding once at load, in binary64, for Metal and XPU.
const std = @import("std");
const bf = @import("bf16_round");

/// Where fold row v, rank column r lands: XPU reads fold[v][r], Metal reads Φ[r][v].
pub const Layout = enum { vocab_major, rank_major };

/// The reference's binary64 dot, rounded once through binary32 to bf16.
fn dot(u: []const f64, w: []const f64) u16 {
    std.debug.assert(u.len == w.len);
    var sum: f64 = 0;
    for (u, w) |x, y| sum += x * y;
    return bf.bits(@floatCast(sum));
}

const Work = struct {
    unembed: []align(1) const u16,
    hw: []const f64, // hidden_out transposed: [rank][hidden]
    hb: []const f64,
    u: []f64,
    fold: []u16,
    beta: []u16,
    rank: usize,
    layout: Layout,
    begin: usize,
    end: usize,

    fn run(w: *const Work) void {
        const hidden = w.hb.len;
        const vocabulary = w.beta.len;
        for (w.begin..w.end) |v| {
            for (w.u, w.unembed[v * hidden ..][0..hidden]) |*x, h| x.* = bf.value(h);
            for (0..w.rank) |r| {
                const at = switch (w.layout) {
                    .vocab_major => v * w.rank + r,
                    .rank_major => r * vocabulary + v,
                };
                w.fold[at] = dot(w.u, w.hw[r * hidden ..][0..hidden]);
            }
            w.beta[v] = dot(w.u, w.hb);
        }
    }
};

/// fold(v, r) = bf16(f32(f64(U[v]) . f64(hidden_out[:, r]))), beta[v] likewise for the bias; `threads` workers.
pub fn fold(
    a: std.mem.Allocator,
    unembed: []align(1) const u16,
    hidden_weight: []align(1) const u16,
    hidden_bias: []align(1) const u16,
    rank: usize,
    out: []u16,
    beta: []u16,
    layout: Layout,
    threads: usize,
) !void {
    const v = beta.len;
    const hidden = hidden_bias.len;
    if (v == 0 or hidden == 0 or rank == 0 or unembed.len != v * hidden or hidden_weight.len != hidden * rank or
        out.len != v * rank) return error.DSparkFoldShape;
    const hw = try a.alloc(f64, hidden * rank);
    defer a.free(hw);
    const hb = try a.alloc(f64, hidden);
    defer a.free(hb);
    for (hidden_weight, 0..) |h, i| hw[(i % rank) * hidden + i / rank] = bf.value(h);
    for (hb, hidden_bias) |*x, h| x.* = bf.value(h);
    const count = @max(1, @min(@min(threads, 32), v));
    const rows = try a.alloc(f64, count * hidden);
    defer a.free(rows);
    const chunk = (v + count - 1) / count;
    var work: [32]Work = undefined;
    var spawned: [32]?std.Thread = @splat(null);
    for (0..count) |i| {
        const begin = @min(i * chunk, v);
        work[i] = .{
            .unembed = unembed,
            .hw = hw,
            .hb = hb,
            .u = rows[i * hidden ..][0..hidden],
            .fold = out,
            .beta = beta,
            .rank = rank,
            .layout = layout,
            .begin = begin,
            .end = @min(begin + chunk, v),
        };
        spawned[i] = std.Thread.spawn(.{}, Work.run, .{&work[i]}) catch null;
        if (spawned[i] == null) work[i].run();
    }
    for (spawned) |thread| if (thread) |t| t.join();
}

const hidden_t = 2304;
const rank_t = 256;

test "the fold is the binary64 dot, in either layout" {
    const gpa = std.testing.allocator;
    const n = 5;
    var u: [n * hidden_t]u16 = @splat(0);
    var w: [hidden_t * rank_t]u16 = @splat(0);
    var b: [hidden_t]u16 = @splat(0);
    u[2 * hidden_t + 7] = bf.bits(2);
    u[4 * hidden_t + 1] = bf.bits(1);
    w[7 * rank_t + 3] = bf.bits(1.5); // hidden row 7, rank column 3 in the checkpoint's row-major layout
    w[1 * rank_t + 255] = bf.bits(-1);
    b[7] = bf.bits(0.5);
    for ([_]Layout{ .vocab_major, .rank_major }) |layout| {
        const hit_a: usize = if (layout == .vocab_major) 2 * rank_t + 3 else 3 * n + 2;
        const hit_b: usize = if (layout == .vocab_major) 4 * rank_t + 255 else 255 * n + 4;
        var out: [n * rank_t]u16 = undefined;
        var beta: [n]u16 = undefined;
        try fold(gpa, &u, &w, &b, rank_t, &out, &beta, layout, 3);
        try std.testing.expectEqual(bf.bits(3), out[hit_a]);
        try std.testing.expectEqual(bf.bits(-1), out[hit_b]);
        try std.testing.expectEqual(bf.bits(1), beta[2]);
        for (out, 0..) |x, i| if (i != hit_a and i != hit_b) try std.testing.expectEqual(@as(u16, 0), x);
        for (beta, 0..) |x, i| if (i != 2) try std.testing.expectEqual(@as(u16, 0), x);
    }
}

test "the binary64 fold does not collapse a discriminating binary32 intermediate" {
    var u: [4]f64 = @splat(0);
    u[0] = 1;
    u[1] = 0x1p-8;
    u[2] = 0x1p-24;
    u[3] = 0x1p-24;
    const w: [4]f64 = @splat(1);
    try std.testing.expectEqual(@as(f32, 1.0078125), bf.value(dot(&u, &w)));
    var sum: f32 = 0;
    for (u, w) |x, y| sum += @as(f32, @floatCast(x * y));
    try std.testing.expectEqual(@as(f32, 1), bf.value(bf.bits(sum)));
}

test "every shape is checked, one worker equals many and the layouts transpose" {
    const gpa = std.testing.allocator;
    var u: [hidden_t]u16 = @splat(0);
    var w: [hidden_t * rank_t]u16 = @splat(0);
    var o: [rank_t]u16 = undefined;
    var beta: [1]u16 = undefined;
    try std.testing.expectError(error.DSparkFoldShape, fold(gpa, &.{}, &w, &u, rank_t, &o, &beta, .vocab_major, 1));
    try std.testing.expectError(error.DSparkFoldShape, fold(gpa, &u, w[1..], &u, rank_t, &o, &beta, .rank_major, 1));
    var big: [7 * hidden_t]u16 = undefined;
    for (&big, 0..) |*x, i| x.* = bf.bits(@floatFromInt(i % 13));
    for (&w, 0..) |*x, i| x.* = bf.bits(@floatFromInt(i % 5));
    var one: [7 * rank_t]u16 = undefined;
    var many: [7 * rank_t]u16 = undefined;
    var phi: [7 * rank_t]u16 = undefined;
    var b1: [7]u16 = undefined;
    var b2: [7]u16 = undefined;
    var b3: [7]u16 = undefined;
    try fold(gpa, &big, &w, big[0..hidden_t], rank_t, &one, &b1, .vocab_major, 1);
    try fold(gpa, &big, &w, big[0..hidden_t], rank_t, &many, &b2, .vocab_major, 4);
    try fold(gpa, &big, &w, big[0..hidden_t], rank_t, &phi, &b3, .rank_major, 8);
    try std.testing.expectEqualSlices(u16, &one, &many);
    try std.testing.expectEqualSlices(u16, &b1, &b2);
    try std.testing.expectEqualSlices(u16, &b1, &b3);
    for (0..7) |v| for (0..rank_t) |r| try std.testing.expectEqual(one[v * rank_t + r], phi[r * 7 + v]);
}
