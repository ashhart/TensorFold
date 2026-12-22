//! Independent FP64 formulas, with checkpoint BF16 rounding points; shared by CUDA fixtures and host tests.
const std = @import("std");
const c = @import("contract.zig");
const rows = @import("rows.zig");
const bf = @import("bf16_round").bf16;
pub fn sum(v: []const f64, acc: ?c.Accum, order: rows.Order) f64 {
    if (acc) |a| return rows.sumIn(a, order, v);
    var s: f64 = 0;
    for (v) |x| s += x;
    return s;
}
pub fn norm(a: std.mem.Allocator, x: []const f64, acc: ?c.Accum, order: rows.Order, rounded_inv: bool) !f64 {
    const q = try a.alloc(f64, x.len);
    defer a.free(q);
    for (q, x) |*v, y| v.* = y * y;
    const inv = 1 / @sqrt(sum(q, acc, order) / @as(f64, @floatFromInt(x.len)) + @as(f64, @as(f32, 1e-6)));
    return if (rounded_inv) bf(inv) else inv;
}
pub fn prep(a: std.mem.Allocator, x: []const f64, rs: []const f64, p2: []const f64, root: f64, rout: []f64, moe: []f64, acc: ?c.Accum, order: rows.Order) !void {
    const inv = try norm(a, x, acc, order, true);
    for (x, rs, p2, rout, moe) |v, r, p, *rr, *mm| {
        const n = bf(v * inv);
        rr.* = bf(bf(n * root) * r);
        mm.* = bf(n * p);
    }
}
pub fn combine(a: std.mem.Allocator, dense: []const f64, experts: []const f64, wts: []const f64, res: []const f64, weights: [4][]const f64, scalar: f64, hidden: []f64, next: []f64, acc: ?c.Accum, order: rows.Order) !void {
    const n = dense.len;
    const mix = try a.alloc(f64, n);
    defer a.free(mix);
    const terms = try a.alloc(f64, wts.len);
    defer a.free(terms);
    for (mix, 0..) |*v, i| {
        for (terms, wts, 0..) |*t, w, j| t.* = w * experts[j * n + i];
        v.* = bf(sum(terms, acc, order));
    }
    const inv_dense = try norm(a, dense, acc, order, false);
    const inv_mix = try norm(a, mix, acc, order, false);
    for (mix, dense, weights[0], weights[1]) |*v, d, w1, w2| v.* = bf(bf(w1 * bf(d * inv_dense)) + bf(w2 * bf(v.* * inv_mix)));
    const ip = try norm(a, mix, acc, order, false);
    for (hidden, mix, res, weights[2]) |*h, v, r, w| h.* = bf(bf(r + bf(w * bf(v * ip))) * scalar);
    const inn = try norm(a, hidden, acc, order, true);
    for (next, hidden, weights[3]) |*o, h, w| o.* = bf(w * bf(h * inn));
}
/// Router stress: integer products, mirrored signs, and small residuals; all partial sums stay below 2^24.
pub fn routerStress(x: []f64, w: []f64, width: usize, seed: u64) void {
    std.debug.assert(width % 2 == 0 and width >= 64);
    const half = width / 2;
    for (x, 0..) |*v, i| v.* = if (i % width >= half and i % width < half + 8) 129 else 128;
    var prng = std.Random.DefaultPrng.init(seed);
    for (0..w.len / width) |j| for (0..half) |k| {
        const q: f64 = @floatFromInt(1 + prng.random().uintLessThan(u32, 63));
        w[j * width + k] = q;
        w[j * width + half + k] = -q;
    };
}

pub const Pick = extern struct { token: u32, nonfinite: u32 };
pub const Part = extern struct { val: f32, token: u32, nonfinite: u32 };
pub const invalid = std.math.maxInt(u32);
pub fn merge(parts: []const Part) Pick {
    var best: f32 = -std.math.inf(f32);
    var id: u32 = invalid;
    var mask: u32 = 0;
    for (parts) |p| {
        mask |= p.nonfinite;
        if (p.token != invalid and (id == invalid or p.val > best or (p.val == best and p.token < id))) {
            best = p.val;
            id = p.token;
        }
    }
    return .{ .token = if (mask != 0) invalid else id, .nonfinite = mask };
}
/// FP64 softmax/top-k independent of the CUDA warp tree. Non-finite policy is checked separately by the fixture.
pub fn route(a: std.mem.Allocator, scores: []const f64, scales: []const f64, ids: []i32, wts: []f64) !void {
    const p = try a.alloc(f64, scores.len);
    defer a.free(p);
    var mx: f64 = -std.math.inf(f64);
    for (scores) |v| mx = @max(mx, v);
    var total: f64 = 0;
    for (p, scores) |*v, x| {
        v.* = @exp(x - mx);
        total += v.*;
    }
    for (p) |*v| v.* /= total;
    var selected: f64 = 0;
    for (ids, wts) |*id, *wt| {
        var best: usize = 0;
        for (p, 0..) |v, i| if (v > p[best]) {
            best = i;
        };
        id.* = @intCast(best);
        wt.* = p[best];
        selected += wt.*;
        p[best] = -std.math.inf(f64);
    }
    for (ids, wts) |id, *wt| wt.* = wt.* / selected * scales[@intCast(id)];
}
test "Gemma MoE: independent routing ties, renormalization, and merged flags" {
    var ids: [8]i32 = undefined;
    var w: [8]f64 = undefined;
    try route(std.testing.allocator, &@as([128]f64, @splat(0)), &@as([128]f64, @splat(2)), &ids, &w);
    for (ids, w, 0..) |id, wt, i| {
        try std.testing.expectEqual(@as(i32, @intCast(i)), id);
        try std.testing.expectEqual(@as(f64, 0.25), wt);
    }
    const tied = [_]Part{ .{ .val = 3, .token = 9, .nonfinite = 0 }, .{ .val = 3, .token = 2, .nonfinite = 0 } };
    try std.testing.expectEqual(@as(u32, 2), merge(&tied).token);
    var flagged = tied;
    flagged[0].nonfinite = 1;
    flagged[1].nonfinite = 6;
    try std.testing.expectEqual(Pick{ .token = invalid, .nonfinite = 7 }, merge(&flagged));
    try std.testing.expectEqual(@as(usize, 8), @sizeOf(Pick));
    try std.testing.expectEqual(@as(usize, 12), @sizeOf(Part));
}
test "Gemma MoE: prep retains checkpoint rounding and FP32 norm stress" {
    const a = std.testing.allocator;
    var x: [2816]f64 = undefined;
    var out: [2816]f64 = undefined;
    var next: [2816]f64 = undefined;
    for (&x, 0..) |*v, i| v.* = @as(f64, @floatFromInt(i % 127)) - 63;
    const w: [2816]f64 = @splat(1);
    try prep(a, &x, &w, &w, 0.015625, &out, &next, null, .sequential);
    var sq: [2816]f64 = undefined;
    for (&sq, x) |*q, v| q.* = v * v;
    try std.testing.expectEqual(sum(&sq, null, .sequential), sum(&sq, .f32, .strided));
    try std.testing.expect(std.math.isInf(sum(&sq, .f16, .sequential)));
    try std.testing.expect(sum(&sq, .bf16, .sequential) != sum(&sq, null, .sequential));
    for (out, next) |r, m| {
        try std.testing.expect(std.math.isFinite(r));
        try std.testing.expect(std.math.isFinite(m));
    }
}

test "Gemma MoE: combine closed form and eighth-expert control" {
    const a = std.testing.allocator;
    const dense: [64]f64 = @splat(1);
    var experts: [8 * 64]f64 = @splat(1);
    const wts: [8]f64 = @splat(0.125);
    const zero: [64]f64 = @splat(0);
    const weights = [4][]const f64{ &dense, &dense, &dense, &dense };
    var hidden: [64]f64 = undefined;
    var next: [64]f64 = undefined;
    try combine(a, &dense, &experts, &wts, &zero, weights, 1, &hidden, &next, null, .sequential);
    try std.testing.expectEqualSlices(f64, &dense, &hidden);
    try std.testing.expectEqualSlices(f64, &dense, &next);
    @memset(experts[7 * 64 ..][0..32], 4);
    try combine(a, &dense, &experts, &wts, &zero, weights, 1, &hidden, &next, null, .sequential);
    var dropped: [64]f64 = undefined;
    try combine(a, &dense, experts[0 .. 7 * 64], wts[0..7], &zero, weights, 1, &dropped, &next, null, .sequential);
    try std.testing.expect(!std.mem.eql(f64, &hidden, &dropped));
}

test "Gemma MoE: last-part winner and all nonfinite flags survive a 257-part merge" {
    var parts: [257]Part = @splat(.{ .val = 1, .token = 99, .nonfinite = 0 });
    parts[256] = .{ .val = 2, .token = 17, .nonfinite = 0 };
    try std.testing.expectEqual(@as(u32, 17), merge(&parts).token);
    try std.testing.expectEqual(@as(u32, 99), merge(parts[0..256]).token);
    for ([_]u32{ 1, 2, 4, 7 }) |mask| {
        parts[256].nonfinite = mask;
        try std.testing.expectEqual(Pick{ .token = invalid, .nonfinite = mask }, merge(&parts));
        try std.testing.expectEqual(@as(u32, 0), merge(parts[0..256]).nonfinite);
    }
}

test "Gemma MoE: router integers distinguish FP16 and BF16 in every accumulator order" {
    const a = std.testing.allocator;
    const width = 2816;
    const x = try a.alloc(f64, width);
    defer a.free(x);
    const w = try a.alloc(f64, 128 * width);
    defer a.free(w);
    const terms = try a.alloc(f64, width);
    defer a.free(terms);
    for ([_]u64{ 1, 0x726f75746572, 0x67656d6d61 }) |seed| {
        routerStress(x, w, width, seed);
        var margins: [3][2]f64 = @splat(@splat(0));
        for (0..128) |j| {
            for (terms, x, w[j * width ..][0..width]) |*t, v, weight| t.* = v * weight;
            const want = sum(terms, null, .sequential);
            const allowance = @abs(want) * 0x1p-8 + 0x1p-133;
            for (std.enums.values(rows.Order), 0..) |order, oi| {
                try std.testing.expectEqual(want, sum(terms, .f32, order));
                for ([_]c.Accum{ .f16, .bf16 }, 0..) |acc, ai| {
                    const got = sum(terms, acc, order);
                    const miss = if (std.math.isFinite(got)) @abs(got - want) / allowance else std.math.inf(f64);
                    margins[oi][ai] = @max(margins[oi][ai], miss);
                }
            }
        }
        for (margins) |m| for (m) |v| {
            try std.testing.expect(v >= 100);
        };
    }
}
