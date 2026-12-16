//! Softmax attention in the FP64 oracle: exact hand-computed controls plus an independently written reference.
const std = @import("std");
const ir = @import("ir.zig");
const interp = @import("interp.zig");
const testing = std.testing;

const Shape = struct { rows: u32, keys: u32, q_heads: u32, kv_heads: u32, head_dim: u32, scale: f64 = 1.0, causal: bool = true };

/// Builds q/k/v inputs and one attention node, evaluates it over a NaN-filled output, and returns an owned copy.
fn attend(a: std.mem.Allocator, s: Shape, q: []const f64, k: []const f64, v: []const f64) ![]f64 {
    var g = ir.Graph.init(a, "attn");
    defer g.deinit();
    const qt = try g.addInput("q", s.rows, s.q_heads * s.head_dim, .f32);
    const kt = try g.addInput("k", s.keys, s.kv_heads * s.head_dim, .f32);
    const vt = try g.addInput("v", s.keys, s.kv_heads * s.head_dim, .f32);
    const op: ir.Op = .{ .attn_dot = .{ .q = qt, .k = kt, .v = vt, .head_dim = s.head_dim, .scale = s.scale, .causal = s.causal } };
    const out = try g.addOp("attn", op, s.rows, s.q_heads * s.head_dim, .f32);
    var env = try interp.Env.init(a, &g);
    defer env.deinit();
    env.set(qt, q);
    env.set(kt, k);
    env.set(vt, v);
    @memset(env.slots[out], std.math.nan(f64));
    try interp.eval(&g, &env);
    return a.dupe(f64, env.get(out));
}

test "graph attention: one key with q = k = 0 and v = 2 returns v exactly" {
    const y = try attend(testing.allocator, .{ .rows = 1, .keys = 1, .q_heads = 1, .kv_heads = 1, .head_dim = 1 }, &.{0}, &.{0}, &.{2});
    defer testing.allocator.free(y);
    try testing.expectEqualSlices(f64, &.{2}, y);
}

test "graph attention: two causal rows write both rows, the second averaging both keys" {
    const a = testing.allocator;
    const causal = try attend(a, .{ .rows = 2, .keys = 2, .q_heads = 1, .kv_heads = 1, .head_dim = 1 }, &.{ 0, 0 }, &.{ 0, 0 }, &.{ 2, 4 });
    defer a.free(causal);
    try testing.expectEqualSlices(f64, &.{ 2, 3 }, causal);
    const full = try attend(a, .{ .rows = 2, .keys = 2, .q_heads = 1, .kv_heads = 1, .head_dim = 1, .causal = false }, &.{ 0, 0 }, &.{ 0, 0 }, &.{ 2, 4 });
    defer a.free(full);
    try testing.expectEqualSlices(f64, &.{ 3, 3 }, full);
}

test "graph attention: a cached key prefix stays visible to every causal query row" {
    const a = testing.allocator;
    const v = [_]f64{ 1, 3, 8 };
    const y = try attend(a, .{ .rows = 2, .keys = 3, .q_heads = 1, .kv_heads = 1, .head_dim = 1 }, &.{ 0, 0 }, &.{ 0, 0, 0 }, &v);
    defer a.free(y);
    try testing.expectEqualSlices(f64, &.{ 2, 4 }, y);
}

test "graph attention: softmax weights follow the scaled scores and every head reads its own kv head" {
    const a = testing.allocator;
    const l3 = @log(3.0);
    const y = try attend(a, .{ .rows = 1, .keys = 2, .q_heads = 2, .kv_heads = 1, .head_dim = 1, .scale = 0.5, .causal = false }, &.{ 2, 0 }, &.{ 0, l3 }, &.{ 1, 5 });
    defer a.free(y);
    try testing.expectApproxEqRel(@as(f64, 4), y[0], 1e-15);
    try testing.expectEqual(@as(f64, 3), y[1]);
    const gqa = try attend(a, .{ .rows = 1, .keys = 1, .q_heads = 4, .kv_heads = 2, .head_dim = 1 }, &.{ 9, -9, 4, -4 }, &.{ 1, 2 }, &.{ 7, -5 });
    defer a.free(gqa);
    try testing.expectEqualSlices(f64, &.{ 7, 7, -5, -5 }, gqa);
}

/// Textbook form written apart from interp: masked score matrix, row softmax normalized first, then P times V.
fn reference(a: std.mem.Allocator, s: Shape, q: []const f64, k: []const f64, v: []const f64) ![]f64 {
    const hd: usize = s.head_dim;
    const qc = s.q_heads * hd;
    const kc = s.kv_heads * hd;
    const out = try a.alloc(f64, s.rows * qc);
    errdefer a.free(out);
    const p = try a.alloc(f64, @as(usize, s.rows) * s.keys);
    defer a.free(p);
    for (0..s.q_heads) |h| {
        const kh = h / (s.q_heads / s.kv_heads);
        for (0..s.rows) |r| {
            const row = p[r * s.keys ..][0..s.keys];
            for (row, 0..) |*pj, j| {
                const masked = s.causal and j + s.rows > r + s.keys;
                var dot: f64 = 0.0;
                for (0..hd) |i| dot += q[r * qc + h * hd + i] * k[j * kc + kh * hd + i];
                pj.* = if (masked) -std.math.inf(f64) else dot * s.scale;
            }
            const m = std.mem.max(f64, row);
            var sum: f64 = 0.0;
            for (row) |*pj| {
                pj.* = @exp(pj.* - m);
                sum += pj.*;
            }
            for (row) |*pj| pj.* /= sum;
            for (0..hd) |i| {
                var acc: f64 = 0.0;
                for (row, 0..) |pj, j| acc += pj * v[j * kc + kh * hd + i];
                out[r * qc + h * hd + i] = acc;
            }
        }
    }
    return out;
}

fn fill(r: std.Random, buf: []f64) void {
    for (buf) |*x| x.* = r.floatNorm(f64);
}

test "graph attention: random rows, heads, keys and masks match the independent reference" {
    const a = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x5eed_a77e);
    const r = prng.random();
    for (0..300) |_| {
        const kv_heads = r.intRangeAtMost(u32, 1, 3);
        const s: Shape = .{
            .rows = r.intRangeAtMost(u32, 1, 6),
            .keys = 0,
            .q_heads = kv_heads * r.intRangeAtMost(u32, 1, 3),
            .kv_heads = kv_heads,
            .head_dim = r.intRangeAtMost(u32, 1, 5),
            .scale = 0.25 + r.float(f64),
            .causal = r.boolean(),
        };
        var shape = s;
        shape.keys = if (s.causal) s.rows + r.uintAtMost(u32, 4) else r.intRangeAtMost(u32, 1, 8);
        const q = try a.alloc(f64, shape.rows * shape.q_heads * shape.head_dim);
        defer a.free(q);
        const k = try a.alloc(f64, shape.keys * shape.kv_heads * shape.head_dim);
        defer a.free(k);
        const v = try a.alloc(f64, k.len);
        defer a.free(v);
        fill(r, q);
        fill(r, k);
        fill(r, v);
        const got = try attend(a, shape, q, k, v);
        defer a.free(got);
        const want = try reference(a, shape, q, k, v);
        defer a.free(want);
        for (want, got) |w, g| try testing.expectApproxEqAbs(w, g, 1e-12 * @max(1.0, @abs(w)));
    }
}

test "graph attention: shapes that name no consistent heads or keys are refused" {
    const a = testing.allocator;
    const bad = [_]Shape{
        .{ .rows = 1, .keys = 1, .q_heads = 1, .kv_heads = 1, .head_dim = 0 },
        .{ .rows = 1, .keys = 1, .q_heads = 3, .kv_heads = 2, .head_dim = 1 },
        .{ .rows = 3, .keys = 2, .q_heads = 1, .kv_heads = 1, .head_dim = 1 },
    };
    const zeros: [8]f64 = @splat(0);
    for (bad) |s| {
        const n_q = s.rows * s.q_heads * s.head_dim;
        const n_k = s.keys * s.kv_heads * s.head_dim;
        try testing.expectError(error.InvalidAttentionShape, attend(a, s, zeros[0..n_q], zeros[0..n_k], zeros[0..n_k]));
    }
}

fn attendOnce(a: std.mem.Allocator) !void {
    const s: Shape = .{ .rows = 3, .keys = 4, .q_heads = 2, .kv_heads = 1, .head_dim = 2 };
    const q = [_]f64{ 0.5, -1, 2, 0.25, 1, 1, -0.5, 0, 3, 1, 0, -2 };
    const kv = [_]f64{ 1, 2, -1, 0.5, 0, 3, 2, -2 };
    const y = try attend(a, s, &q, &kv, &kv);
    a.free(y);
}

test "graph attention: every allocation failure while building and evaluating releases everything" {
    try testing.checkAllAllocationFailures(testing.allocator, attendOnce, .{});
}
