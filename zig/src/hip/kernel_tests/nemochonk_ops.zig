//! NemoChonk's own kernels against host references: the wide residual's read and write, ReLU squared, the router.
const std = @import("std");
const rig = @import("rig.zig");
const nc = @import("../launches/nemochonk.zig");
const Rig = rig.Rig;
const gpa = rig.gpa;
const at = rig.at;

const rows = 3;
const d = 3072;

fn bf16Bits(v: f32) u16 {
    const u: u32 = @bitCast(v);
    return @intCast((u + ((u >> 16) & 1) + 0x7fff) >> 16);
}

fn bf16Of(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

/// Streams of `s_kind` (0 fp32, 2 bf16): the kernels against torch's sums, rounded where torch rounds.
fn wideCase(t: *Rig, s_kind: c_int) !void {
    const bf = s_kind == 2;
    var rng: rig.Rng = .{ .state = 0x9C01 };
    const n = rows * nc.streams * d;
    const s = try gpa.alloc(f32, n);
    defer gpa.free(s);
    for (s) |*v| v.* = @floatCast(rng.normal());
    if (bf) for (s) |*v| {
        v.* = bf16Of(bf16Bits(v.*));
    };
    const sb = try gpa.alloc(u16, n);
    defer gpa.free(sb);
    for (s, sb) |v, *h| h.* = bf16Bits(v);
    const u = try gpa.alloc(u16, rows * d);
    defer gpa.free(u);
    for (u) |*v| v.* = t.bits(@floatCast(rng.normal()));
    const alpha = [nc.streams]f32{ 0.25, 0.3, 0.75 };
    const gamma = [nc.streams]f32{ 0.95, 1.0, 0.9 };
    const w = [nc.streams]f32{ 1.5, 0.3, 1.0 };
    var ds = if (bf) try t.upload(sb) else try t.upload(s);
    defer ds.free();
    var du = try t.upload(u);
    defer du.free();
    var dx = try t.alloc(rows * d * 4);
    defer dx.free();
    try nc.wideRead(&t.on, at(ds), s_kind, alpha, at(dx), 0, rows, d, t.stream.handle);
    try nc.wideWrite(&t.on, at(ds), s_kind, at(du), t.kind(), gamma, w, rows, d, t.stream.handle);
    try t.stream.synchronize();
    const x = try rig.download(f32, dx);
    defer gpa.free(x);
    const got = try gpa.alloc(f32, n);
    defer gpa.free(got);
    if (bf) {
        const h = try rig.download(u16, ds);
        defer gpa.free(h);
        for (h, got) |b, *g| g.* = bf16Of(b);
    } else {
        const h = try rig.download(f32, ds);
        defer gpa.free(h);
        @memcpy(got, h);
    }
    const round = struct {
        fn of(v: f32, b: bool) f32 {
            return if (b) bf16Of(bf16Bits(v)) else v;
        }
    }.of;
    for (0..rows) |r| for (0..d) |c| {
        const b = s[r * nc.streams * d + c ..];
        var want_x: f32 = 0;
        for (0..nc.streams) |i| want_x += round(b[i * d] * round(alpha[i], bf), bf);
        try std.testing.expectEqual(@as(u32, @bitCast(want_x)), @as(u32, @bitCast(x[r * d + c])));
        const uv: f32 = @floatCast(t.value(u[r * d + c]));
        for (0..nc.streams) |i| {
            const want = round(gamma[i] * b[i * d] + w[i] * uv, bf);
            try std.testing.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(got[r * nc.streams * d + i * d + c])));
        }
    };
}

test "NemoChonk ops: the wide read and write equal torch's sums bit for bit, fp32 and bf16 streams" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    try wideCase(t, 0);
    try wideCase(t, 2);
}

test "NemoChonk ops: the fused read and norm are within a step of the wide read then the wide rms, fp32 and bf16 streams" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0x9C05 };
    const s = try gpa.alloc(f32, rows * nc.streams * d);
    defer gpa.free(s);
    for (s) |*v| v.* = @floatCast(rng.normal());
    const sb = try gpa.alloc(u16, s.len);
    defer gpa.free(sb);
    for (s, sb) |v, *h| h.* = bf16Bits(v);
    const w = try gpa.alloc(f32, d);
    defer gpa.free(w);
    for (w) |*v| v.* = @floatCast(1 + 0.1 * rng.normal());
    var dw = try t.upload(w);
    defer dw.free();
    const alpha = [nc.streams]f32{ 0.25, 0.3, 0.75 };
    const k = t.kind();
    for ([_]c_int{ 0, 2 }) |s_kind| {
        var ds = if (s_kind == 2) try t.upload(sb) else try t.upload(s);
        defer ds.free();
        var dr = try t.alloc(rows * d * 2);
        defer dr.free();
        var want = try t.alloc(rows * d * 2);
        defer want.free();
        var got = try t.alloc(rows * d * 2);
        defer got.free();
        try nc.wideRead(&t.on, at(ds), s_kind, alpha, at(dr), k, rows, d, t.stream.handle);
        try t.on.tf_rms(@ptrFromInt(at(dr)), @ptrFromInt(at(dw)), @ptrFromInt(at(want)), k, rows, d, 1e-5, t.stream.handle);
        try nc.readNorm(&t.on, at(ds), s_kind, alpha, at(dw), at(got), k, rows, d, 1e-5, t.stream.handle);
        try t.stream.synchronize();
        const a1 = try rig.download(u16, want);
        defer gpa.free(a1);
        const a2 = try rig.download(u16, got);
        defer gpa.free(a2);
        // another order of the same fp32 squares: at most one bf16 or fp16 step apart
        for (a1, a2) |x, y| try std.testing.expect(@abs(@as(i32, x) - @as(i32, y)) <= 1);
    }
}

test "NemoChonk ops: a zero gamma writes the update alone over NaN streams" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0x9C03 };
    const s = try gpa.alloc(f32, rows * nc.streams * d);
    defer gpa.free(s);
    @memset(s, std.math.nan(f32));
    const u = try gpa.alloc(u16, rows * d);
    defer gpa.free(u);
    for (u) |*v| v.* = t.bits(@floatCast(rng.normal()));
    var ds = try t.upload(s);
    defer ds.free();
    var du = try t.upload(u);
    defer du.free();
    try nc.wideWrite(&t.on, at(ds), 0, at(du), t.kind(), @splat(0), @splat(1), rows, d, t.stream.handle);
    try t.stream.synchronize();
    const first = try rig.download(f32, ds);
    defer gpa.free(first);
    for (0..rows) |r| for (0..nc.streams) |i| for (0..d) |c| {
        try std.testing.expectEqual(@as(f32, @floatCast(t.value(u[r * d + c]))), first[r * nc.streams * d + i * d + c]);
    };
}

test "NemoChonk ops: ReLU squared of 16 tanh(x / 16) within an fp32 ulp of the host's, rounded to the activation" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0x9C02 };
    const n = 4099;
    const x = try gpa.alloc(f32, n);
    defer gpa.free(x);
    for (x, 0..) |*v, i| v.* = if (i < 3) @as(f32, @floatFromInt(@as(i32, @intCast(i)) * 40 - 40)) else @floatCast(rng.normal() * 8);
    var dx = try t.upload(x);
    defer dx.free();
    var dy = try t.alloc(n * 4);
    defer dy.free();
    try nc.relu2(&t.on, at(dx), 0, at(dy), 0, n, 16, t.stream.handle);
    try t.stream.synchronize();
    const y = try rig.download(f32, dy);
    defer gpa.free(y);
    for (x, y) |xv, yv| {
        const c = 16 * std.math.tanh(xv / 16);
        const r = @max(c, 0);
        const want = r * r;
        try std.testing.expect(@abs(yv - want) <= 4 * std.math.floatEps(f32) * @max(want, 1e-30));
    }
    try std.testing.expectEqual(@as(f32, 0), y[0]);
}

test "NemoChonk ops: the router picks the top sigmoid scores plus bias and weighs their scores to sum the scale" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0x9C03 };
    const experts = 512;
    const k = 10;
    const r_rows = 5;
    const logits = try gpa.alloc(f32, r_rows * experts);
    defer gpa.free(logits);
    for (logits) |*v| v.* = @floatCast(rng.normal() * 3);
    const bias = try gpa.alloc(f32, experts);
    defer gpa.free(bias);
    for (bias) |*v| v.* = @floatCast(rng.normal() * 0.05);
    var dl = try t.upload(logits);
    defer dl.free();
    var db = try t.upload(bias);
    defer db.free();
    var dp = try t.alloc(r_rows * k * 4);
    defer dp.free();
    var dw = try t.alloc(r_rows * k * 4);
    defer dw.free();
    try nc.route(&t.on, at(dl), at(db), at(dp), at(dw), r_rows, experts, k, 3.16, t.stream.handle);
    try t.stream.synchronize();
    const pick = try rig.download(i32, dp);
    defer gpa.free(pick);
    const wts = try gpa.alloc(f32, r_rows * k);
    defer gpa.free(wts);
    {
        const w = try rig.download(f32, dw);
        defer gpa.free(w);
        @memcpy(wts, w);
    }
    for (0..r_rows) |r| {
        var taken: [experts]bool = @splat(false);
        var sum: f64 = 0;
        var want: [k]usize = undefined;
        for (&want) |*slot| {
            var best: usize = experts;
            var bv: f64 = -std.math.inf(f64);
            for (0..experts) |e| {
                if (taken[e]) continue;
                const sv = 1 / (1 + @exp(-@as(f64, logits[r * experts + e]))) + bias[e];
                if (sv > bv) {
                    bv = sv;
                    best = e;
                }
            }
            taken[best] = true;
            slot.* = best;
            sum += 1 / (1 + @exp(-@as(f64, logits[r * experts + best])));
        }
        for (want, 0..) |e, j| {
            try std.testing.expectEqual(@as(i32, @intCast(e)), pick[r * k + j]);
            const sc = 1 / (1 + @exp(-@as(f64, logits[r * experts + e])));
            try std.testing.expectApproxEqRel(sc / sum * 3.16, @as(f64, wts[r * k + j]), 1e-5);
        }
    }
}
