//! The unmerged runtime LoRA error bound at FP32's floor: gradual underflow at each rounding, and gamma's domain.
const std = @import("std");
const rl = @import("runtime_lora.zig");
const un = @import("runtime_lora_unmerged.zig");
const fx = @import("runtime_lora_unmerged_test.zig");
const t = std.testing;

fn overlay(a: []const f32, b: []const f32, n: usize, k: usize, r: usize, alpha: f64) rl.Overlay {
    const scale = alpha / @as(f64, @floatFromInt(r));
    return .{ .module = fx.module, .n = n, .k = k, .rank = r, .scale = scale, .storage = .{ .dense = .f32 }, .a = a, .b = b };
}

/// The bound's rounding part alone: what the contract stated before it allowed for underflow.
fn relative(o: *const rl.Overlay, x: []const f32, y0: f32, c: usize) f64 {
    var terms: f64 = 0;
    for (0..o.rank) |j| {
        var row: f64 = 0;
        for (x[0..o.k], o.a[j * o.k ..][0..o.k]) |v, f| row += @abs(@as(f64, v) * f);
        terms += @abs(@as(f64, o.b[c * o.rank + j])) * row;
    }
    const s = @abs(@as(f64, un.scaleOf(o)));
    return un.gamma(o.k + o.rank + 1).? * (@abs(@as(f64, y0)) + s * terms);
}

/// Applies `o` to one row from `y0` and checks output 0: its error is `lost`, past the rounding part, inside the bound.
fn underflows(o: *const rl.Overlay, alpha: f64, x: []const f32, y0: f32, lost: f64) !void {
    const c = 0;
    try un.admit(o, alpha);
    var y: [4]f32 = @splat(y0);
    var work: [8]f32 = undefined;
    try un.applyF32(o, x, o.k, y[0..o.n], o.n, 1, &work);
    const err = @abs(@as(f64, y[c]) - fx.exact(o, x, y0, c));
    try t.expectEqual(lost, err);
    try t.expect(err > relative(o, x, y0, c));
    try t.expect(err <= un.bound(o, x, y0, c).?);
}

test "runtime lora unmerged bound: the least subnormal's half rounds to zero, inside the bound, past rounding alone" {
    try underflows(&overlay(&.{0.5}, &.{1}, 1, 1, 1, 1), 1, &.{0x1p-149}, 0, 0x1p-150);
}

test "runtime lora unmerged bound: an A step's underflow is carried by its B weight" {
    try underflows(&overlay(&.{0.5}, &.{0x1p20}, 1, 1, 1, 1), 1, &.{0x1p-149}, 0, 0x1p-130);
}

test "runtime lora unmerged bound: every B step may underflow, rank of them" {
    const a = [_]f32{ 0x1p-75, 0, 0x1p-75, 0 };
    const b = [_]f32{ 0x1p-75, 0x1p-75, 1, 1 };
    try underflows(&overlay(&a, &b, 2, 2, 2, 2), 2, &.{ 1, 0 }, 0, 0x1p-149);
}

test "runtime lora unmerged bound: the scale-add underflows on its own under a tiny scale" {
    try underflows(&overlay(&.{0x1p-60}, &.{1}, 1, 1, 1, 0x1p-30), 0x1p-30, &.{0x1p-60}, 0, 0x1p-150);
    try underflows(&overlay(&.{0x1p-60}, &.{1}, 1, 1, 1, 0x1p-30), 0x1p-30, &.{0x1p-60}, -0x1p-149, 0x1p-150); // to -0
}

/// A finite FP32 value with a random 24-bit significand at a random exponent in [lo, hi], either sign.
fn near(rand: std.Random, lo: i32, hi: i32) f32 {
    const m: f32 = @floatFromInt(rand.intRangeAtMost(u32, 1 << 23, (1 << 24) - 1));
    const v = std.math.ldexp(m, rand.intRangeAtMost(i32, lo, hi) - 23);
    return if (rand.boolean()) v else -v;
}

test "runtime lora unmerged bound: rows across the normal-subnormal seam stay within it, and need its underflow part" {
    const n = 3;
    const k = 4;
    const r = 2;
    var prng = std.Random.DefaultPrng.init(0x5eb_0f10);
    const rand = prng.random();
    var beyond: usize = 0;
    var subnormal: usize = 0;
    for (0..4000) |_| {
        var a: [r * k]f32 = undefined;
        var b: [n * r]f32 = undefined;
        var x: [k]f32 = undefined;
        for (&a) |*v| v.* = near(rand, -24, 0);
        for (&b) |*v| v.* = near(rand, -12, 12);
        for (&x) |*v| v.* = near(rand, -149, -100);
        const alphas = [_]f64{ 2, 0x1p-8, 6, 0x1p-20 };
        const alpha = alphas[rand.uintLessThan(usize, alphas.len)];
        const o = overlay(&a, &b, n, k, r, alpha);
        try un.admit(&o, alpha);
        var y: [n]f32 = undefined;
        for (&y) |*v| v.* = if (rand.boolean()) 0 else near(rand, -149, -120);
        const y0 = y;
        var work: [r + n]f32 = undefined;
        try un.applyF32(&o, &x, k, &y, n, 1, &work);
        for (0..n) |c| {
            const err = @abs(@as(f64, y[c]) - fx.exact(&o, &x, y0[c], c));
            try t.expect(err <= un.bound(&o, &x, y0[c], c).?);
            if (err > relative(&o, &x, y0[c], c)) beyond += 1;
            if (y[c] != 0 and @abs(y[c]) < std.math.floatMin(f32)) subnormal += 1;
        }
    }
    try t.expect(beyond > 0);
    try t.expect(subnormal > 0);
}

test "runtime lora unmerged bound: gamma and admission stop where m·u reaches 1, without overflow" {
    try t.expectEqual(@as(?f64, 0), un.gamma(0));
    try t.expect(un.gamma(1).? > un.unit);
    try t.expectEqual(@as(?f64, (1 << 24) - 1), un.gamma((1 << 24) - 1));
    try t.expectEqual(@as(?f64, null), un.gamma(1 << 24));
    try t.expectEqual(@as(?f64, null), un.gamma(std.math.maxInt(usize)));
    const none: []const f32 = &.{};
    try t.expectError(error.BoundDomain, un.admit(&overlay(none, none, 1, (1 << 24) - 2, 1, 1), 1));
    try t.expectError(error.BoundDomain, un.admit(&overlay(none, none, 2, (1 << 24) - 3, 2, 2), 2));
    try t.expectError(error.BoundDomain, un.admit(&overlay(none, none, 1, std.math.maxInt(usize), 1, 1), 1));
    try t.expectError(error.InvalidShape, un.admit(&overlay(none, none, 1, (1 << 24) - 3, 1, 1), 1)); // domain passes
    try t.expectEqual(@as(?f64, null), un.bound(&overlay(none, none, 1, (1 << 24) - 2, 1, 1), none, 0, 0));
    try t.expectEqual(@as(?f64, null), un.bound(&overlay(none, none, 1, std.math.maxInt(usize), 1, 1), none, 0, 0));
}
