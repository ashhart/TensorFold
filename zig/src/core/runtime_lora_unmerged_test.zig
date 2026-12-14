//! Unmerged runtime LoRA on FP32 rows: parity with base plus merged weights, its error bound, determinism, refusals.
const std = @import("std");
const rl = @import("runtime_lora.zig");
const st = @import("safetensors.zig");
const un = @import("runtime_lora_unmerged.zig");
const lm = @import("lora_merge.zig");
const t = std.testing;
const gpa = t.allocator;

pub const module = "model.layers.0.self_attn.q_proj";

fn tensor(dims: []const usize, data: []const f32) st.Tensor {
    var shape: [st.max_rank]usize = @splat(1);
    @memcpy(shape[0..dims.len], dims);
    return .{ .dtype = .f32, .rank = @intCast(dims.len), .shape = shape, .bytes = std.mem.sliceAsBytes(data) };
}

/// One prepared q_proj adapter over a base named by `base`; `tag` stands in for its config bytes.
pub fn adapter(base: u8, tag: []const u8, a: []const f32, b: []const f32, n: usize, k: usize, r: usize, alpha: f64) !rl.Prepared {
    const factors = [_]rl.NamedTensor{
        .{ .name = "base_model.model." ++ module ++ ".lora_A.weight", .tensor = tensor(&.{ r, k }, a) },
        .{ .name = "base_model.model." ++ module ++ ".lora_B.weight", .tensor = tensor(&.{ n, r }, b) },
    };
    const cfg: rl.Config = .{ .rank = r, .alpha = alpha, .scale = alpha / @as(f64, @floatFromInt(r)) };
    const target: rl.Target = .{ .module = module, .n = n, .k = k, .storage = .{ .dense = .f32 } };
    return rl.prepare(gpa, .fromDigest(@splat(base)), .fromBytes(tag, std.mem.sliceAsBytes(a)), cfg, &factors, &.{target});
}

/// Row `c` of `w · x` in FP32, fused multiply-adds from column 0 up: the base projection both forms share.
fn dot(w: []const f32, k: usize, x: []const f32, c: usize) f32 {
    var acc: f32 = 0;
    for (x[0..k], w[c * k ..][0..k]) |v, f| acc = @mulAdd(f32, v, f, acc);
    return acc;
}

/// `w + scale·B·A` by lora_merge's own FP64 delta, rounded to FP32: the merged checkpoint's weights.
fn merge(w: []const f32, a: []const f32, b: []const f32, n: usize, k: usize, r: usize, scale: f64, out: []f32) !void {
    const delta = try gpa.alloc(f64, k);
    defer gpa.free(delta);
    for (0..n) |c| {
        lm.deltaRow(.{ .a = a, .b = b, .r = r, .scale = scale }, k, c, delta);
        for (out[c * k ..][0..k], w[c * k ..][0..k], delta) |*m, v, d| m.* = @floatCast(@as(f64, v) + d);
    }
}

/// The exact value in FP64: y0 + s·Σ_j B[c,j]·Σ_i A[j,i]·x[i], with the contract's FP32 scale.
pub fn exact(o: *const rl.Overlay, x: []const f32, y0: f32, c: usize) f64 {
    var sum: f64 = 0;
    for (0..o.rank) |j| {
        var latent: f64 = 0;
        for (x[0..o.k], o.a[j * o.k ..][0..o.k]) |v, f| latent += @as(f64, v) * f;
        sum += latent * o.b[c * o.rank + j];
    }
    return @as(f64, y0) + @as(f64, un.scaleOf(o)) * sum;
}

fn small(i: usize, span: usize, offset: i32) f32 {
    return @floatFromInt(@as(i32, @intCast(i % span)) - offset);
}

test "runtime lora unmerged: FP32 rows equal base plus merged weights bit for bit where every step is exact" {
    const n = 6;
    const k = 8;
    const r = 2;
    var a: [r * k]f32 = undefined;
    var b: [n * r]f32 = undefined;
    var w: [n * k]f32 = undefined;
    var x: [3 * 10]f32 = @splat(99);
    for (&a, 0..) |*v, i| v.* = small(i * 5 + 1, 7, 3);
    for (&b, 0..) |*v, i| v.* = small(i * 3 + 2, 7, 3);
    for (&w, 0..) |*v, i| v.* = small(i * 11 + 4, 11, 5);
    for (0..3) |row| for (x[row * 10 ..][0..k], 0..) |*v, i| {
        v.* = small(row * 13 + i * 7, 9, 4);
    };
    var p = try adapter(1, "exact", &a, &b, n, k, r, 1);
    defer p.deinit();
    const o = p.find(module).?;
    try un.admit(o, p.alpha);
    var y: [3 * 7]f32 = @splat(-77);
    for (0..3) |row| for (0..n) |c| {
        y[row * 7 + c] = dot(&w, k, x[row * 10 ..], c);
    };
    const base = y;
    var work: [r + 3 * n]f32 = undefined;
    try un.applyF32(o, &x, 10, &y, 7, 3, &work);
    var merged: [n * k]f32 = undefined;
    try merge(&w, &a, &b, n, k, r, p.scale, &merged);
    for (0..3) |row| {
        for (0..n) |c| {
            const got = y[row * 7 + c];
            const want: f32 = @floatCast(exact(o, x[row * 10 ..], base[row * 7 + c], c));
            try t.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(got)));
            try t.expectEqual(@as(u32, @bitCast(dot(&merged, k, x[row * 10 ..], c))), @as(u32, @bitCast(got)));
        }
        try t.expectEqual(@as(f32, -77), y[row * 7 + 6]);
    }
}

test "runtime lora unmerged: general FP32 rows stay within the contract's bound, and a slipped scale leaves it" {
    const n = 32;
    const k = 64;
    const r = 8;
    var prng = std.Random.DefaultPrng.init(0x10ad_5eed);
    const rand = prng.random();
    var a: [r * k]f32 = undefined;
    var b: [n * r]f32 = undefined;
    var w: [n * k]f32 = undefined;
    var x: [4 * k]f32 = undefined;
    for ([_][]f32{ &a, &b, &w, &x }) |s| for (s) |*v| {
        v.* = rand.float(f32) * 2 - 1;
    };
    var p = try adapter(2, "general", &a, &b, n, k, r, 16);
    defer p.deinit();
    const o = p.find(module).?;
    var y: [4 * n]f32 = undefined;
    for (0..4) |row| for (0..n) |c| {
        y[row * n + c] = dot(&w, k, x[row * k ..], c);
    };
    const base = y;
    var work: [r + 4 * n]f32 = undefined;
    try un.applyF32(o, &x, k, &y, n, 4, &work);
    var merged: [n * k]f32 = undefined;
    try merge(&w, &a, &b, n, k, r, p.scale, &merged);
    var slipped = o.*;
    slipped.scale = o.scale * (1 + 0x1p-10);
    var off: [4 * n]f32 = base;
    try un.applyF32(&slipped, &x, k, &off, n, 4, &work);
    var caught = false;
    for (0..4) |row| for (0..n) |c| {
        const input = x[row * k ..][0..k];
        const want = exact(o, input, base[row * n + c], c);
        const limit = un.bound(o, input, base[row * n + c], c).? * (1 + 0x1p-20);
        try t.expect(@abs(@as(f64, y[row * n + c]) - want) <= limit);
        var magnitude: f64 = 0;
        for (input, merged[c * k ..][0..k]) |v, m| magnitude += @abs(@as(f64, v) * m);
        try t.expect(@abs(@as(f64, dot(&merged, k, input, c)) - want) <= un.gamma(k + 2).? * magnitude * 2 + limit);
        caught = caught or @abs(@as(f64, off[row * n + c]) - want) > limit;
    };
    try t.expect(caught);
}

test "runtime lora unmerged: rows apply alike alone or batched, at any stride, every time" {
    const n = 5;
    const k = 12;
    const r = 3;
    var prng = std.Random.DefaultPrng.init(7);
    const rand = prng.random();
    var a: [r * k]f32 = undefined;
    var b: [n * r]f32 = undefined;
    var x: [5 * 20]f32 = undefined;
    var y: [5 * 9]f32 = undefined;
    for ([_][]f32{ &a, &b, &x, &y }) |s| for (s) |*v| {
        v.* = rand.float(f32) * 6 - 3;
    };
    var p = try adapter(3, "batch", &a, &b, n, k, r, 6);
    defer p.deinit();
    const o = p.find(module).?;
    var batched = y;
    var work: [r + 5 * n]f32 = undefined;
    try un.applyF32(o, &x, 20, &batched, 9, 5, &work);
    var again = y;
    try un.applyF32(o, &x, 20, &again, 9, 5, &work);
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(&batched), std.mem.sliceAsBytes(&again));
    for (0..5) |row| {
        var one: [n]f32 = y[row * 9 ..][0..n].*;
        var single: [r + n]f32 = undefined;
        try un.applyF32(o, x[row * 20 ..][0..k], k, &one, n, 1, &single);
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(batched[row * 9 ..][0..n]), std.mem.sliceAsBytes(&one));
    }
}

test "runtime lora unmerged: a zero adapter or zero scale leaves every output bit, negative zero included" {
    const a = [_]f32{ 1, 2, 3, 4, 5, 6 };
    const zero = [_]f32{ 0, -0.0, 0, 0 };
    var p = try adapter(4, "zero-b", &a, &zero, 2, 3, 2, 8);
    defer p.deinit();
    const b = [_]f32{ 1, 2, 3, 4 };
    var q = try adapter(4, "zero-alpha", &a, &b, 2, 3, 2, 0);
    defer q.deinit();
    const x = [_]f32{ 1, -2, 3 };
    for ([_]*const rl.Prepared{ &p, &q }) |prepared| {
        var y = [_]f32{ -0.0, 1.5 };
        var work: [4]f32 = undefined;
        try un.applyF32(prepared.find(module).?, &x, 3, &y, 2, 1, &work);
        try t.expectEqual(@as(u32, 0x8000_0000), @as(u32, @bitCast(y[0])));
        try t.expectEqual(@as(f32, 1.5), y[1]);
    }
}

fn overlay(a: []const f32, b: []const f32, n: usize, k: usize, r: usize, scale: f64) rl.Overlay {
    return .{ .module = module, .n = n, .k = k, .rank = r, .scale = scale, .storage = .{ .dense = .f32 }, .a = a, .b = b };
}

test "runtime lora unmerged: planted adapter, activation and storage faults are refused by name with rows unchanged" {
    const ok_a = [_]f32{ 1, 0, -1, 2, 0.5, 1, 1, -2 };
    const ok_b = [_]f32{ 1, 2, -1, 0.5, 3, 1 };
    const inf = std.math.inf(f32);
    const nan = std.math.nan(f32);
    var nan_a = ok_a;
    nan_a[5] = nan;
    var inf_b = ok_b;
    inf_b[2] = -inf;
    const Admit = struct { what: []const u8, o: rl.Overlay, alpha: f64, err: un.Error };
    for ([_]Admit{
        .{ .what = "NaN in A", .o = overlay(&nan_a, &ok_b, 3, 4, 2, 1), .alpha = 2, .err = error.NonFiniteAdapter },
        .{ .what = "-Inf in B", .o = overlay(&ok_a, &inf_b, 3, 4, 2, 1), .alpha = 2, .err = error.NonFiniteAdapter },
        .{ .what = "rank past n", .o = overlay(&ok_a, &ok_b, 1, 2, 4, 0.5), .alpha = 2, .err = error.InvalidRank },
        .{ .what = "rank past max", .o = overlay(&ok_a, &ok_b, 1024, 1024, un.max_rank + 1, 1), .alpha = un.max_rank + 1, .err = error.InvalidRank },
        .{ .what = "rank zero", .o = overlay(&ok_a, &ok_b, 3, 4, 0, 1), .alpha = 2, .err = error.InvalidRank },
        .{ .what = "negative alpha", .o = overlay(&ok_a, &ok_b, 3, 4, 2, -1), .alpha = -2, .err = error.InvalidAlpha },
        .{ .what = "alpha past max", .o = overlay(&ok_a, &ok_b, 3, 4, 2, un.max_alpha), .alpha = un.max_alpha * 2, .err = error.InvalidAlpha },
        .{ .what = "NaN alpha", .o = overlay(&ok_a, &ok_b, 3, 4, 2, 1), .alpha = std.math.nan(f64), .err = error.InvalidAlpha },
        .{ .what = "scale not alpha/rank", .o = overlay(&ok_a, &ok_b, 3, 4, 2, 1.5), .alpha = 2, .err = error.InvalidScale },
        .{ .what = "short factor", .o = overlay(ok_a[0..7], &ok_b, 3, 4, 2, 1), .alpha = 2, .err = error.InvalidShape },
        .{ .what = "long factor", .o = overlay(&ok_a, ok_b[0..4], 2, 3, 2, 1), .alpha = 2, .err = error.InvalidShape },
        .{ .what = "no columns", .o = overlay(&ok_a, &ok_b, 3, 0, 2, 1), .alpha = 2, .err = error.InvalidShape },
    }) |c| {
        errdefer std.debug.print("{s}\n", .{c.what});
        try t.expectError(c.err, un.admit(&c.o, c.alpha));
    }
    try un.admit(&overlay(&ok_a, &ok_b, 3, 4, 2, 1), 2);
    const o = overlay(&ok_a, &ok_b, 3, 4, 2, 1);
    const x = [_]f32{ 1, 2, 3, 4, 3e38, 3e38, 3e38, 3e38 };
    const before = [_]f32{ 1, 2, 3, 4, 5, 6 };
    var y = before;
    var work: [2 + 2 * 3]f32 = undefined;
    try t.expectError(error.NonFiniteDelta, un.applyF32(&o, &x, 4, &y, 3, 2, &work));
    try t.expectEqualSlices(f32, &before, &y);
    var bad_x = x;
    bad_x[4] = 1;
    bad_x[6] = nan;
    try t.expectError(error.NonFiniteActivation, un.applyF32(&o, &bad_x, 4, &y, 3, 2, &work));
    bad_x[6] = inf;
    try t.expectError(error.NonFiniteActivation, un.applyF32(&o, &bad_x, 4, &y, 3, 2, &work));
    try t.expectEqualSlices(f32, &before, &y);
    const ones: [8]f32 = @splat(1);
    const up = overlay(&ones, ones[0..6], 3, 4, 2, 1);
    try t.expectError(error.NonFiniteDelta, un.applyF32(&up, &x, 4, &y, 3, 2, &work));
    try t.expectEqualSlices(f32, &before, &y);
    try t.expectError(error.InvalidBatchStorage, un.applyF32(&o, &x, 4, &y, 3, 2, work[0..7]));
    try t.expectError(error.InvalidBatchStride, un.applyF32(&o, &x, 3, &y, 3, 2, &work));
    try t.expectError(error.InvalidBatchStorage, un.applyF32(&o, x[0..7], 4, &y, 3, 2, &work));
    try t.expectError(error.InvalidBatchStorage, un.applyF32(&o, &x, 4, y[0..5], 3, 2, &work));
    try t.expectEqualSlices(f32, &before, &y);
    try t.expectEqual(@as(usize, 8), try un.workFloats(&o, 2));
    try t.expectError(error.InvalidBatchStorage, un.workFloats(&o, std.math.maxInt(usize)));
}

/// The contract written out a second way: index-order fused chains, then one fused scale-add (`fused` false: unfused).
fn chain(o: *const rl.Overlay, x: []const f32, y0: f32, c: usize, comptime fused: bool) f32 {
    var d: f32 = 0;
    for (0..o.rank) |j| {
        var l: f32 = 0;
        for (0..o.k) |i| l = if (fused) @mulAdd(f32, x[i], o.a[j * o.k + i], l) else l + x[i] * o.a[j * o.k + i];
        d = if (fused) @mulAdd(f32, l, o.b[c * o.rank + j], d) else d + l * o.b[c * o.rank + j];
    }
    const s = un.scaleOf(o);
    if (d == 0 or s == 0) return y0;
    return if (fused) @mulAdd(f32, s, d, y0) else y0 + s * d;
}

test "runtime lora unmerged: rows equal the contract's index-order FMA chain bit for bit, which unfused steps miss" {
    const n = 16;
    const k = 48;
    const r = 4;
    var prng = std.Random.DefaultPrng.init(0xf3a);
    const rand = prng.random();
    var a: [r * k]f32 = undefined;
    var b: [n * r]f32 = undefined;
    var x: [3 * k]f32 = undefined;
    var y: [3 * n]f32 = undefined;
    for ([_][]f32{ &a, &b, &x, &y }) |s| for (s) |*v| {
        v.* = rand.float(f32) * 2 - 1;
    };
    var p = try adapter(5, "chain", &a, &b, n, k, r, 3);
    defer p.deinit();
    const o = p.find(module).?;
    const base = y;
    var work: [r + 3 * n]f32 = undefined;
    try un.applyF32(o, &x, k, &y, n, 3, &work);
    var unfused: usize = 0;
    for (0..3) |row| for (0..n) |c| {
        const want = chain(o, x[row * k ..], base[row * n + c], c, true);
        try t.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(y[row * n + c])));
        if (chain(o, x[row * k ..], base[row * n + c], c, false) != want) unfused += 1;
    };
    try t.expect(unfused > 0);
}
