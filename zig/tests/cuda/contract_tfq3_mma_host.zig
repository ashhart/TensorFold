//! The TFQ3 MMA MoE contract without a GPU: rounding, decode, plans, FP32 emulation within intervals, stress sums.
const std = @import("std");
const core = @import("core");
const ref = @import("contract_tfq3_mma_ref.zig");
const reg = @import("contract_tfq3_mma.zig");

const c = core.contract.spec;
const t = std.testing;

test "TFQ3 MMA contract: the contract's CUDA cases and set compile with their hooks" {
    _ = &reg.Case.kernel;
    _ = &reg.Set.init;
    _ = &reg.Set.deinit;
    var kinds = [2]usize{ 0, 0 };
    for (reg.entries) |e| {
        const s = reg.spec(e);
        try t.expect(s.replaces == null and s.accum == .f32 and std.mem.indexOf(u8, s.name, "tfq3") != null);
        if (!e.drop) kinds[@backingInt(e.kind)] += 1;
        try t.expect(s.served.len > 0 and s.served[0].n % 128 == 0 and s.served[0].k % 128 == 0);
    }
    try t.expectEqual([2]usize{ 3, 3 }, kinds);
}

test "TFQ3 MMA contract: bf16 rounding of a float64 agrees with the fp32 rounding at every tie" {
    var prng = std.Random.DefaultPrng.init(7);
    const rng = prng.random();
    for (0..20000) |i| {
        var bits = rng.int(u32);
        if (i % 3 == 0) bits = (bits & 0xffff0000) | 0x8000; // exact ties
        if (i % 5 == 0) bits &= 0x807fffff; // subnormals
        const x: f32 = @bitCast(bits);
        if (!std.math.isFinite(x)) continue;
        try t.expectEqual(@as(f64, c.fromBf16(c.toBf16(x))), ref.rb(x));
    }
}

test "TFQ3 MMA contract: the FWHT applied twice is 128 times the identity" {
    var v: [128]f64 = undefined;
    for (&v, 0..) |*x, i| x.* = @floatFromInt(@as(i64, @intCast(i * 37 % 101)) - 50);
    var w = v;
    ref.wht(&w);
    ref.wht(&w);
    for (v, w) |a, b| try t.expectEqual(a * 128, b);
}

test "TFQ3 MMA contract: decoded weights are the test tables' fp16 fma values in every bit width" {
    var w = try ref.Weights.init(t.allocator);
    defer w.deinit();
    try w.ensure(256, 128);
    for (0..3) |u| for (0..3) |which| {
        const m = try w.mat(u, which);
        var nonzero = false;
        for (m) |q| {
            const v = @as(f64, q) * 1024; // (a * b + 32 c) / 1024 with a, b, c in -15..15
            try t.expect(v == @round(v) and @abs(v) <= 705);
            nonzero = nonzero or v != 0;
        }
        try t.expect(nonzero);
    };
}

fn model(w: *ref.Weights, kind: ref.Kind, tile: usize, drop: bool) ref.Model {
    return .{ .a = t.allocator, .kind = kind, .tile = tile, .drop = drop, .w = w };
}

test "TFQ3 MMA contract: plans hold each owned pair once, keep skip items and the control drops full tiles' last pairs" {
    var w = try ref.Weights.init(t.allocator);
    defer w.deinit();
    for ([_]bool{ false, true }) |drop| {
        var m = model(&w, .down, 16, drop);
        defer m.deinit();
        try t.expect(try m.prepare(.{ .rows = 40, .n = 256, .k = 128 }, .random, 3));
        var seen = try t.allocator.alloc(u8, m.rows * m.stride);
        defer t.allocator.free(seen);
        @memset(seen, 0);
        var per: [ref.experts + 1]usize = @splat(0);
        for (m.picks) |e| if (e >= 0) {
            per[@intCast(e)] += 1;
        };
        var tiles: usize = 0; // full tiles the plan must form
        for (per) |n| tiles += n / 16;
        var skips: usize = 0;
        var full: usize = 0;
        for (0..@intCast(m.counts[0])) |it| {
            const item = m.items[3 * it ..][0..3];
            try t.expect(item[2] > 0 and item[2] <= 16);
            if (item[0] == ref.skip) skips += 1;
            if (item[2] == 16) full += 1;
            for (m.members[@intCast(item[1])..][0..@intCast(item[2])]) |p| {
                try t.expectEqual(item[0], m.picks[@intCast(p)]);
                seen[@intCast(p)] += 1;
            }
        }
        try t.expect(skips > 0 and tiles > 0 and m.max_items >= @as(usize, @intCast(m.counts[0])));
        try t.expectEqual(if (drop) 0 else tiles, full);
        var missing: usize = 0;
        for (seen, m.picks) |n, e| {
            if (e < 0) try t.expectEqual(@as(u8, 0), n) else if (n == 0) missing += 1 else try t.expectEqual(@as(u8, 1), n);
        }
        try t.expectEqual(if (drop) tiles else 0, missing);
    }
}

fn fwht32(v: *[128]f32) void {
    var d: usize = 1;
    while (d < 128) : (d <<= 1) {
        for (0..128) |i| if (i & d == 0) {
            const a = v[i];
            v[i] = a + v[i + d];
            v[i + d] = a - v[i + d];
        };
    }
    for (v) |*x| x.* *= 0.08838834764831845;
}

fn b16(x: f32) f32 {
    return c.fromBf16(c.toBf16(x));
}

/// Sums in another fp32 order than the MMA's, libm's expf: what the kernels might write, by plan.
fn emulate(m: *ref.Model, out: []u8) !void {
    @memset(out, 0xff);
    const k = m.sumLen();
    const n = m.width();
    const n_bc = k / 128;
    const which = [2]usize{ if (m.kind == .gate_up) 0 else 2, 1 };
    for (0..@intCast(m.counts[0])) |it| {
        const item = m.items[3 * it ..][0..3];
        if (item[0] == ref.skip) continue;
        const u = @as(usize, @intCast(item[0])) % 6;
        for (m.members[@intCast(item[1])..][0..@intCast(item[2])]) |pi| {
            const p: usize = @intCast(pi);
            const x = m.x[m.inputRow(p) * k ..][0..k];
            for (0..n / 128) |br| {
                var y: [2][128]f32 = undefined;
                for (0..if (m.kind == .gate_up) 2 else 1) |part| {
                    const wm = try m.w.mat(u, which[part]);
                    for (&y[part], 0..) |*v, jj| {
                        var acc: f32 = 0;
                        for (0..n_bc) |bc| {
                            var s: f32 = 0;
                            for (0..128) |q| s = @mulAdd(f32, wm[(br * 128 + jj) * k + bc * 128 + q], x[bc * 128 + q], s);
                            acc = @mulAdd(f32, s, @floatCast(m.w.scale(u, which[part], br * n_bc + bc)), acc);
                        }
                        v.* = acc;
                    }
                    fwht32(&y[part]);
                }
                for (0..128) |i| {
                    const at = br * 128 + i;
                    const sa: f32 = @floatCast(ref.sgn(0x9E3779B9, at));
                    if (m.kind == .down) {
                        std.mem.writeInt(u32, out[(p * n + at) * 4 ..][0..4], @bitCast(y[0][i] * sa), .little);
                        continue;
                    }
                    const gv = b16(y[0][i] * sa);
                    const sg = b16(gv / (1 + @exp(-gv)));
                    y[0][i] = b16(sg * b16(y[1][i] * sa)) * @as(f32, @floatCast(ref.sgn(0x12345678, at)));
                }
                if (m.kind == .down) continue;
                fwht32(&y[0]);
                for (y[0], 0..) |v, i| std.mem.writeInt(u16, out[(p * n + br * 128 + i) * 2 ..][0..2], @bitCast(@as(f16, @floatCast(v))), .little);
            }
        }
    }
}

test "TFQ3 MMA contract: an FP32 emulation of both entry points meets the intervals and the stated non-finite rule" {
    var w = try ref.Weights.init(t.allocator);
    defer w.deinit();
    var msg: [256]u8 = undefined;
    for ([_]ref.Kind{ .gate_up, .down }) |kind| for ([_]c.Shape{ .{ .rows = 20, .n = 256, .k = 384 }, .{ .rows = 5, .n = 256, .k = 384 } }, 0..) |shape, i| {
        var m = model(&w, kind, 16, false);
        defer m.deinit();
        const fill: core.contract.rows.Fill = if (i == 0) .random else .nonfinite;
        try t.expect(try m.prepare(shape, fill, 11));
        const out = try t.allocator.alloc(u8, m.outBytes());
        defer t.allocator.free(out);
        try emulate(&m, out);
        if (try m.verify(out, fill == .nonfinite, &msg)) |why| {
            std.debug.print("{t} {t}: {s}\n", .{ kind, fill, why });
            return error.TestUnexpectedResult;
        }
        if (fill == .nonfinite) continue;
        var dropped = model(&w, kind, 16, true);
        defer dropped.deinit();
        try t.expect(try dropped.prepare(shape, fill, 11));
        try emulate(&dropped, out);
        try t.expect(try dropped.verify(out, false, &msg) != null); // the planted control goes red
    };
}

fn misses(got: []const f64, want: []const f64, allow: []const f64) f64 {
    var most: f64 = 0;
    for (got, want, allow) |g, v, l| most = @max(most, if (g == v) 0 else if (std.math.isFinite(g) or !std.math.isFinite(v)) @abs(g - v) / l else std.math.inf(f64));
    return most;
}

test "TFQ3 MMA contract: at the served shapes stress sums are exact in fp32 and fp16 or bf16 sums miss by 100x" {
    var w = try ref.Weights.init(t.allocator);
    defer w.deinit();
    for ([_]ref.Kind{ .gate_up, .down }) |kind| {
        var m = model(&w, kind, 16, false);
        defer m.deinit();
        const shape: c.Shape = if (kind == .gate_up) .{ .rows = 1, .n = 640, .k = 2560 } else .{ .rows = 1, .n = 2560, .k = 640 };
        try t.expect(try m.prepare(shape, .stress, 5));
        const n = m.outputs();
        const buf = try t.allocator.alloc(f64, 6 * n);
        defer t.allocator.free(buf);
        const want = buf[0..n];
        const allow = buf[n .. 2 * n];
        const got = buf[2 * n .. 3 * n];
        const low = buf[3 * n .. 4 * n];
        const high = buf[4 * n .. 5 * n];
        try m.reference(want, buf[5 * n ..]);
        try m.bounds(want, allow);
        try m.intervals(low, high);
        var margin = [2]f64{ std.math.inf(f64), std.math.inf(f64) };
        for (std.enums.values(core.contract.rows.Order)) |o| {
            try m.simulate(.f32, o, got);
            try t.expect(misses(got, want, allow) <= 1);
            for (got, low, high) |v, l, h| try t.expect(v >= l and v <= h);
            for ([_]c.Accum{ .f16, .bf16 }, &margin) |acc, *g| {
                try m.simulate(acc, o, got);
                g.* = @min(g.*, misses(got, want, allow));
            }
        }
        std.debug.print("TFQ3 MMA {t} stress: fp16 sums miss {e:.2}x, bf16 {e:.2}x\n", .{ kind, margin[0], margin[1] });
        try t.expect(margin[0] >= 100 and margin[1] >= 100);
    }
}
