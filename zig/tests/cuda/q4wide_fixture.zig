//! Top-eight FP8G fixtures for the two Qwen4 prompt replacements.
const std = @import("std");
const ct = @import("core").contract;
const c = ct.spec;
const g = ct.gates;
const Fp8 = @import("cuda").experts.Fp8Experts;

pub const slots = 8;
pub const experts = 10;
pub const Fault = enum { clean, early_scale, swap_pair, short_tail };
const rows = [_]usize{ 65, 1, 2, 3, 15, 16, 17, 63, 64, 127, 128, 129 };

fn shapes(up: bool) [rows.len]c.Shape {
    var result: [rows.len]c.Shape = undefined;
    for (rows, &result) |m, *s| s.* = .{ .rows = m, .n = if (up) 512 else 2048, .k = if (up) 2048 else 512 };
    return result;
}

const up_shapes = shapes(true);
const down_shapes = shapes(false);

fn depth(s: c.Shape) usize {
    return 128 + s.k / 128;
}

pub fn spec(comptime up: bool, comptime fault: Fault) c.Spec {
    const block: c.Tile = .{ .size = 128, .min = 128, .step = 128 };
    const symbol = if (up) "tf_q4wide_up" else "tf_q4wide_down";
    return .{
        .name = if (fault == .clean) "cuda " ++ symbol else "control " ++ symbol ++ " " ++ @tagName(fault),
        .accum = .f32,
        .depth = depth,
        .ops = if (up) 5 else 0,
        .mids = if (up) 2 else 0,
        .out = .bf16,
        .replaces = if (up) "FP8G decode gate/up" else "FP8G decode down_bf16",
        .nan = .{ .stated = "exact decode bytes on NaN, both infinities and mixed infinities" },
        .tiles = .{ .{ .size = 64 }, block, block },
        .served = if (up) &up_shapes else &down_shapes,
    };
}

// Seven hot experts, a sparse eighth pick and an empty expert. Rotate slots to break contiguous gathers.
pub fn route(ids: []i32) void {
    for (ids, 0..) |*id, p| {
        const row = p / slots;
        const e = (p + 1 + row * 3) % slots;
        id.* = @intCast(if (e == 7 and row % 11 == 0) 8 else e);
    }
}

fn factor(group: usize) f32 {
    return if (group % 2 == 0) 257.0 / 256.0 else 259.0 / 256.0;
}

// Move one scale factor before the dot, forcing a BF16 tie instead of applying it to the FP32 partial.
pub fn earlyScale(x: []u16, stride: usize, k: usize, scales: []f32) void {
    for (x, 0..) |*v, i| {
        const col = i % stride;
        if (col < k) v.* = c.toBf16(c.fromBf16(v.*) * factor(col / 128));
    }
    for (scales, 0..) |*v, i| v.* /= factor(i % (k / 128));
}

// Alternate cancellation inside one MMA chain and across four checkpoint scale blocks.
fn stressIndex(row: usize, j: usize) usize {
    return j * (if (row % 2 == 0) @as(usize, 1) else 128);
}

// Exact sum 9. At 24576 the FP16 step is 16 and the BF16 step is 128, so both overshoot without overflow.
const terms = [_]f32{ 24576, 72.5, -24576, -63.5 };
pub const stress_k = terms.len * 128;
pub const stress_magnitude = blk: {
    var mag: f64 = 0;
    for (terms) |t| mag += @abs(t);
    break :blk mag;
};

pub fn inputs(x: []u16, stride: usize, k: usize, fill: g.Fill, rng: std.Random) void {
    @memset(x, 0x7fc0);
    for (0..x.len / stride) |r| {
        const row = x[r * stride ..][0..k];
        switch (fill) {
            .random => {
                for (row) |*v| v.* = c.toBf16(rng.float(f32) * 2 - 1);
                row[0] = c.toBf16(1);
                if (k > 128) row[128] = c.toBf16(-1);
                row[k - 1] = 0x8000;
            },
            .nonfinite => {
                @memset(row, c.toBf16(1));
                switch (r) {
                    0 => row[0] = 0x7fc1,
                    1 => row[127] = 0x7f80,
                    2 => row[k - 1] = 0xff80,
                    3 => {
                        row[0] = 0x7f80;
                        row[k - 1] = 0xff80;
                    },
                    else => {},
                }
            },
            .stress => {
                @memset(row, 0);
                for (terms, 0..) |t, j| row[stressIndex(r, j)] = c.toBf16(t);
            },
        }
    }
}

pub fn weights(a: std.mem.Allocator, up: bool, s: c.Shape, fill: g.Fill, rng: std.Random, table: []u32, scales: []f32) !void {
    const size = s.n * s.k;
    const matrices: usize = if (up) 2 else 1;
    const codes = try a.alloc(u8, matrices * size);
    defer a.free(codes);
    for (0..experts) |e| {
        if (fill == .random) {
            rng.bytes(codes);
            for (codes) |*v| {
                // Keep checkpoint weights finite even when native E4M3 conversion is enabled.
                if (v.* & 0x7f == 0x7f) v.* -= 1;
            }
            for (0..matrices) |m| {
                const first = codes[m * size ..][0..s.k];
                @memset(first, 0);
                first[0] = 0x38;
                if (s.k > 128) first[128] = 0x38;
            }
        } else @memset(codes, 0x38);
        const words = matrices * size / 4;
        const dst = table[e * words ..][0..words];
        if (up) try Fp8.packGateUp(a, dst, codes[0..size], codes[size..], s.n, s.k) else Fp8.packOne(dst, codes, s.n, s.k);
    }
    const groups = s.k / 128;
    for (scales, 0..) |*v, i| {
        const block = i / groups;
        const base: f32 = if (block % (s.n / 128) == 0)
            @floatFromInt(1 + block / (s.n / 128))
        else
            @as(f32, @floatFromInt(1 + rng.uintLessThan(u32, 127))) / 64;
        v.* = if (fill == .random) base * factor(i % groups) / 1024 else 1;
    }
}

// Unit E4M3 weights and scales make both projections the same exact integer sum in gate four.
pub fn stress(up: bool, s: c.Shape, acc: c.Accum, order: g.Order, out: []f64) void {
    var partials: [16]f64 = undefined;
    for (0..s.rows * slots) |p| {
        const row = if (up) p / slots else p;
        const groups = partials[0 .. s.k / 128];
        for (groups, 0..) |*part, block| {
            var products: [128]f64 = @splat(0);
            for (terms, 0..) |t, j| {
                const i = stressIndex(row, j);
                if (i / 128 == block) products[i % 128] = t;
            }
            part.* = ct.rows.sumIn(acc, order, &products);
        }
        const sum = ct.rows.sumIn(acc, order, groups);
        const rounded: f64 = c.fromBf16(c.toBf16(@floatCast(sum)));
        const silu: f64 = c.fromBf16(c.toBf16(@floatCast(rounded / (1 + @exp(-rounded)))));
        const v = if (up) silu * rounded else sum;
        @memset(out[p * s.n ..][0..s.n], v);
    }
}

test "q4wide stress covers partial and scale accumulation with all three summation orders" {
    inline for (.{ true, false }) |up| {
        const entry = spec(up, .clean);
        var s = entry.served[0];
        s.rows = 4;
        const want: f64 = if (up) 81 else 9;
        const allow = c.boundExact(entry, want);
        const out = try std.testing.allocator.alloc(f64, s.rows * slots * s.n);
        defer std.testing.allocator.free(out);
        for (std.enums.values(g.Order)) |order| {
            for ([_]c.Accum{ .none, .f32, .f16, .bf16 }) |acc| {
                stress(up, s, acc, order, out);
                for (out) |v| switch (acc) {
                    .none, .f32 => try std.testing.expectEqual(want, v),
                    .f16, .bf16 => {
                        const need = if (acc == .f16) entry.sums.f16 else entry.sums.bf16;
                        try std.testing.expect(std.math.isFinite(v));
                        try std.testing.expect(@abs(v - want) >= allow * need);
                    },
                };
            }
        }
    }
}

test "q4wide rotated top eight spans the narrow and wide router paths with empty and sparse experts" {
    var ids: [129 * slots]i32 = undefined;
    for (rows) |m| {
        route(ids[0 .. m * slots]);
        var counts: [experts]usize = @splat(0);
        for (0..m) |r| {
            var used: [experts]bool = @splat(false);
            for (ids[r * slots ..][0..slots]) |id| {
                const e: usize = @intCast(id);
                try std.testing.expect(!used[e]);
                used[e] = true;
                counts[e] += 1;
            }
        }
        try std.testing.expectEqual(m, counts[0]);
        try std.testing.expectEqual((m + 10) / 11, counts[8]);
        try std.testing.expectEqual(0, counts[9]);
        try std.testing.expect(ids[0] != ids[1]);
        if (m == 65) try std.testing.expectEqual(0, ids[m * slots - 1]);
    }
}

test "q4wide first column exposes the BF16 pre-scale and swapped expert faults" {
    const a = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(123);
    const s: c.Shape = .{ .rows = 1, .n = 128, .k = 256 };
    inline for (.{ true, false }) |up| {
        const projections = if (up) 2 else 1;
        var scales: [experts * projections * 2]f32 = undefined;
        var x: [s.k + 8]u16 = undefined;
        const table = try a.alloc(u32, experts * projections * s.k * s.n / 4);
        defer a.free(table);
        inputs(&x, x.len, s.k, .random, prng.random());
        try weights(a, up, s, .random, prng.random(), table, &scales);
        const original = scales;
        earlyScale(&x, x.len, s.k, &scales);
        try std.testing.expectEqual(0x7fc0, x[s.k]);
        for (0..projections) |m| {
            const first = 2 * m;
            const next = first + 2 * projections;
            const correct = original[first] - original[first + 1];
            const early = c.fromBf16(x[0]) * scales[first] + c.fromBf16(x[128]) * scales[first + 1];
            try std.testing.expectEqual(2 * correct, early);
            try std.testing.expect(correct != original[next] - original[next + 1]);
            for (0..2) |block| {
                const word = (block * 4 * projections + m) * 256;
                try std.testing.expectEqual(0x38, table[word]);
            }
        }
    }
}
