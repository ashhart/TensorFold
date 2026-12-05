//! HIP-DOT-Q4's order cells: planted expert rows whose bits tell HIP-DOT-Q4 from the other orders a dot could run.
const std = @import("std");
const lm = @import("inkling2_loop_model");
const bf = @import("bf16_round");
const ref = @import("contract_inkling2_experts_ref.zig");

/// The dot orders the order cells tell apart: HIP-DOT-Q4 and each planted control's (experts.hip Plant).
pub const Order = enum { q4, serial, w32, quarters, seq_join, right_join, unfused };

/// What a planted row separates: chains and joins, W32's lanes, contiguous quarters, fused from unfused products.
pub const Pattern = enum { chains, lanes, quarters, overflow };

/// The small x value: half an fp32 ulp of 1, so 1 + it is a tie that rounds back to 1.
const small: f32 = 0x1p-24;
/// The overflow row's x value; every planted x is in an activation's range (|x| <= 64).
const big: f32 = 64;
/// The NVFP4 outer factor of an overflow expert: amax / den = 2^112, so its weights reach 2^122.
const overflow_phi: f32 = 0x1p112;
/// The contract's NVFP4 denominator; bf16(2695.75) is 2688 = bf16(den).
pub const den: f32 = 2695.75;

/// The chain-0 input of the quarters row: the first multiple of 128 (chunk 4 i, chain 0) in a later quarter than 8.
pub fn late(k: usize) usize {
    return 128 * (std.math.divCeil(usize, k, 512) catch unreachable);
}

/// Held expert i of an order cell: even ones hold the chains, lanes and quarters rows, odd ones the overflow rows.
pub fn overflowExpert(i: usize) bool {
    return i % 2 == 1;
}

/// The pattern of output column `col`'s rows (gate and up alike) in held expert i.
pub fn patternOf(i: usize, col: usize) Pattern {
    if (overflowExpert(i)) return .overflow;
    return ([_]Pattern{ .chains, .lanes, .quarters })[col % 3];
}

/// Held expert i's NVFP4 amax: phi 1 for the unit rows, 2^112 for the overflow rows.
pub fn amax(i: usize) f32 {
    return if (overflowExpert(i)) 2688 * overflow_phi else 2688;
}

/// The x row every token (gate/up) or route (down) of an order cell reads: zero but at the planted inputs.
pub fn xRow(k: usize, out: []u16) void {
    @memset(out[0..k], 0);
    const q = late(k);
    for ([_]struct { usize, f32 }{
        .{ 0, small }, .{ 8, 1 },     .{ 16, small }, .{ 24, 1 },  .{ 32, 1 },  .{ 64, small },
        .{ 96, 1 },    .{ q, small }, .{ q + 8, 1 },  .{ 4, big }, .{ 5, big }, .{ 6, big },
        .{ 20, big },
    }) |v| out[v[0]] = bf.bits(v[1]);
}

fn setCode(f: ref.Format, codes: []u8, at: usize, code: u8) void {
    if (f == .mxfp8) {
        codes[at] = code;
    } else if (at % 2 == 0) codes[at / 2] |= code else codes[at / 2] |= code << 4;
}

/// One row of pattern p at k inputs as stored: codes zero but where planted, unit scales but the overflow row's.
pub fn row(f: ref.Format, p: Pattern, k: usize, codes: []u8, scales: []u8) void {
    const nv = f == .nvfp4;
    @memset(codes, 0);
    @memset(scales, if (nv) 0x38 else 127);
    const plus: u8 = if (nv) 2 else 0x38; // +1
    const minus: u8 = if (nv) 10 else 0xb8; // -1
    const q = late(k);
    const unit: []const struct { usize, u8 } = switch (p) {
        .chains => &.{ .{ 0, plus }, .{ 32, plus }, .{ 64, plus }, .{ 96, minus } },
        .lanes => &.{ .{ 0, plus }, .{ 8, plus }, .{ 16, plus }, .{ 24, minus } },
        .quarters => &.{ .{ 8, plus }, .{ q, plus }, .{ q + 8, minus } },
        .overflow => &.{},
    };
    for (unit) |t| setCode(f, codes, t[0], t[1]);
    if (p != .overflow) return;
    // weights -1.5 2^121, 2^122, -2^120 and a negative fourth, against x 64: products -1.5 2^127, 2^128, -2^126
    if (nv) {
        for ([_]struct { usize, u8 }{ .{ 4, 13 }, .{ 5, 6 }, .{ 6, 10 }, .{ 20, 10 } }) |t| setCode(f, codes, t[0], t[1]);
        scales[0] = 0x78; // 256: -3, 4 and -1 times 256 times 2^112
        scales[1] = 0x08; // 2^-6: the fourth weight -2^106
    } else {
        for ([_]struct { usize, u8 }{ .{ 4, 0xbc }, .{ 5, 0x40 }, .{ 6, 0xb0 }, .{ 20, 0x81 } }) |t| setCode(f, codes, t[0], t[1]);
        scales[0] = 248; // 2^121: -1.5, 2, -0.5 and -2^-9 times 2^121
    }
}

/// One output's fp32 sum of w[e] * x[e] in `order`; w and x hold bf16 values.
pub fn sum(order: Order, w: []const f64, x: []const f64) f32 {
    const k = w.len;
    switch (order) {
        .q4 => return ref.q4Sum(w, x),
        .serial => {
            var s: f32 = 0;
            for (w, x) |a, b| s = s + @as(f32, @floatCast(a)) * @as(f32, @floatCast(b));
            return s;
        },
        .w32 => {
            var lane: [32]f32 = @splat(0);
            for (w, x, 0..) |a, b, e| lane[(e / 8) % 32] = @mulAdd(f32, @floatCast(a), @floatCast(b), lane[(e / 8) % 32]);
            var o: usize = 1;
            while (o < 32) : (o *= 2) {
                var next: [32]f32 = undefined;
                for (&next, 0..) |*v, l| v.* = lane[l] + lane[l ^ o];
                lane = next;
            }
            return lane[0];
        },
        .quarters => {
            const chunks = std.math.divCeil(usize, k, 32) catch unreachable;
            var c: [4]f32 = @splat(0);
            for (w, x, 0..) |a, b, e| {
                const at = &c[quarterOf(e / 32, chunks)];
                at.* = @mulAdd(f32, @floatCast(a), @floatCast(b), at.*);
            }
            return (c[0] + c[1]) + (c[2] + c[3]);
        },
        .seq_join, .right_join, .unfused => {
            var c: [4]f32 = @splat(0);
            for (w, x, 0..) |a, b, e| {
                const at = &c[(e / 32) % 4];
                const p = @as(f32, @floatCast(a));
                const q = @as(f32, @floatCast(b));
                at.* = if (order == .unfused) at.* + p * q else @mulAdd(f32, p, q, at.*);
            }
            return switch (order) {
                .seq_join => ((c[0] + c[1]) + c[2]) + c[3],
                .right_join => c[0] + (c[1] + (c[2] + c[3])),
                else => (c[0] + c[1]) + (c[2] + c[3]),
            };
        },
    }
}

/// The contiguous quarter chunk q of `chunks` falls in: quarter j holds chunks floor(j C / 4) to floor((j + 1) C / 4).
pub fn quarterOf(q: usize, chunks: usize) usize {
    var j: usize = 0;
    while (j < 3 and q >= (j + 1) * chunks / 4) j += 1;
    return j;
}

/// The bf16 bits an order gives a down output (one row) or a gate/up output (its gate and up rows alike).
fn outBits(order: Order, gate_up: bool, w: []const f64, x: []const f64) u16 {
    const d = lm.bf16(sum(order, w, x));
    return ref.bits(if (gate_up) lm.expertActivation(d, d) else d);
}

fn decoded(f: ref.Format, p: Pattern, k: usize, w: []f64) !void {
    var codes: [ref.max_k]u8 = undefined;
    var scales: [ref.max_k / 16]u8 = undefined;
    const rb = if (f == .nvfp4) k / 2 else k;
    const rs = k / ref.group(f);
    row(f, p, k, codes[0..rb], scales[0..rs]);
    switch (f) {
        .nvfp4 => try lm.nvfp4ReferenceRow(codes[0..rb], scales[0..rs], amax(if (p == .overflow) 1 else 0), den, w[0..k]),
        .mxfp8 => try lm.mxfp8ReferenceRow(codes[0..rb], scales[0..rs], w[0..k]),
    }
}

fn xValues(k: usize, out: []f64) void {
    var h: [ref.max_k]u16 = undefined;
    xRow(k, &h);
    for (out[0..k], h[0..k]) |*v, b| v.* = bf.value(b);
}

test "the order rows' HIP-DOT-Q4 sums are 2^-24, 0, 0 and the overflow row's negative fourth term, at every width" {
    for ([_]ref.Format{ .nvfp4, .mxfp8 }) |f| for ([_]usize{ 2304, 1152, 256 }) |k| {
        var w: [ref.max_k]f64 = undefined;
        var x: [ref.max_k]f64 = undefined;
        xValues(k, &x);
        const fourth: f32 = if (f == .nvfp4) -0x1p112 else -0x1p118;
        for (std.enums.values(Pattern), [_]f32{ small, 0, 0, fourth }) |p, want| {
            try decoded(f, p, k, &w);
            try std.testing.expectEqual(want, ref.q4Sum(w[0..k], x[0..k]));
        }
        // unfused, the overflow row's 2^128 product is infinite before the chain can cancel it
        try decoded(f, .overflow, k, &w);
        try std.testing.expect(std.math.isPositiveInf(sum(.unfused, w[0..k], x[0..k])));
    };
}

test "the order rows tell HIP-DOT-Q4 from every control's order, through the real decode and the activation" {
    for ([_]ref.Format{ .nvfp4, .mxfp8 }) |f| for ([_]usize{ 2304, 1152, 256 }) |k| for ([_]bool{ false, true }) |gu| {
        var w: [ref.max_k]f64 = undefined;
        var x: [ref.max_k]f64 = undefined;
        xValues(k, &x);
        for (std.enums.values(Order)[1..]) |o| {
            var told = false;
            for (std.enums.values(Pattern)) |p| {
                try decoded(f, p, k, &w);
                if (outBits(o, gu, w[0..k], x[0..k]) != outBits(.q4, gu, w[0..k], x[0..k])) told = true;
            }
            if (!told) {
                std.debug.print("{t} at {d} inputs ({t}, gate/up {}) gives HIP-DOT-Q4's bits on every order row\n", .{ o, k, f, gu });
                return error.TestUnexpectedResult;
            }
        }
    };
}

test "each order row separates what it is built for: chains and joins, W32 lanes, quarters at 256 inputs, fusing" {
    var w: [ref.max_k]f64 = undefined;
    var x: [ref.max_k]f64 = undefined;
    for ([_]ref.Format{ .nvfp4, .mxfp8 }) |f| for ([_]usize{ 2304, 1152, 256 }) |k| {
        xValues(k, &x);
        try decoded(f, .chains, k, &w);
        try std.testing.expectEqual(@as(f32, 0), sum(.serial, w[0..k], x[0..k]));
        try std.testing.expectEqual(@as(f32, 0), sum(.seq_join, w[0..k], x[0..k]));
        try std.testing.expectEqual(@as(f32, 2 * small), sum(.right_join, w[0..k], x[0..k]));
        try std.testing.expectEqual(@as(f32, small), sum(.w32, w[0..k], x[0..k])); // the chains row alone misses W32
        try decoded(f, .lanes, k, &w);
        try std.testing.expectEqual(@as(f32, small), sum(.w32, w[0..k], x[0..k]));
        try decoded(f, .quarters, k, &w);
        try std.testing.expectEqual(@as(f32, small), sum(.quarters, w[0..k], x[0..k]));
    };
    // at 256 inputs the chains row's quarters (inputs 0 and 32, then 64 and 96) join to HIP-DOT-Q4's own 2^-24
    xValues(256, &x);
    try decoded(.nvfp4, .chains, 256, &w);
    try std.testing.expectEqual(@as(f32, small), sum(.quarters, w[0..256], x[0..256]));
}

test "contiguous quarters split 72, 36, 8 and odd chunk counts as floor(j C / 4)" {
    for ([_]usize{ 72, 36, 8, 9, 5, 3, 1 }) |chunks| {
        var size: [4]usize = @splat(0);
        for (0..chunks) |q| size[quarterOf(q, chunks)] += 1;
        for (size, 0..) |n, j| try std.testing.expectEqual((j + 1) * chunks / 4 - j * chunks / 4, n);
    }
}
