//! Ergo's three bf16 roundings at the reference's points (modeling_ergo.py :118, :247-249, :405), on the CPU math.
const std = @import("std");
const ref = @import("ergo_ref.zig");
const t = std.testing;

const rsf: f32 = 2.8284271247461903; // routed_scaling_factor, 2 * sqrt(2)

fn sigmoid(l: f32) f32 {
    return 1.0 / (1.0 + @exp(-l)); // the router's own form for l >= 0
}

test "Ergo router: w / (sum + 1e-20) * routed_scaling_factor in fp32, in that order, then bf16 (:404-405)" {
    var differs: usize = 0; // inputs where the other order, w * (rsf / sum), gives another bf16 weight
    for ([_]u32{ 0, 1, 36085, 44521, 44974 }) |n| { // found by search: the last three tell the orders apart
        var logits: [16]f32 = undefined;
        for (&logits, 0..) |*l, i| l.* = 0.05 + 0.173 * @as(f32, @floatFromInt(i)) + 0.0000071 * @as(f32, @floatFromInt(n));
        const bias: [16]f32 = @splat(0.0);
        var ids: [8]u32 = undefined;
        var wts: [8]f32 = undefined;
        ref.sigmoidTopkRouterCpu(&logits, &bias, 8, rsf, &ids, &wts);
        var sum: f32 = 0;
        for (ids) |e| sum += sigmoid(logits[e]); // the order the router adds them: its picks' order
        for (ids, wts) |e, w| {
            const p = sigmoid(logits[e]);
            const want = ref.bf16Round(p / (sum + 1e-20) * rsf);
            try t.expectEqual(want, w);
            if (ref.bf16Round(p * (rsf / sum)) != want) differs += 1;
        }
    }
    try t.expect(differs > 0); // these inputs tell the two normalisation orders apart after bf16
}

test "Ergo RoPE: fp32 cos and sin from fp64 trig, each product rounded, then the sum (:105, :113-118, :153)" {
    const hd = 128;
    const pos: u32 = 30011; // a long-context position: here the three cos forms give different rotated bf16
    var v: [hd]f32 = undefined;
    for (&v, 0..) |*x, i| x.* = ref.bf16Round(0.25 + 0.013 * @as(f32, @floatFromInt(i)));
    var got = v;
    ref.interleavedRopeCpu(&got, pos, 1_000_000.0);
    var from_f32_trig: usize = 0; // pairs where f32 trig of an f32 angle gives another cos than fp64 trig
    var from_bf16: usize = 0; // pairs where bf16 cos differs from fp32-from-fp64 cos
    var bf16_out: usize = 0; // rotated values whose bf16 differs from the f32-trig rotate's bf16
    for (0..hd / 2) |i| {
        const e: f32 = @as(f32, @floatFromInt(2 * i)) / @as(f32, hd);
        const inv: f32 = 1.0 / @as(f32, @floatCast(std.math.pow(f64, 1_000_000.0, e)));
        const angle = @as(f64, @floatFromInt(pos)) * @as(f64, inv);
        const c: f32 = @floatCast(@cos(angle));
        const s: f32 = @floatCast(@sin(angle));
        const a = v[2 * i];
        const b = v[2 * i + 1];
        const p0 = a * c;
        const p1 = b * s;
        const p2 = b * c;
        const p3 = a * s;
        try t.expectEqual(p0 - p1, got[2 * i]);
        try t.expectEqual(p2 + p3, got[2 * i + 1]);
        const a32: f32 = @as(f32, @floatFromInt(pos)) * inv;
        const c32 = @cos(a32);
        if (c32 != c) from_f32_trig += 1;
        if (ref.bf16Round(c) != c) from_bf16 += 1;
        if (ref.bf16Round(a * c32 - b * @sin(a32)) != ref.bf16Round(got[2 * i])) bf16_out += 1;
    }
    try t.expect(from_f32_trig > 0 and from_bf16 > 0 and bf16_out > 0); // these inputs tell the three apart
    if (comptime !@hasDecl(ref, "ropeTable")) return error.NoRopeTable; // the forward's table, below
    var table: [2 * hd / 2][2]f32 = undefined; // two rows, the second at this position
    ref.ropeTable(&table, &.{ 0, pos }, hd, 1_000_000.0);
    for (0..hd / 2) |i| {
        try t.expectEqual([2]f32{ 1, 0 }, table[i]); // position 0: cos 1, sin 0
        const e: f32 = @as(f32, @floatFromInt(2 * i)) / @as(f32, hd);
        const angle = @as(f64, @floatFromInt(pos)) * @as(f64, 1.0 / @as(f32, @floatCast(std.math.pow(f64, 1_000_000.0, e))));
        try t.expectEqual([2]f32{ @floatCast(@cos(angle)), @floatCast(@sin(angle)) }, table[hd / 2 + i]);
    }
}

test "Ergo rounding: qk_scale is sqrt(global_attention_scale) in bf16, Q and K times it rounded to bf16" {
    try t.expectEqual(@as(f32, 1.4140625), ref.qkScale(2.0)); // sqrt(2) = 1.41421356... to bf16
    try t.expectEqual(@as(f32, 1.0), ref.qkScale(1.0)); // no global_attention_scale: Q and K unchanged
    const s = ref.qkScale(2.0);
    // 2.9 is bf16 2.90625; times 1.4140625 is 4.1096..., which rounds to bf16 4.125
    try t.expectEqual(@as(f32, 4.125), ref.qkScaled(2.9, s));
    // one bf16 round of the f32 product (2.9 times f32 sqrt(2)) gives 4.09375: the two-round order is what shows
    try t.expectEqual(@as(f32, 4.09375), ref.bf16Round(2.9 * @as(f32, @floatCast(@sqrt(2.0)))));
    try t.expectEqual(ref.bf16Round(1.3), ref.qkScaled(1.3, 0)); // local layers: the rotated value's bf16 alone
}
