//! Ergo's three bf16 roundings at the reference's points (modeling_ergo.py :118, :247-249, :405), on the CPU math.
const std = @import("std");
const ref = @import("ergo_ref.zig");
const t = std.testing;

const rsf: f32 = 2.8284271247461903; // routed_scaling_factor, 2 * sqrt(2)

test "Ergo rounding: the router's top-k weights are rounded to bf16 and back after normalising and scaling" {
    var logits: [16]f32 = undefined;
    for (&logits, 0..) |*l, i| l.* = -1.3 + 0.37 * @as(f32, @floatFromInt(i));
    const bias: [16]f32 = @splat(0.0);
    var ids: [8]u32 = undefined;
    var wts: [8]f32 = undefined;
    ref.sigmoidTopkRouterCpu(&logits, &bias, 8, rsf, &ids, &wts);
    var denom: f32 = 0;
    for (ids) |e| denom += 1.0 / (1.0 + @exp(-logits[e]));
    var differs: usize = 0;
    for (ids, wts) |e, w| {
        const unrounded = 1.0 / (1.0 + @exp(-logits[e])) * (rsf / denom);
        try t.expectEqual(ref.bf16Round(unrounded), w); // the weight the expert sum reads
        try t.expectEqual(w, ref.bf16Round(w)); // a bf16 value
        if (w != unrounded) differs += 1;
    }
    try t.expect(differs > 0); // these inputs tell a bf16 weight from an f32 one
}

test "Ergo rounding: rotary cos and sin are rounded to bf16 before the f32 rotate" {
    const hd = 128;
    var v: [hd]f32 = undefined;
    for (&v, 0..) |*x, i| x.* = ref.bf16Round(0.25 + 0.013 * @as(f32, @floatFromInt(i)));
    var got = v;
    ref.interleavedRopeCpu(&got, 37, 1_000_000.0);
    var differs: usize = 0;
    for (0..hd / 2) |i| {
        const inv_freq = 1.0 / std.math.pow(f64, 1_000_000.0, (2.0 * @as(f64, @floatFromInt(i))) / hd);
        const angle: f32 = @floatCast(37.0 * inv_freq);
        const c = ref.bf16Round(@cos(angle));
        const s = ref.bf16Round(@sin(angle));
        const a = v[2 * i];
        const b = v[2 * i + 1];
        try t.expectEqual(a * c - b * s, got[2 * i]);
        try t.expectEqual(a * s + b * c, got[2 * i + 1]);
        if (got[2 * i] != a * @cos(angle) - b * @sin(angle)) differs += 1;
    }
    try t.expect(differs > 0); // these inputs tell bf16 cos and sin from f32 ones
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
