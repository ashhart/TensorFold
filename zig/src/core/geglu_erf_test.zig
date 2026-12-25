//! GEGLU erf host checks: erf32 against libm's float64 erf, golden bits, a tanh red control, BF16 ranges.
const std = @import("std");
const op = @import("geglu_erf.zig");
const act_ref = @import("act_ref");

extern "c" fn erf(x: f64) f64;

fn bits(v: f32) u32 {
    return @bitCast(v);
}

/// Whether libm's value `w` rounds to one fp32 with room for libm's own error (2^-45, far beyond its ulp).
fn clear(w: f64) bool {
    const r: f32 = @floatCast(w);
    const lo = (@as(f64, r) + @as(f64, std.math.nextAfter(f32, r, -std.math.inf(f32)))) / 2;
    const hi = (@as(f64, r) + @as(f64, std.math.nextAfter(f32, r, std.math.inf(f32)))) / 2;
    return w - lo > @abs(w) * 0x1p-45 and hi - w > @abs(w) * 0x1p-45;
}

test "GEGLU erf: erf32 is libm's float64 erf rounded once, 0 ulp, across fp32 from 2^-126 to past 4" {
    var checked: usize = 0;
    var near_tie: usize = 0;
    var b: u32 = @bitCast(@as(f32, 0x1p-126));
    while (b <= @as(u32, @bitCast(@as(f32, 4.5)))) : (b += 1_009) {
        const x: f32 = @bitCast(b);
        const w = erf(x);
        if (!clear(w)) {
            near_tie += 1;
            continue;
        }
        try std.testing.expectEqual(bits(@floatCast(w)), bits(op.erf32(x)));
        try std.testing.expectEqual(bits(@floatCast(-w)), bits(op.erf32(-x)));
        checked += 1;
    }
    try std.testing.expect(checked > 900_000 and near_tie < 8);
}

test "GEGLU erf: every fp32 from 3.75 to 4.25, where erf32 reaches 1, against libm" {
    var b: u32 = @bitCast(@as(f32, 3.75));
    while (b <= @as(u32, @bitCast(@as(f32, 4.25)))) : (b += 1) {
        const x: f32 = @bitCast(b);
        const w = erf(x);
        if (clear(w)) try std.testing.expectEqual(bits(@floatCast(w)), bits(op.erf32(x)));
    }
    try std.testing.expectEqual(@as(f32, 1 - 0x1p-24), op.erf32(3.9)); // erfc(3.9) = 3.5e-8 is over half an ulp
    try std.testing.expectEqual(@as(f32, 1), op.erf32(3.92)); // erfc(3.92) = 2.96e-8, under 2^-25
}

test "GEGLU erf: golden fp32 bits of erf32, the erf GELU's steps and the tanh form's, which differ at every point" {
    const rows = [_]struct { x: f32, erf: u32, gelu: u32, tanh: u32 }{
        .{ .x = 1, .erf = 0x3f57bb3d, .gelu = 0x3f57625e, .tanh = 0x3f57585c },
        .{ .x = 0.5, .erf = 0x3f053f7b, .gelu = 0x3eb103af, .tanh = 0x3eb1016d },
        .{ .x = 2, .erf = 0x3f7ecd71, .gelu = 0x3ffa2d0c, .tanh = 0x3ffa3042 },
        .{ .x = -3, .erf = 0xbf7ffe8d, .gelu = 0xbb84b340, .tanh = 0xbb6e6200 },
        .{ .x = 1.5, .erf = 0x3f7752ab, .gelu = 0x3fb32c4b, .tanh = 0x3fb32529 },
        .{ .x = -0.75, .erf = 0xbf360e4c, .gelu = 0xbe2e0cc0, .tanh = 0xbe2e1ed2 },
        .{ .x = 2.25, .erf = 0x3f7fa024, .gelu = 0x400e3d5c, .tanh = 0x400e4255 },
        .{ .x = -5, .erf = 0xbf800000, .gelu = 0xb5c80000, .tanh = 0xb4a00000 },
    };
    for (rows) |r| {
        try std.testing.expectEqual(r.erf, bits(op.erf32(r.x)));
        try std.testing.expectEqual(r.gelu, bits(op.geluErf32(r.x)));
        try std.testing.expect(r.gelu != r.tanh);
        try std.testing.expect(bits(op.geluTanh32(r.x)) != r.gelu); // red control: tanh never gives the erf bits
        try std.testing.expectEqual(r.gelu, bits(op.gegluErf32(r.x, 1)));
    }
}

test "GEGLU erf: the tanh form as a negative control differs on most BF16 gates and fails the exact row gate" {
    var gate: [512]f32 = undefined;
    var up: [512]f32 = undefined;
    var out: [512]f32 = undefined;
    var tanh_out: [512]f32 = undefined;
    var differ: usize = 0;
    var worst: f32 = 0;
    var finite: usize = 0;
    var h: u32 = 0;
    while (h < 0x10000) : (h += 1) {
        const x: f32 = @bitCast(h << 16);
        if (!std.math.isFinite(x) or @abs(x) > 6 or @abs(x) < 0x1p-4) continue; // equal past 6 and near 0
        finite += 1;
        const e = op.geluErf32(x);
        const t = op.geluTanh32(x);
        if (bits(e) != bits(t)) differ += 1;
        worst = @max(worst, @abs(e - t));
    }
    try std.testing.expect(differ * 10 > finite * 9 and worst > 4e-4); // 1630 of 1666, 4.7e-4 at 2.6875
    var prng = std.Random.DefaultPrng.init(17);
    for (&gate, &up) |*g, *u| {
        g.* = op.bf16(prng.random().float(f32) * 12 - 6);
        u.* = op.bf16(prng.random().float(f32) * 4 - 2);
    }
    op.gegluErfRows(&gate, &up, &out);
    for (&tanh_out, gate, up) |*o, g, u| o.* = op.Activation.gelu_tanh.glu(g, u);
    try std.testing.expect(op.isGegluErfRow(&gate, &up, &out));
    try std.testing.expect(!op.isGegluErfRow(&gate, &up, &tanh_out));
    tanh_out = out;
    tanh_out[17] = op.gegluTanh32(gate[17], up[17]) + 1; // one lane off is enough
    try std.testing.expect(!op.isGegluErfRow(&gate, &up, &tanh_out));
}

test "GEGLU erf: the exact BF16 rows sit inside the CUDA contract's ranges, the tanh form's fall out" {
    var outside: usize = 0;
    var tried: usize = 0;
    var prng = std.Random.DefaultPrng.init(23);
    for (0..20_000) |_| {
        const x = op.bf16(prng.random().float(f32) * 16 - 8);
        const u = op.bf16(prng.random().float(f32) * 4 - 2);
        const r = act_ref.geluErfRange(x, u);
        const exact: f64 = op.gegluErfBf16(x, u);
        try std.testing.expect(r[0] <= exact and exact <= r[1]);
        const t: f64 = op.bf16(op.bf16(op.geluTanh32(x)) * u);
        tried += 1;
        if (t < r[0] or t > r[1]) outside += 1;
    }
    try std.testing.expect(outside * 20 > tried); // over 5% of tanh rows would turn the CUDA contract check red
}

test "GEGLU erf: admission maps gelu to erf, the PyTorch tanh name to tanh, and refuses the rest" {
    const A = op.Activation;
    try std.testing.expectEqual(A.gelu_erf, A.fromHiddenAct("gelu").?);
    try std.testing.expectEqual(A.gelu_tanh, A.fromHiddenAct("gelu_pytorch_tanh").?);
    for ([_][]const u8{ "gelu_python", "gelu_new", "gelu_fast", "gelu_accurate", "quick_gelu", "gelu_10", "silu", "GELU", "" }) |name|
        try std.testing.expect(A.fromHiddenAct(name) == null);
    try std.testing.expect(bits(A.gelu_erf.glu(1, 1)) != bits(A.gelu_tanh.glu(1, 1)));
}
