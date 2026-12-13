//! Host checks for W4A4 CUDA contract compile, compiler-bound nvcc 13.3 records, Gate 4 stress witness, and strict env.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const contract_w4 = @import("contract_nvfp4_w4a4.zig");
const ref = @import("contract_nvfp4_w4a4_ref.zig");
const c = core.contract.spec;
const rows = core.contract.rows;
const w4 = cuda.nvfp4_w4a4;

test "nvfp4 w4a4 contract: records stay pending on unmeasured compilers and bind nvcc 13.3 tuples" {
    const t = std.testing;
    const reg = core.contract.registry;
    const limits = core.contract.limits;
    var count: usize = 0;
    for (reg.cuda_pending) |r| {
        if (!std.mem.eql(u8, r.launch.image, "nvfp4_experts_w4a4_sm120")) continue;
        count += 1;
        for ([_]?limits.Nvcc{ null, .{ .major = 13, .minor = 0 }, .{ .major = 13, .minor = 2 }, .{ .major = 14, .minor = 0 } }) |release| {
            for (reg.usageFor(r, release)) |u| try t.expectEqual(@as(u32, 0), u.regs);
        }
        var bound = r;
        bound.usage = reg.usageFor(r, .{ .major = 13, .minor = 3 });
        try t.expectEqual(@as(usize, 0), try reg.checkCuda(t.allocator, &.{bound}, false));
    }
    try t.expectEqual(@as(usize, 3), count);
    _ = contract_w4.Set;
    _ = contract_w4.run;
}

test "nvfp4 w4a4 contract: Gate 4 stress witness is FP4-lossless and misses FP16/BF16 >= 100x in every order" {
    const t = std.testing;
    const k: usize = 64;
    var x: [k]u16 = undefined;
    var codes: [2 * (k / 2)]u8 = undefined;
    var scales: [2 * (k / 16)]u8 = undefined;
    var globals: [2]f32 = undefined;
    ref.fillW4a4Stress(&x, &codes, &scales, &globals, 1, 1, 2, 1, k);

    var xf: [k]f32 = undefined;
    for (0..k) |i| xf[i] = c.fromBf16(x[i]);
    var q_codes: [k / 2]u8 = undefined;
    var q_scales: [k / 16]u8 = undefined;
    var scratch: [k]u32 = undefined;
    const inv_g = w4.reference.quantRow(&xf, &q_codes, &q_scales, &scratch);
    var x_deq: [k]f64 = undefined;
    ref.dequantRow(&q_codes, &q_scales, inv_g, k, &x_deq);
    for (0..k) |i| try t.expectEqual(@as(f64, xf[i]), x_deq[i]);

    var terms_g: [k]f64 = undefined;
    var terms_u: [k]f64 = undefined;
    for (0..k / 16) |b| {
        const sfg: f64 = w4.reference.e4m3(scales[b]);
        const sfu: f64 = w4.reference.e4m3(scales[k / 16 + b]);
        for (0..16) |j| {
            const bg = codes[b * 8 + j / 2];
            const ng: u32 = if (j & 1 == 0) bg & 0xF else bg >> 4;
            terms_g[b * 16 + j] = x_deq[b * 16 + j] * @as(f64, w4.reference.e2m1Value(ng)) * sfg;
            const bu = codes[k / 2 + b * 8 + j / 2];
            const nu: u32 = if (j & 1 == 0) bu & 0xF else bu >> 4;
            terms_u[b * 16 + j] = x_deq[b * 16 + j] * @as(f64, w4.reference.e2m1Value(nu)) * sfu;
        }
    }
    const want_sum = rows.sumIn(.none, .sequential, &terms_g);
    try t.expectEqual(@as(f64, 3584.0), want_sum);
    const want_down = want_sum * globals[0];
    try t.expectEqual(@as(f64, 14.0), want_down);
    try t.expectEqual(@as(f64, 2.0), rows.sumIn(.none, .sequential, &terms_u));

    const bf16_spec: c.Spec = .{ .name = "t", .accum = .f32, .depth = struct {
        fn f(_: c.Shape) usize {
            return 1;
        }
    }.f, .ops = 1, .out = .bf16, .served = &.{} };
    const allow = c.boundExact(bf16_spec, want_down);
    for ([_]rows.Order{ .sequential, .pairwise, .strided }) |order| {
        try t.expectEqual(want_down, rows.sumIn(.f32, order, &terms_g) * globals[0]);
        try t.expect(!std.math.isFinite(rows.sumIn(.f16, order, &terms_g)));
        const got_bf = rows.sumIn(.bf16, order, &terms_g) * globals[0];
        try t.expect(@abs(got_bf - want_down) / allow >= 100.0);
    }
}

test {
    _ = core.contract.registry;
}
