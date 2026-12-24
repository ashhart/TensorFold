//! Host checks for qmmf_skinny_sm120 contract compile, pending resource records, references, and Gate 4 witnesses.
const std = @import("std");
const core = @import("core");
const contract_skinny = @import("contract_qmmf_skinny.zig");
const ref = @import("contract_qmmf_skinny_ref.zig");
const c = core.contract.spec;
const rows = core.contract.rows;

test "qmmf skinny contract: all 27 kernels are pending on every compiler with real launch geometry" {
    const t = std.testing;
    const reg = core.contract.registry;
    const limits = core.contract.limits;
    var count: usize = 0;
    for (reg.cuda_pending) |r| {
        if (!std.mem.eql(u8, r.launch.image, "qmmf_skinny_sm120")) continue;
        count += 1;
        try t.expectEqual(@as(u32, 0), r.launch.dynamic);
        for ([_]?limits.Nvcc{ null, .{ .major = 13, .minor = 0 }, .{ .major = 13, .minor = 2 }, .{ .major = 13, .minor = 3 }, .{ .major = 14, .minor = 0 } }) |release| {
            for (reg.usageFor(r, release)) |u| try t.expectEqual(@as(u32, 0), u.regs);
        }
    }
    try t.expectEqual(@as(usize, 27), count);
    _ = contract_skinny.Set;
    _ = contract_skinny.run;
}

test "qmmf skinny contract: gemvRef and sharedSwigluRef match exact BF16/SwiGLU math" {
    const t = std.testing;
    const m: usize = 2;
    const n: usize = 2;
    const k: usize = 64;
    var x: [m * k]u16 = @splat(c.toBf16(0.0));
    var wg: [n * k]u16 = @splat(c.toBf16(0.0));
    var wu: [n * k]u16 = @splat(c.toBf16(0.0));
    for (0..m) |r| {
        x[r * k + 0] = c.toBf16(2.0);
        x[r * k + 1] = c.toBf16(1.0);
    }
    wg[0 * k + 0] = c.toBf16(1.5);
    wg[1 * k + 1] = c.toBf16(-2.0);
    wu[0 * k + 0] = c.toBf16(0.5);
    wu[1 * k + 1] = c.toBf16(3.0);

    var want_g: [m * n]f64 = undefined;
    var mag_g: [m * n]f64 = undefined;
    ref.gemvRef(&x, &wg, m, n, k, k, 1.0, &want_g, &mag_g);
    try t.expectEqual(@as(f64, 3.0), want_g[0]);
    try t.expectEqual(@as(f64, -2.0), want_g[1]);

    var want_act: [m * n]f64 = undefined;
    var mag_act: [m * n]f64 = undefined;
    ref.sharedSwigluRef(&x, &wg, &wu, m, n, k, k, 1.0, 1.0, &want_act, &mag_act);
    try t.expectEqual(ref.swigluFromSums(3.0, 1.0), want_act[0]);
    try t.expectEqual(ref.swigluFromSums(-2.0, 3.0), want_act[1]);
}

test "qmmf skinny contract: SwiGLU Gate 4 witness is FP32-exact and misses FP16/BF16 >= 100x in every order" {
    const t = std.testing;
    const k: usize = 64;
    var x: [k]u16 = undefined;
    var wg: [k]u16 = undefined;
    var wu: [k]u16 = undefined;
    ref.fillSwigluStress(&x, &wg, &wu, 1, 1, k);

    var want: [1]f64 = undefined;
    var mag: [1]f64 = undefined;
    ref.sharedSwigluRef(&x, &wg, &wu, 1, 1, k, k, 1.0, 1.0, &want, &mag);
    try t.expectEqual(@as(f64, 16.0), want[0]);

    const bf16_spec: c.Spec = .{ .name = "t", .accum = .f32, .depth = struct {
        fn f(_: c.Shape) usize {
            return 1;
        }
    }.f, .ops = 2, .out = .bf16, .served = &.{} };
    const allow = c.boundExact(bf16_spec, want[0]);
    var tg: [k]f64 = undefined;
    var tu: [k]f64 = undefined;
    var got: [1]f64 = undefined;
    for ([_]rows.Order{ .sequential, .pairwise, .strided }) |order| {
        ref.simulateSwiglu(&x, &wg, &wu, 1, 1, k, k, .f32, order, &tg, &tu, &got);
        try t.expectEqual(want[0], got[0]);
        ref.simulateSwiglu(&x, &wg, &wu, 1, 1, k, k, .f16, order, &tg, &tu, &got);
        try t.expect(!std.math.isFinite(got[0]));
        ref.simulateSwiglu(&x, &wg, &wu, 1, 1, k, k, .bf16, order, &tg, &tu, &got);
        try t.expect(!std.math.isFinite(got[0]) or @abs(got[0] - want[0]) / allow >= 100.0);
    }
}

test {
    _ = core.contract.registry;
}
