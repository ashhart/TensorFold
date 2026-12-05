// Tests for looped_math.zig against hand-computed values from the published
// reference (jasontitus/loopedqwen, mlx-serve patch).

const std = @import("std");
const math = @import("looped_math.zig");

fn expectNear(actual: []const f32, want: []const f32) !void {
    try std.testing.expectEqual(want.len, actual.len);
    for (actual, want) |a, w| {
        if (!std.math.approxEqAbs(f32, a, w, 1e-5)) {
            std.debug.print("got {d} want {d}\n", .{ a, w });
            return error.TestExpectedEqual;
        }
    }
}

test "rem index counts down" {
    try std.testing.expectEqual(@as(usize, 0), math.remIndex(1, 0));
    try std.testing.expectEqual(@as(usize, 2), math.remIndex(3, 0));
    try std.testing.expectEqual(@as(usize, 1), math.remIndex(3, 1));
    try std.testing.expectEqual(@as(usize, 0), math.remIndex(3, 2));
}

test "entry gates fold base plus pass and descending rem" {
    const h = 2;
    const n_extra = 2;
    const sb = [_]f32{ 0.0, 0.0 };
    const mb = [_]f32{ 0.5, -0.5 };
    // pass rows: p0 = {1, 2}, p1 = {3, 4}
    const sp = [_]f32{ 1, 2, 3, 4 };
    const mp = [_]f32{ 0.1, 0.2, 0.3, 0.4 };
    // rem rows: r0 = {10, 20}, r1 = {30, 40}
    const sr = [_]f32{ 10, 20, 30, 40 };
    const mr = [_]f32{ 1, 2, 3, 4 };
    var gs: [h]f32 = undefined;
    var gm: [h]f32 = undefined;
    // p_idx 0 -> rem 1: gs = tanh({0+1+30, 0+2+40}) = tanh({31, 42})
    math.entryGates(&sb, &sp, &sr, &mb, &mp, &mr, n_extra, 0, &gs, &gm);
    try expectNear(&gs, &.{ std.math.tanh(@as(f32, 31.0)), std.math.tanh(@as(f32, 42.0)) });
    try expectNear(&gm, &.{ 0.5 + 0.1 + 3, -0.5 + 0.2 + 4 });
    // p_idx 1 -> rem 0
    math.entryGates(&sb, &sp, &sr, &mb, &mp, &mr, n_extra, 1, &gs, &gm);
    try expectNear(&gs, &.{ std.math.tanh(@as(f32, 13.0)), std.math.tanh(@as(f32, 24.0)) });
    try expectNear(&gm, &.{ 0.5 + 0.3 + 1, -0.5 + 0.4 + 2 });
}

test "mixer gates add one to delta kappa only" {
    const h = 2;
    const dk = [_]f32{ 0.1, 0.2 };
    const dkp = [_]f32{ 0.01, 0.02, 0.03, 0.04 };
    const dkr = [_]f32{ 0.001, 0.002, 0.003, 0.004 };
    const g = [_]f32{ 1.0, 2.0 };
    const gp = [_]f32{ 0.1, 0.2, 0.3, 0.4 };
    const gr = [_]f32{ 0.5, 0.6, 0.7, 0.8 };
    var odk: [h]f32 = undefined;
    var ge: [h]f32 = undefined;
    // n_extra 2, p_idx 1 -> rem 0: odk = 1 + {0.1+0.03+0.001, 0.2+0.04+0.002}
    math.mixerGates(&dk, &dkp, &dkr, &g, &gp, &gr, 2, 1, &odk, &ge);
    try expectNear(&odk, &.{ 1.131, 1.242 });
    try expectNear(&ge, &.{ 1.0 + 0.3 + 0.5, 2.0 + 0.4 + 0.6 });
}

test "lora gate scales and adds pass plus rem" {
    const rank = 2;
    const pd = [_]f32{ 0.1, 0.2, 0.3, 0.4 };
    const rd = [_]f32{ 0.5, 0.6, 0.7, 0.8 };
    var f: [rank]f32 = undefined;
    // scale 2.0, n_extra 2, p_idx 0 -> rem 1: f = 2 * (1 + {0.1+0.7, 0.2+0.8})
    math.loraGate(2.0, &pd, &rd, 2, 0, &f);
    try expectNear(&f, &.{ 2.0 * 1.8, 2.0 * 2.0 });
}

test "workspace entry is identity when both gates are zero" {
    const h = 4;
    const rank = 2;
    const anchor = [_]f32{ 1, -2, 3, -4 };
    const s_prev = [_]f32{ 5, 6, 7, 8 };
    const ones = [_]f32{ 1, 1, 1, 1 };
    const ea = @as([2 * h * rank]f32, @splat(0));
    const eb = @as([rank * h]f32, @splat(0));
    const gs = @as([h]f32, @splat(0));
    const gm = @as([h]f32, @splat(0));
    var scratch: [2 * h + rank + h]f32 = undefined;
    var out: [h]f32 = undefined;
    math.workspaceEntry(&anchor, &s_prev, &ones, &ones, &ea, &eb, &gs, &gm, rank, &scratch, &out);
    try expectNear(&out, &anchor);
}

test "cross pass mixer is identity on x when delta and dk are zero" {
    const h = 4;
    const rank = 2;
    const x = [_]f32{ 1, -2, 3, -4 };
    const m_prev = [_]f32{ 5, 6, 7, 8 };
    const ones = @as([h]f32, @splat(1));
    const ma = @as([h * rank]f32, @splat(0));
    const mb = @as([rank * h]f32, @splat(0));
    const odk = @as([h]f32, @splat(1));
    const ge = @as([h]f32, @splat(0));
    var scratch: [h + rank + h]f32 = undefined;
    var out: [h]f32 = undefined;
    math.crossPassMixer(&x, &m_prev, &ones, &ma, &mb, &odk, &ge, rank, &scratch, &out);
    try expectNear(&out, &x);
}

test "rms norm matches reference definition" {
    // x = {3, 4}: mean(x^2) = 12.5; inv = 1/sqrt(12.5 + 1e-5)
    const x = [_]f32{ 3, 4 };
    const w = [_]f32{ 2, 0.5 };
    var out: [2]f32 = undefined;
    math.rmsNorm(&x, &w, &out);
    const inv = 1.0 / @sqrt(12.5 + math.rms_eps);
    try expectNear(&out, &.{ 3 * inv * 2, 4 * inv * 0.5 });
}

test "workspace entry applies state and mix terms" {
    // h = 2, rank = 1; entry_a_t [4,1] = {1,0,0,0} picks ns[0];
    // entry_b_t [1,2] = {1,0} puts the delta on element 0.
    const h = 2;
    const rank = 1;
    const anchor = [_]f32{ 2, 2 };
    const s_prev = [_]f32{ 2, 2 };
    const ones = [_]f32{ 1, 1 };
    const ea = [_]f32{ 1, 0, 0, 0 };
    const eb = [_]f32{ 1, 0 };
    const gs = [_]f32{ 0.5, 0.5 };
    const gm = [_]f32{ 1, 1 };
    var scratch: [2 * h + rank + h]f32 = undefined;
    var out: [h]f32 = undefined;
    math.workspaceEntry(&anchor, &s_prev, &ones, &ones, &ea, &eb, &gs, &gm, rank, &scratch, &out);
    // ns = na = anchor normalized: x/sqrt(mean(4)+1e-5) ≈ x/2
    // s_hat ≈ ns * rms(anchor)/rms(ns) ≈ ns * ~1 = {~1, ~1}
    // delta = {ns[0], 0}
    // out[0] = 2 + 0.5*(ns0*scale - 2) + ns0 ; out[1] = 2 + 0.5*(ns1*scale - 2)
    const inv = 1.0 / @sqrt(4.0 + math.rms_eps);
    const ns0 = 2 * inv;
    const scale = @sqrt(8.0 + math.ratio_eps) / @sqrt(2 * ns0 * ns0 + math.ratio_eps);
    const shat = ns0 * scale;
    try expectNear(&out, &.{
        2 + 0.5 * (shat - 2) + ns0,
        2 + 0.5 * (shat - 2),
    });
}
