//! Adversarial host tests for certified EXL3 head_screen_bound.hpp (FWHT, aligned error, ties, cancellation, FTZ).
const std = @import("std");
const t = std.testing;

extern "C" fn tf_hs_xnorm_ub(tot: f32, n_groups: c_int) f32;
extern "C" fn tf_hs_sqrt_up_from(s_hat: f32, a: f32) f32;
extern "C" fn tf_hs_old_sqrt_up_from(s_hat: f32, a: f32) f32;
extern "C" fn tf_hs_accum_xnorm2(ss: f32, xv: f32, xbits: u16) f32;
extern "C" fn tf_hs_f32_to_f16_bits(f: f32) u16;
extern "C" fn tf_hs_enorm_bounds(
    tot_e4: f32,
    tot_e8: f32,
    blk_usq: f32,
    tot_s4: f32,
    tot_s2: f32,
    sv: f32,
    n_groups: c_int,
    out_e4: *f32,
    out_e6: *f32,
) void;
extern "C" fn tf_hs_ub_safe(yhat: f32, xnorm: f32, enorm: f32, y_kind: c_int) f32;
extern "C" fn tf_hs_old_ub_safe(yhat: f32, xnorm: f32, enorm: f32) f32;
extern "C" fn tf_hs_round_f16(f: f32) f32;
extern "C" fn tf_hs_round_bf16(f: f32) f32;
extern "C" fn tf_hs_simulate_block(
    t_blk: [*]const f32,
    svh_blk: [*]const f32,
    xh: [*]const f32,
    k: c_int,
    wk: c_int,
    screen_mode: c_int,
    y_kind: c_int,
    ftz_flag: c_int,
    f16_daz_flag: c_int,
    out_full_f32: [*]f32,
    out_full_rnd: [*]f32,
    out_ub4: [*]f32,
    out_ub6: [*]f32,
    out_old_ub4: [*]f32,
    out_old_ub6: [*]f32,
    out_unguarded_ub4: ?[*]f32,
    out_unguarded_ub6: ?[*]f32,
    out_enorm4: [*]f32,
    out_enorm6: [*]f32,
    out_xnorm: ?*f32,
    out_e4_vec_col0: ?[*]f32,
    out_e8_vec_col0: ?[*]f32,
) void;

const SimResult = struct {
    full_f32: [128]f32,
    full_rnd: [128]f32,
    ub4: [128]f32,
    ub6: [128]f32,
    old_ub4: [128]f32,
    old_ub6: [128]f32,
    unguarded_ub4: [128]f32,
    unguarded_ub6: [128]f32,
    enorm4: [128]f32,
    enorm6: [128]f32,
    xnorm: f32,
};

fn simulateEx(
    t_blk: []const f32,
    svh: *const [128]f32,
    xh: []const f32,
    wk: c_int,
    screen_mode: c_int,
    y_kind: c_int,
    ftz: bool,
    f16_daz: bool,
    e4_col0: ?[]f32,
    e8_col0: ?[]f32,
) SimResult {
    var r: SimResult = undefined;
    tf_hs_simulate_block(
        t_blk.ptr,
        svh,
        xh.ptr,
        @intCast(xh.len),
        wk,
        screen_mode,
        y_kind,
        if (ftz) 1 else 0,
        if (f16_daz) 1 else 0,
        &r.full_f32,
        &r.full_rnd,
        &r.ub4,
        &r.ub6,
        &r.old_ub4,
        &r.old_ub6,
        &r.unguarded_ub4,
        &r.unguarded_ub6,
        &r.enorm4,
        &r.enorm6,
        &r.xnorm,
        if (e4_col0) |s| s.ptr else null,
        if (e8_col0) |s| s.ptr else null,
    );
    return r;
}

fn simulate(
    t_blk: []const f32,
    svh: *const [128]f32,
    xh: []const f32,
    wk: c_int,
    screen_mode: c_int,
    y_kind: c_int,
    ftz: bool,
    e4_col0: ?[]f32,
    e8_col0: ?[]f32,
) SimResult {
    return simulateEx(t_blk, svh, xh, wk, screen_mode, y_kind, ftz, false, e4_col0, e8_col0);
}

fn expectCertified(r: *const SimResult) !void {
    for (0..128) |c| {
        try t.expect(!std.math.isNan(r.ub4[c]));
        try t.expect(!std.math.isNan(r.ub6[c]));
        if (!std.math.isNan(r.full_rnd[c])) {
            try t.expect(r.ub4[c] >= r.full_rnd[c]);
            try t.expect(r.ub6[c] >= r.full_rnd[c]);
        }
    }
}

fn prngNext(state: *u64) f32 {
    var x = state.*;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    state.* = x;
    const u: u32 = @truncate((x *% 0x2545F4914F6CDD1D) >> 40);
    return (@as(f32, @floatFromInt(u)) / 16777216.0) * 2.0 - 1.0;
}

test "head screen bound: low-norm column in high-mass 128-col block (FWHT spread + svh amplification)" {
    const k: usize = 2048;
    const t_blk = try t.allocator.alloc(f32, k * 128);
    defer t.allocator.free(t_blk);
    const xh = try t.allocator.alloc(f32, k);
    defer t.allocator.free(xh);
    @memset(t_blk, 0.0);
    for (0..k) |i| {
        const sign: f32 = if ((i & 1) == 0) 1.0 else -1.0;
        const mag: f32 = if (i == 0) 64.0 else if (i == 1) -64.0 else sign * 2048.0;
        for (0..64) |c| {
            t_blk[i * 128 + 2 * c] = mag;
            t_blk[i * 128 + 2 * c + 1] = -mag;
        }
        xh[i] = if (i < 2) 1.0 else if ((i & 3) == 0) 256.0 else if ((i & 3) == 1) -256.0 else if ((i & 3) == 2) 0.00390625 else -0.00390625;
    }
    var svh: [128]f32 = @splat(0.0);
    svh[0] = 65504.0;
    for (0..k) |i| {
        if ((i & 7) == 0) {
            t_blk[i * 128 + 0] = 2048.0;
            t_blk[i * 128 + 1] = -2047.0;
        }
        if ((i & 7) == 4) {
            t_blk[i * 128 + 0] = -2048.0;
            t_blk[i * 128 + 1] = 2047.0;
        }
    }
    for ([_]c_int{ 4, 8 }) |wk| {
        for ([_]c_int{ 0, 1 }) |mode| {
            for ([_]c_int{ 0, 1, 2 }) |y_kind| {
                const r = simulate(t_blk, &svh, xh, wk, mode, y_kind, false, null, null);
                try expectCertified(&r);
                try t.expect(r.enorm4[0] > 0.0 and r.enorm6[0] > 0.0);
            }
        }
    }

    // Exact zero column 0 ((T*H)_col0 == 0 -> ||w_0|| == 0) where dot rounding leaks via FWHT * svh[0].
    @memset(t_blk, 0.0);
    @memset(xh, 0.0);
    t_blk[0 * 128 + 0] = 1024.0;
    t_blk[0 * 128 + 2] = -1024.0;
    xh[0] = 16384.0;
    t_blk[2 * 128 + 0] = 0.5;
    t_blk[2 * 128 + 1] = -0.5;
    xh[2] = 1.0;
    t_blk[16 * 128 + 0] = -1024.0;
    t_blk[16 * 128 + 2] = 1024.0;
    xh[16] = 16384.0;
    svh = @splat(0.0);
    svh[0] = -65504.0;
    const neg = simulate(t_blk, &svh, xh, 4, 0, 2, false, null, null);
    try t.expect(neg.full_rnd[0] > 2000.0);
    // Negative control: old heuristic gave ub < 1.0 and silently pruned a +2895 winner.
    try t.expect(neg.old_ub4[0] < 1.0 and neg.old_ub6[0] < 1.0);
    try expectCertified(&neg);
    try t.expect(neg.ub4[0] >= neg.full_rnd[0] and neg.ub6[0] >= neg.full_rnd[0]);
}

test "head screen bound: x aligned with residual error vectors e4 and e8 saturates Cauchy-Schwarz safely" {
    for ([_]usize{ 256, 512, 2048 }) |k| {
        const t_blk = try t.allocator.alloc(f32, k * 128);
        defer t.allocator.free(t_blk);
        const xh = try t.allocator.alloc(f32, k);
        defer t.allocator.free(xh);
        const e4_col0 = try t.allocator.alloc(f32, k);
        defer t.allocator.free(e4_col0);
        const e8_col0 = try t.allocator.alloc(f32, k);
        defer t.allocator.free(e8_col0);
        var state: u64 = 0x9E3779B97F4A7C15 ^ k;
        for (t_blk) |*v| v.* = tf_hs_round_f16(prngNext(&state) * 4.0);
        var svh: [128]f32 = undefined;
        for (&svh) |*v| v.* = tf_hs_round_f16(prngNext(&state) * 2.0);
        svh[0] = 1.5;
        @memset(xh, 1.0);
        _ = simulate(t_blk, &svh, xh, 4, 0, 2, false, e4_col0, e8_col0);

        // Align xh with +e4_col0, -e4_col0, +e8_col0, -e8_col0 (scaled into normal FP16 range).
        for ([_][]const f32{ e4_col0, e8_col0 }) |evec| {
            var max_abs: f32 = 0.0;
            for (evec) |v| max_abs = @max(max_abs, @abs(v));
            const scale: f32 = if (max_abs > 0.0) 16.0 / max_abs else 1.0;
            for ([_]f32{ scale, -scale }) |sgn_scale| {
                for (0..k) |i| xh[i] = tf_hs_round_f16(evec[i] * sgn_scale);
                for ([_]c_int{ 4, 8 }) |wk| {
                    for ([_]c_int{ 0, 1 }) |mode| {
                        for ([_]c_int{ 0, 1, 2 }) |y_kind| {
                            const r = simulate(t_blk, &svh, xh, wk, mode, y_kind, false, null, null);
                            try expectCertified(&r);
                        }
                    }
                }
            }
        }
    }
}

test "head screen bound: winner within 0-2 ULP of runner-up, exact ties and signed zero never prune" {
    const k: usize = 256;
    const t_blk = try t.allocator.alloc(f32, k * 128);
    defer t.allocator.free(t_blk);
    const xh = try t.allocator.alloc(f32, k);
    defer t.allocator.free(xh);
    var state: u64 = 0xA5A55A5A12345678;
    for (t_blk) |*v| v.* = tf_hs_round_f16(prngNext(&state) * 2.0);
    var svh: [128]f32 = undefined;
    for (&svh) |*v| v.* = tf_hs_round_f16(0.5 + @abs(prngNext(&state)));
    for (xh) |*v| v.* = tf_hs_round_f16(prngNext(&state) * 2.0);

    for ([_]c_int{ 0, 1, 2 }) |y_kind| {
        const r = simulate(t_blk, &svh, xh, 4, 1, y_kind, false, null, null);
        try expectCertified(&r);
        const col: usize = 7;
        const y_win = r.full_rnd[col];
        const bits: u32 = @bitCast(y_win);
        const step: u32 = if (y_kind == 2) 0x00010000 else if (y_kind == 1) 0x00002000 else 1;
        // Runner-up at exact tie (0 ULP), 1 ULP, and 2 ULP below: screen prune !(ub < best) must keep col.
        for ([_]u32{ 0, 1, 2 }) |ulps| {
            const runner: f32 = if (y_win >= 0.0)
                @bitCast(bits -| (ulps * step))
            else
                @bitCast(bits + (ulps * step));
            try t.expect(!(r.ub4[col] < runner));
            try t.expect(!(r.ub6[col] < runner));
        }
    }
    // Exact signed-zero tie: yhat = -0.0, xnorm = 0.0, enorm = 0.0 vs best = +0.0 and -0.0.
    for ([_]c_int{ 0, 1, 2 }) |y_kind| {
        const ub_nz = tf_hs_ub_safe(-0.0, 0.0, 0.0, y_kind);
        try t.expect(!(ub_nz < 0.0));
        try t.expect(!(ub_nz < -0.0));
        try t.expect(ub_nz >= 0.0);
    }
}

test "head screen bound: cancellation-heavy acc - 23.5*gsum and negative-score cancellation in ub_safe" {
    const k: usize = 512;
    const t_blk = try t.allocator.alloc(f32, k * 128);
    defer t.allocator.free(t_blk);
    const xh = try t.allocator.alloc(f32, k);
    defer t.allocator.free(xh);
    // Constant xh = 1024 with alternating weights makes acc ~= 23.5 * gsum (heavy subtraction cancellation).
    for (0..k) |i| {
        xh[i] = 1024.0;
        for (0..128) |c| {
            t_blk[i * 128 + c] = if (((i + c) & 1) == 0) 0.5 else -0.5;
        }
    }
    var svh: [128]f32 = @splat(1.0);
    for ([_]c_int{ 0, 1 }) |mode| {
        for ([_]c_int{ 0, 1, 2 }) |y_kind| {
            const r = simulate(t_blk, &svh, xh, 4, mode, y_kind, false, null, null);
            try expectCertified(&r);
        }
    }

    // Negative control on screen_ub_safe cancellation: (2^23 + 1)^2 = 2^46 + 2^24 + 1 rounds down by 1 in FP32.
    const xn_big: f32 = @bitCast(@as(u32, 0x4b000001));
    const en_big: f32 = @bitCast(@as(u32, 0x4b000001));
    const yhat_cancel = -(xn_big * en_big);
    // True sum is +1.0, yet old heuristic cancels to raw=0 and returns 1e-5 < 1.0.
    const old_ub = tf_hs_old_ub_safe(yhat_cancel, xn_big, en_big);
    try t.expect(old_ub < 1.0);
    for ([_]c_int{ 0, 1, 2 }) |y_kind| {
        const cert_ub = tf_hs_ub_safe(yhat_cancel, xn_big, en_big, y_kind);
        try t.expect(cert_ub >= 1.0);
    }
}

test "head screen bound: FTZ subnormal safety and non-finite fail-closed across y_kind" {
    // Tiny subnormal weights and subnormal FP16 xh with FTZ flushing enabled on every FP32 op.
    const k: usize = 256;
    const t_blk = try t.allocator.alloc(f32, k * 128);
    defer t.allocator.free(t_blk);
    const xh = try t.allocator.alloc(f32, k);
    defer t.allocator.free(xh);
    const min_f16_sub: f32 = 5.960464477539063e-8; // 2^-24
    for (0..k) |i| {
        xh[i] = min_f16_sub;
        for (0..128) |c| t_blk[i * 128 + c] = if ((c & 1) == 0) min_f16_sub else -min_f16_sub;
    }
    var svh: [128]f32 = @splat(min_f16_sub);
    for ([_]c_int{ 0, 1 }) |mode| {
        for ([_]c_int{ 0, 1, 2 }) |y_kind| {
            const r = simulate(t_blk, &svh, xh, 4, mode, y_kind, true, null, null);
            try expectCertified(&r);
        }
    }

    // Fail-closed non-finite and negative inputs must return +Inf (never NaN).
    const inf = std.math.inf(f32);
    const nan = std.math.nan(f32);
    try t.expectEqual(inf, tf_hs_xnorm_ub(nan, 16));
    try t.expectEqual(inf, tf_hs_xnorm_ub(inf, 16));
    try t.expectEqual(inf, tf_hs_xnorm_ub(-1.0, 16));

    var e4: f32 = 0.0;
    var e6: f32 = 0.0;
    tf_hs_enorm_bounds(0.0, 0.0, 0.0, 0.0, 0.0, inf, 16, &e4, &e6);
    try t.expectEqual(inf, e4);
    try t.expectEqual(inf, e6);
    tf_hs_enorm_bounds(0.0, 0.0, nan, 0.0, 0.0, 1.0, 16, &e4, &e6);
    try t.expectEqual(inf, e4);
    try t.expectEqual(inf, e6);

    for ([_]c_int{ 0, 1, 2 }) |y_kind| {
        try t.expectEqual(inf, tf_hs_ub_safe(nan, 1.0, 1.0, y_kind));
        try t.expectEqual(inf, tf_hs_ub_safe(-inf, 1.0, 1.0, y_kind));
        try t.expectEqual(inf, tf_hs_ub_safe(0.0, inf, 0.0, y_kind));
        try t.expectEqual(inf, tf_hs_ub_safe(0.0, 0.0, inf, y_kind));
        try t.expectEqual(inf, tf_hs_ub_safe(0.0, -1.0, 1.0, y_kind));
    }
    // FP16 overflow in screen_ub_safe yields +Inf (monotonic upper bound for FP16).
    try t.expectEqual(inf, tf_hs_ub_safe(65536.0, 0.0, 0.0, 1));
    try t.expectEqual(@as(f32, 65536.0), tf_hs_ub_safe(65536.0, 0.0, 0.0, 2));
}

test "head screen bound: FP16 input-denormal DAZ fails closed on subnormal xh" {
    const inf = std.math.inf(f32);
    const k: usize = 4096;
    const t_blk = try t.allocator.alloc(f32, k * 128);
    defer t.allocator.free(t_blk);
    const xh = try t.allocator.alloc(f32, k);
    defer t.allocator.free(xh);
    var state: u64 = 0xD1B54A32D192ED03;
    for (t_blk) |*v| v.* = tf_hs_round_f16(prngNext(&state) * 2.0);
    var svh: [128]f32 = @splat(1.0);
    @memset(xh, @as(f32, 0x1p-16));

    // All-subnormal row xh=2^-16 at K=4096 with FP16-DAZ in fdot2/WMMA vs exact cvt in gsum.
    for ([_]c_int{ 0, 1 }) |mode| {
        for ([_]c_int{ 0, 1, 2 }) |y_kind| {
            const r = simulateEx(t_blk, &svh, xh, 4, mode, y_kind, false, true, null, null);
            try expectCertified(&r);
            try t.expectEqual(inf, r.xnorm);
            var unguarded_pruned: usize = 0;
            for (0..128) |c| {
                try t.expectEqual(@as(f32, 0.0), r.full_rnd[c]);
                try t.expectEqual(inf, r.ub4[c]);
                try t.expectEqual(inf, r.ub6[c]);
                if (r.unguarded_ub4[c] < r.full_rnd[c]) unguarded_pruned += 1;
            }
            // Negative control: unguarded path prunes all 128/128 columns below full head's exact 0.
            try t.expectEqual(@as(usize, 128), unguarded_pruned);
        }
    }

    // Single nonzero FP16 subnormal anywhere in a normal row must also fail closed to +Inf.
    @memset(xh, 1.0);
    xh[k - 1] = 0x1p-24;
    const single = simulateEx(t_blk, &svh, xh, 4, 0, 2, false, true, null, null);
    try t.expectEqual(inf, single.xnorm);
    for (0..128) |c| {
        try t.expectEqual(inf, single.ub4[c]);
        try t.expectEqual(inf, single.ub6[c]);
    }

    // Exact boundary check on screen_accum_xnorm2: +/-0 and +/-2^-14 stay finite; subnormals yield +Inf.
    try t.expectEqual(@as(f32, 0.0), tf_hs_accum_xnorm2(0.0, 0.0, 0x0000));
    try t.expectEqual(@as(f32, 0.0), tf_hs_accum_xnorm2(0.0, -0.0, 0x8000));
    const min_norm: f32 = 0x1p-14;
    try t.expect(std.math.isFinite(tf_hs_accum_xnorm2(0.0, min_norm, tf_hs_f32_to_f16_bits(min_norm))));
    try t.expect(std.math.isFinite(tf_hs_accum_xnorm2(0.0, -min_norm, tf_hs_f32_to_f16_bits(-min_norm))));
    const max_sub: f32 = 0x1p-14 - 0x1p-24;
    try t.expectEqual(inf, tf_hs_accum_xnorm2(0.0, max_sub, tf_hs_f32_to_f16_bits(max_sub)));
    try t.expectEqual(inf, tf_hs_accum_xnorm2(0.0, -max_sub, tf_hs_f32_to_f16_bits(-max_sub)));
    try t.expectEqual(inf, tf_hs_accum_xnorm2(0.0, 0x1p-24, 0x0001));
    try t.expectEqual(inf, tf_hs_accum_xnorm2(0.0, -0x1p-24, 0x8001));
}

test "head screen bound: sqrt_up_from certifies 3-ULP-low sqrtf and FTZ subnormal inputs" {
    const inf = std.math.inf(f32);
    const nan = std.math.nan(f32);

    // Negative control: at a = 1 + 13*2^-23, 3 ULP below RN(sqrt(a)) broke the old (1 + 4u) factor.
    const a_neg: f32 = @bitCast(@as(u32, 0x3f80000d));
    const s_rn_neg: f32 = @sqrt(a_neg);
    const s_low_neg: f32 = @bitCast(@as(u32, @bitCast(s_rn_neg)) - 3);
    const exact_neg: f64 = @sqrt(@as(f64, a_neg));
    try t.expect(@as(f64, tf_hs_old_sqrt_up_from(s_low_neg, a_neg)) < exact_neg);
    try t.expect(@as(f64, tf_hs_sqrt_up_from(s_low_neg, a_neg)) >= exact_neg);

    // Sweep powers of two and boundary neighborhoods with 0..3 ULP-low s_hat (up to 3.5 ULP below exact sqrt).
    const bases = [_]f32{ 0x1p-126, 0x1p-64, 0x1p-2, 1.0, 2.0, 4.0, 0x1p+40, 0x1p+120 };
    const deltas = [_]i32{ -4, -2, -1, 0, 1, 2, 3, 6, 7, 13, 16 };
    for (bases) |base| {
        const bu: u32 = @bitCast(base);
        for (deltas) |d| {
            const au_i: i64 = @as(i64, bu) + d;
            if (au_i < 0x00800000 or au_i >= 0x7f800000) continue;
            const a: f32 = @bitCast(@as(u32, @intCast(au_i)));
            const exact: f64 = @sqrt(@as(f64, a));
            const s_rn: f32 = @sqrt(a);
            const su: u32 = @bitCast(s_rn);
            for ([_]u32{ 0, 1, 2, 3 }) |ulps| {
                const s_low: f32 = @bitCast(su - ulps);
                try t.expect(@as(f64, tf_hs_sqrt_up_from(s_low, a)) >= exact);
            }
        }
    }

    // Subnormal a < 2^-126 under FTZ/DAZ (sqrtf flushed to 0.0) must return 2^-63 >= sqrt(a).
    const subs = [_]u32{ 0x00000001, 0x00040000, 0x007fffff };
    for (subs) |su| {
        const a: f32 = @bitCast(su);
        const hi = tf_hs_sqrt_up_from(0.0, a);
        try t.expectEqual(@as(f32, 0x1p-63), hi);
        try t.expect(@as(f64, hi) >= @sqrt(@as(f64, a)));
    }

    // Fail-closed and exact-zero behavior.
    try t.expectEqual(@as(f32, 0.0), tf_hs_sqrt_up_from(0.0, 0.0));
    try t.expectEqual(@as(f32, 0.0), tf_hs_sqrt_up_from(0.0, -0.0));
    try t.expectEqual(inf, tf_hs_sqrt_up_from(1.0, -1.0));
    try t.expectEqual(inf, tf_hs_sqrt_up_from(1.0, nan));
    try t.expectEqual(inf, tf_hs_sqrt_up_from(1.0, inf));
    try t.expectEqual(inf, tf_hs_sqrt_up_from(nan, 1.0));
    try t.expectEqual(inf, tf_hs_sqrt_up_from(-1.0, 1.0));
    try t.expectEqual(inf, tf_hs_sqrt_up_from(inf, 1.0));
}
