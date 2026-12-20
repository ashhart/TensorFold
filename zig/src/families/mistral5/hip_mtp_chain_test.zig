//! Unit tests for chained MTP adaptive Stage-2 gates (Wave 29C / 39C / 43A / 45B d5 M=6).
const std = @import("std");
const chain = @import("hip_mtp_chain.zig");
const hip_graph = @import("hip_graph.zig");
const ops_w15 = @import("hip_ops_w15.zig");
const ops_w17 = @import("hip_ops_w17.zig");
const ops_w20 = @import("hip_ops_w20.zig");
const types = @import("hip_types.zig");

test "hip_mtp_chain: Wave 43A strict net-gain Stage-2 gate and 8-cat Monte Carlo break-even" {
    try std.testing.expectEqual(@as(usize, 7), chain.effectiveMtpDepth(7, false, 7));
    try std.testing.expectEqual(@as(usize, 6), chain.effectiveMtpDepth(7, true, 6));
    try std.testing.expect(chain.shouldUseDynamicVerify(true, 7, 0.80));
    try std.testing.expect(chain.shouldUseDynamicVerify(true, 5, 0.65));
    try std.testing.expect(!chain.shouldUseDynamicVerify(true, 3, 0.80));
    try std.testing.expect(!chain.shouldUseDynamicVerify(false, 7, 0.80));
    try std.testing.expectEqual(@as(usize, 3), chain.stage1Depth(7));
    try std.testing.expectEqual(@as(usize, 3), chain.stage1Depth(5));
    try std.testing.expectEqual(@as(usize, 2), chain.stage1Depth(2));

    // 1) Linear Simpson collision-entropy estimator: prose<<0.80, normal code<0.80, C2>=0.88 crosses 0.80 gate.
    const a_prose = chain.stochasticAcceptProb(&.{ 0.55, 0.25, 0.12, 0.08 }, 0.7);
    const a_normal = chain.stochasticAcceptProb(&.{ 0.85, 0.10, 0.05 }, 0.7);
    const a_sharp = chain.stochasticAcceptProb(&.{ 0.94, 0.04, 0.02 }, 0.7);
    const a_boiler = chain.stochasticAcceptProb(&.{ 0.98, 0.02 }, 0.7);
    try std.testing.expect(a_prose < 0.68 and a_prose * a_prose * a_prose < 0.30);
    try std.testing.expect(a_normal * a_normal * a_normal < 0.70);
    try std.testing.expect(a_sharp > 0.928 and a_sharp * a_sharp * a_sharp >= 0.80);
    try std.testing.expect(a_boiler > 0.97 and a_boiler * a_boiler * a_boiler >= 0.90);

    // 2) Full Stage-1 (min_d=3, never d=2), strict Stage-2 entry + per-step floor, decaying Stage-2 continuation.
    const thresh: f32 = 0.80;
    const cases = [_]struct { p: [7]f32, want_d: usize, want_s2: bool }{
        .{ .p = .{ 0.45, 0.45, 0.45, 0.95, 0.95, 0.95, 0.95 }, .want_d = 3, .want_s2 = false },
        .{ .p = .{ 0.84, 0.84, 0.84, 0.84, 0.84, 0.84, 0.84 }, .want_d = 3, .want_s2 = false },
        .{ .p = .{ 0.99, 0.99, 0.82, 0.60, 0.60, 0.60, 0.60 }, .want_d = 3, .want_s2 = false },
        .{ .p = .{ 0.94, 0.94, 0.94, 0.94, 0.94, 0.94, 0.94 }, .want_d = 7, .want_s2 = true },
        .{ .p = .{ 0.97, 0.97, 0.97, 0.97, 0.62, 0.60, 0.60 }, .want_d = 5, .want_s2 = true },
    };
    for (cases) |sc| {
        var cum: f32 = 1.0; var s1m: f32 = 1.0; var act_d: usize = 0; var stopped = false;
        for (0..7) |di| {
            if (stopped) break;
            cum *= sc.p[di];
            if (di < 3) s1m = @min(s1m, sc.p[di]);
            act_d = di + 1;
            if (chain.shouldEarlyExitStep(di, 3, thresh, thresh, sc.p[di], cum, s1m)) stopped = true;
        }
        try std.testing.expectEqual(sc.want_d, act_d);
        try std.testing.expectEqual(sc.want_s2, act_d > 3);
    }

    // 3) Monte Carlo 8-cat BetterBench break-even: 0% Stage-2 on prose & net +tok/s gain vs fixed d3 and old t=0.40.
    const Cat = struct { lo: f32, hi: f32, sharp: f32 };
    const cats = [_]Cat{
        .{ .lo = 0.55, .hi = 0.72, .sharp = 0.00 }, .{ .lo = 0.58, .hi = 0.76, .sharp = 0.02 },
        .{ .lo = 0.62, .hi = 0.80, .sharp = 0.05 }, .{ .lo = 0.65, .hi = 0.82, .sharp = 0.15 },
        .{ .lo = 0.70, .hi = 0.85, .sharp = 0.35 }, .{ .lo = 0.72, .hi = 0.86, .sharp = 0.45 },
        .{ .lo = 0.74, .hi = 0.88, .sharp = 0.55 }, .{ .lo = 0.72, .hi = 0.86, .sharp = 0.40 },
    };
    var prng = std.Random.DefaultPrng.init(0x43a5_b007);
    const rgen = prng.random();
    var d3_tok: f64 = 0; var d3_ms: f64 = 0; var old_tok: f64 = 0; var old_ms: f64 = 0;
    var new_tok: f64 = 0; var new_ms: f64 = 0; var prose_s2: usize = 0;
    for (cats, 0..) |cat, ci| {
        for (0..400) |_| {
            const is_sh = rgen.float(f32) < cat.sharp;
            var ps: [7]f32 = undefined;
            for (0..7) |di| ps[di] = if (is_sh) 0.935 + 0.055 * rgen.float(f32) else cat.lo + (cat.hi - cat.lo) * rgen.float(f32);
            var a3: f64 = 1.0; var sv: f64 = 1.0;
            for (0..3) |di| { sv *= ps[di]; a3 += sv; }
            d3_tok += a3; d3_ms += 11.6;
            var od: usize = 0; var oc: f32 = 1.0;
            for (0..7) |di| { oc *= ps[di]; od = di + 1; if (od >= 2 and oc < 0.40) break; }
            var ot: f64 = 1.0; sv = 1.0;
            for (0..od) |di| { sv *= ps[di]; ot += sv; }
            old_tok += ot; old_ms += if (od <= 3) 11.6 else (14.6 + 0.65 * @as(f64, @floatFromInt(od - 3)));
            var nd: usize = 0; var nc: f32 = 1.0; var nm: f32 = 1.0;
            for (0..7) |di| {
                nc *= ps[di]; if (di < 3) nm = @min(nm, ps[di]); nd = di + 1;
                if (chain.shouldEarlyExitStep(di, 3, 0.80, 0.80, ps[di], nc, nm)) break;
            }
            if (ci == 0 and nd > 3) prose_s2 += 1;
            var nt: f64 = 1.0; sv = 1.0;
            for (0..nd) |di| { sv *= ps[di]; nt += sv; }
            new_tok += nt; new_ms += if (nd <= 3) 11.6 else (14.6 + 0.65 * @as(f64, @floatFromInt(nd - 3)));
        }
    }
    try std.testing.expectEqual(@as(usize, 0), prose_s2);
    try std.testing.expect(new_tok * 1000.0 / new_ms > d3_tok * 1000.0 / d3_ms + 12.0);
    try std.testing.expect(new_tok * 1000.0 / new_ms > old_tok * 1000.0 / old_ms + 15.0);
    const sharp = [_]f32{ 10.0, 8.6, 7.0 };
    try std.testing.expect(chain.tempScaledTopProb(&sharp, 0, 0.7) > chain.tempScaledTopProb(&sharp, 0, 0.0) + 0.06 and chain.tempScaledTopProb(&sharp, 1, 0.7) < 0.15);
}

test "hip_mtp_chain: Wave 45B d5 (M=6) depth-aware defaults, explicit overrides, and fused Stage-2 break-even" {
    // 1) Depth-aware defaults: d5 uses 0.65/0.68, d7 preserves 0.78/0.80, explicit user overrides always win.
    try std.testing.expectApproxEqAbs(@as(f32, 0.65), chain.effectiveStage2Thresh(5, 0.78, false, false), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.68), chain.effectiveStage2Thresh(5, 0.80, false, true), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.65), chain.effectiveStage2Thresh(4, 0.78, false, false), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.78), chain.effectiveStage2Thresh(7, 0.78, false, false), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.80), chain.effectiveStage2Thresh(7, 0.80, false, true), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.55), chain.effectiveStage2Thresh(5, 0.55, true, false), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.72), chain.effectiveStage2Thresh(5, 0.72, true, true), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), chain.effectiveStage2Thresh(5, 0.0, false, false), 1e-6);

    // 2) Fused d5 Stage-2 (M=6, ~14.3 ms vs 11.45 ms) beats fixed d3 on code/edit/json/math with 0% prose triggers.
    const Cat = struct { lo: f32, hi: f32, med_hi: f32 };
    const cats = [_]Cat{
        .{ .lo = 0.55, .hi = 0.72, .med_hi = 0.00 }, // prose
        .{ .lo = 0.65, .hi = 0.82, .med_hi = 0.35 }, // code
        .{ .lo = 0.68, .hi = 0.84, .med_hi = 0.45 }, // file_edit
        .{ .lo = 0.72, .hi = 0.86, .med_hi = 0.60 }, // json/math
    };
    var prng = std.Random.DefaultPrng.init(0x45b_d506);
    const rgen = prng.random();
    var d3_tok: f64 = 0; var d3_ms: f64 = 0; var d5_tok: f64 = 0; var d5_ms: f64 = 0; var prose_s2: usize = 0;
    const t5 = chain.effectiveStage2Thresh(5, 0.78, false, false);
    for (cats, 0..) |cat, ci| {
        for (0..400) |_| {
            const is_hi = rgen.float(f32) < cat.med_hi;
            var ps: [5]f32 = undefined;
            for (0..5) |di| ps[di] = if (is_hi) 0.88 + 0.10 * rgen.float(f32) else cat.lo + (cat.hi - cat.lo) * rgen.float(f32);
            var a3: f64 = 1.0; var sv: f64 = 1.0;
            for (0..3) |di| { sv *= ps[di]; a3 += sv; }
            d3_tok += a3; d3_ms += 11.45;
            var cum: f32 = 1.0; var s1m: f32 = 1.0;
            for (0..3) |di| { cum *= ps[di]; s1m = @min(s1m, ps[di]); }
            const enter_s2 = !chain.shouldEarlyExitStep(2, 3, t5, t5, ps[2], cum, s1m);
            if (ci == 0 and enter_s2) prose_s2 += 1;
            const nd: usize = if (enter_s2) 5 else 3;
            var a5: f64 = 1.0; sv = 1.0;
            for (0..nd) |di| { sv *= ps[di]; a5 += sv; }
            d5_tok += a5; d5_ms += if (enter_s2) 14.30 else 11.45;
        }
    }
    try std.testing.expectEqual(@as(usize, 0), prose_s2);
    try std.testing.expect(d5_tok * 1000.0 / d5_ms > d3_tok * 1000.0 / d3_ms + 8.0);
}

test "hip_mtp_chain: Wave 29C/39C/43A early-exit skip transitions, defaults, and zero-SDMA graph eligibility" {
    const cases = [_]struct { max_d: usize, stop_step: usize, temp: f32, base_thresh: f32 }{
        .{ .max_d = 7, .stop_step = 0, .temp = 0.0, .base_thresh = 0.50 }, .{ .max_d = 7, .stop_step = 2, .temp = 0.0, .base_thresh = 0.50 },
        .{ .max_d = 6, .stop_step = 1, .temp = 0.72, .base_thresh = 0.72 }, .{ .max_d = 6, .stop_step = 3, .temp = 0.72, .base_thresh = 0.72 },
    };
    for (cases) |c| {
        var d_rows: i32 = 2; var d_dr: i32 = 0; var d_sk: i32 = 0; var d_pos: i32 = 64;
        var act_s: usize = 0; var sk_s: usize = 0;
        for (0..c.max_d) |step| {
            if (step > 0 and d_sk != 0) { try std.testing.expectEqual(@as(i32, -1), d_pos); sk_s += 1; continue; }
            act_s += 1;
            const eff_t = chain.effectiveStochEarlyExitThresh(c.base_thresh, step, c.temp);
            const p_step: f32 = if (step == c.stop_step) eff_t - 0.05 else eff_t + 0.10;
            d_dr = @intCast(step + 1); d_rows = @intCast(step + 2);
            if (p_step < eff_t and step + 1 < c.max_d) { d_sk = 1; d_pos = -1; } else d_pos += 1;
        }
        try std.testing.expectEqual(c.stop_step + 1, act_s);
        try std.testing.expectEqual(c.max_d - (c.stop_step + 1), sk_s);
        try std.testing.expectEqual(@as(i32, @intCast(c.stop_step + 2)), @min(@as(i32, @intCast(c.max_d + 1)), @max(@as(i32, 1), d_rows)));
        try std.testing.expectEqual(@as(i32, 1), d_sk);
    }
    try std.testing.expectEqual(@as(i32, 8), ops_w15.pickI8M8Sk(512 / 16, 3072 / 32, 8, true, true));
    try std.testing.expectEqual(@as(i32, 4), ops_w15.pickI8M8Sk(1024 / 16, 3072 / 32, 8, true, true));
    try std.testing.expectEqual(@as(i32, 2), ops_w20.pickI8M8AddSk(1536 / 16, 512 / 32, 8, true, true));
    try std.testing.expectEqual(@as(i32, 16), ops_w17.dsaSplitKvCount(4));
    try std.testing.expectEqual(@as(i32, 8), ops_w17.mqaSplitKvCount(4));
    const pol: types.HipPolicy = .{};
    try std.testing.expectEqual(@as(u8, 4), pol.mtp_head_bits);
    try std.testing.expectApproxEqAbs(@as(f32, 0.78), pol.mtp_conf_thresh, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.80), pol.mtp_stoch_thresh, 1e-6);
    try std.testing.expectEqual(@as(usize, 0), hip_graph.graphModeIdx(false, false));
    try std.testing.expectEqual(@as(usize, 3), hip_graph.graphModeIdx(true, true));
    var fake_host: [640 * 1024]u8 = undefined;
    const FakeK = struct { w17: struct { w32_copy_sys_to_vram: ?*anyopaque = @ptrFromInt(0x1000), w32_copy_vram_to_sys: ?*anyopaque = @ptrFromInt(0x1008) } = .{} };
    const FakeRk = struct { k: FakeK = .{}, batch_meta_host: struct { host: []u8, dev: u64 } };
    var fake_ranks = [_]FakeRk{.{ .batch_meta_host = .{ .host = &fake_host, .dev = 0x2000 } }};
    const fake_eng = .{ .ranks = fake_ranks[0..] };
    try std.testing.expect(chain.canUseSingleFusedGraph(&fake_eng, 0, 3, false) and !chain.canUseSingleFusedGraph(&fake_eng, 0, 4, false));
    try std.testing.expect(chain.canEmbedDraftCtrlPre(&fake_eng) and chain.canEmbedDraftCtrlOut(&fake_eng, true));
    try std.testing.expect(hip_graph.canEmbedVerifyMeta(&fake_eng));
}
