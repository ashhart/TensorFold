//! Host unit tests for TP=2 sequence-parallel HC sublayers (`XPU_TP_SP_HC=1`).
const std = @import("std");
const tp_mod = @import("xpu_tp");
const ld = @import("xpu_load.zig");
const sphc = @import("xpu_tp_sphc.zig");
const core = @import("core");

fn toBf(x: f32) u16 {
    return core.bf16_round.bits(x);
}

fn bf(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

fn rbf(x: f32) f32 {
    return bf(toBf(x));
}

fn rankSum(mine: f32, peer: f32, rank: usize) f32 {
    return if (rank == 0) mine + peer else peer + mine;
}

test "xpu tp sp_hc: spSlice and rsPlan partition even and odd row counts cleanly" {
    const t = std.testing;
    for ([_]usize{ 2, 64, 65, 127, 2048, 8192 }) |rows| {
        const s0 = tp_mod.spSlice(rows, 0);
        const s1 = tp_mod.spSlice(rows, 1);
        try t.expectEqual(@as(usize, 0), s0.row0);
        try t.expectEqual(s0.n, s1.row0);
        try t.expectEqual(rows, s0.n + s1.n);
        try t.expect(s0.n == s1.n or s0.n == s1.n + 1);
        try t.expect(s1.n >= 1);

        const dims: usize = 2048;
        const pl = tp_mod.rsPlan(rows, dims);
        try t.expectEqual(@as(usize, 0), pl.mine_at[0]);
        try t.expectEqual(s1.row0 * dims, pl.mine_at[1]);
        try t.expectEqual(s1.row0 * dims, pl.src_at[0]);
        try t.expectEqual(@as(usize, 0), pl.src_at[1]);
        try t.expectEqual(s1.n * dims, pl.push_n[0]);
        try t.expectEqual(s0.n * dims, pl.push_n[1]);
        try t.expectEqual(rows * dims, pl.push_n[0] + pl.push_n[1]);
    }
}

test "xpu tp sp_hc: eligibleArgs guard matrix refuses every disqualifying condition" {
    const t = std.testing;
    const base: sphc.Conds = .{
        .enabled = true,
        .tp = 2,
        .rows = 64,
        .save_prompt_streams = false,
        .logits_all = false,
        .paired_partials = false,
        .reduces_attention = true,
        .kernels = true,
        .fits = true,
    };
    try t.expect(sphc.eligibleArgs(base));

    var c = base;
    c.enabled = false;
    try t.expect(!sphc.eligibleArgs(c));
    c = base;
    c.tp = 1;
    try t.expect(!sphc.eligibleArgs(c));
    c = base;
    c.tp = 4;
    try t.expect(!sphc.eligibleArgs(c));
    c = base;
    c.rows = 63;
    try t.expect(!sphc.eligibleArgs(c));
    c = base;
    c.save_prompt_streams = true;
    try t.expect(!sphc.eligibleArgs(c));
    c = base;
    c.logits_all = true;
    try t.expect(!sphc.eligibleArgs(c));
    c = base;
    c.paired_partials = true;
    try t.expect(!sphc.eligibleArgs(c));
    c = base;
    c.reduces_attention = false;
    try t.expect(!sphc.eligibleArgs(c));
    c = base;
    c.kernels = false;
    try t.expect(!sphc.eligibleArgs(c));
    c = base;
    c.fits = false;
    try t.expect(!sphc.eligibleArgs(c));
}

test "xpu tp sp_hc: uncompressed peer allocations stay off on default path and non-eligible shapes" {
    const t = std.testing;
    const s35_tp1 = try ld.TpShape.forModel(ld.geometry.qwen4_q4g32, 1);
    const s35_tp2 = try ld.TpShape.forModel(ld.geometry.qwen4_q4g32, 2);
    const s35_tp4 = try ld.TpShape.forModel(ld.geometry.qwen4_q4g32, 4);
    const sfp8_tp2 = try ld.TpShape.forModel(ld.geometry.qwen4_fp8, 2);
    var tfq_m = ld.geometry.qwen4_fp8;
    tfq_m.format = .tfq;
    const stfq_tp2 = try ld.TpShape.forModel(tfq_m, 2);

    // Default XPU_TP_SP_HC=0 never allocates uncompressed peer ring or mixed buffers.
    try t.expect(!sphc.needsPeerUncompressed(false, 1, s35_tp1));
    try t.expect(!sphc.needsPeerUncompressed(false, 2, s35_tp2));
    try t.expect(!sphc.needsPeerUncompressed(false, 4, s35_tp4));
    try t.expect(!sphc.needsPeerUncompressed(false, 2, sfp8_tp2));

    // Only eligible TP=2 unpaired non-TFQ runs enable uncompressed peer buffers under XPU_TP_SP_HC=1.
    try t.expect(!sphc.needsPeerUncompressed(true, 1, s35_tp1));
    try t.expect(sphc.needsPeerUncompressed(true, 2, s35_tp2));
    try t.expect(!sphc.needsPeerUncompressed(true, 4, s35_tp4));
    try t.expect(!sphc.needsPeerUncompressed(true, 2, sfp8_tp2)); // pairedPartials
    try t.expect(!sphc.needsPeerUncompressed(true, 2, stfq_tp2));

    // spFits also refuses ring buffers that were not allocated uncompressed.
    var comm_default: tp_mod.TpComm = .{ .tp = 2, .max_bytes = 64 * 2560 * 4, .rs_cap = 32 * 2560 * 4, .peer_uncompressed = false };
    try t.expect(!comm_default.spFits(64, 2560));
    comm_default.peer_uncompressed = true;
    try t.expect(comm_default.spFits(64, 2560));
}

// Host-side reference check only (does not execute GPU kernels; kernel bit-exactness requires TP=2 device parity).
test "xpu tp sp_hc: host-side reference check for rank0 + rank1 RS writeback and RMSNorm order" {
    const t = std.testing;
    const D: usize = 256;
    const eps: f32 = 1e-6;
    var prng = std.Random.DefaultPrng.init(0x91e7_a402_5c8b_33d1);
    const rng = prng.random();

    var p0: [D]f32 = undefined;
    var p1: [D]f32 = undefined;
    var scale: [4][D]f32 = undefined;
    var inj: [4]u16 = undefined;
    var h_init: [4][D]u16 = undefined;
    for (0..D) |d| {
        p0[d] = (rng.float(f32) * 2.0 - 1.0) * 1.5;
        p1[d] = (rng.float(f32) * 2.0 - 1.0) * 1.5;
    }
    for (0..4) |s| {
        inj[s] = toBf(0.15 + rng.float(f32) * 0.7);
        for (0..D) |d| {
            scale[s][d] = 0.5 + rng.float(f32);
            h_init[s][d] = toBf((rng.float(f32) * 2.0 - 1.0) * 2.0);
        }
    }

    // Reference: tp2_allreduce_f32 (`p0 + p1`) followed by `fn_hc_writeback_norm` and `fn_hc_writeback_only`.
    var ar: [D]f32 = undefined;
    for (0..D) |d| ar[d] = p0[d] + p1[d];

    for ([_]usize{ 0, 1 }) |rk| {
        for (0..4) |s| {
            var h_ref = h_init[s];
            var h_sp = h_init[s];
            var ss_ref: f32 = 0;
            var ss_sp: f32 = 0;
            var hv_ref: [D]f32 = undefined;
            var hv_sp: [D]f32 = undefined;
            const iv = bf(inj[s]);
            for (0..D) |d| {
                const mine = if (rk == 0) p0[d] else p1[d];
                const peer = if (rk == 0) p1[d] else p0[d];
                const br_ref = rbf(ar[d]);
                const br_sp = rbf(rankSum(mine, peer, rk));
                const v_ref = rbf(@mulAdd(f32, br_ref, iv, bf(h_ref[d])));
                const v_sp = rbf(@mulAdd(f32, br_sp, iv, bf(h_sp[d])));
                h_ref[d] = toBf(v_ref);
                h_sp[d] = toBf(v_sp);
                hv_ref[d] = v_ref;
                hv_sp[d] = v_sp;
                ss_ref = @mulAdd(f32, v_ref, v_ref, ss_ref);
                ss_sp = @mulAdd(f32, v_sp, v_sp, ss_sp);
                try t.expectEqual(h_ref[d], h_sp[d]);
            }
            const ri_ref = 1.0 / @sqrt(ss_ref / @as(f32, D) + eps);
            const ri_sp = 1.0 / @sqrt(ss_sp / @as(f32, D) + eps);
            for (0..D) |d| {
                const n_ref = toBf((hv_ref[d] * ri_ref) * scale[s][d]);
                const n_sp = toBf((hv_sp[d] * ri_sp) * scale[s][d]);
                try t.expectEqual(n_ref, n_sp);
            }
        }
    }
}

// Host-side reference check only (does not execute GPU kernels; kernel bit-exactness requires TP=2 device parity).
test "xpu tp sp_hc: host-side reference check for stream mean formula" {
    const t = std.testing;
    var prng = std.Random.DefaultPrng.init(0x1f0b_7729_d3a4_6e11);
    const rng = prng.random();
    for (0..128) |_| {
        var h: [4]u16 = undefined;
        for (&h) |*v| v.* = toBf((rng.float(f32) * 2.0 - 1.0) * 4.0);
        const s_mean = ((bf(h[0]) + bf(h[1])) + bf(h[2])) + bf(h[3]);
        const got = toBf(0.25 * s_mean);
        const ref = toBf((((bf(h[0]) + bf(h[1])) + bf(h[2])) + bf(h[3])) * 0.25);
        try t.expectEqual(ref, got);
    }
}
