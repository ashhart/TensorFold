//! Host unit tests for TP=2 P2P spin AllReduce (XPU_TP_SPIN=1) and fused HC writeback + RMSNorm (XPU_TP_HC_FUSE=1).
const std = @import("std");
const tp_mod = @import("xpu_tp");
const eng = @import("xpu_engine.zig");
const fwd = @import("xpu_forward.zig");
const tp_hc = @import("xpu_tp_hc_fuse.zig");

fn bf2f(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

fn f2bf(f: f32) u16 {
    const bits: u32 = @bitCast(f);
    if ((bits & 0x7FFF_FFFF) > 0x7F80_0000) return @truncate((bits >> 16) | 0x0040);
    const lsb: u32 = (bits >> 16) & 1;
    const rounded = bits +% (0x7FFF + lsb);
    return @truncate(rounded >> 16);
}

fn rbf(f: f32) f32 {
    return bf2f(f2bf(f));
}

fn wgSum256(vals: [256]f32) f32 {
    var red: [16]f32 = undefined;
    for (0..16) |sg| {
        var s: f32 = 0.0;
        for (0..16) |lane| s += vals[sg * 16 + lane];
        red[sg] = s;
    }
    var tot: f32 = 0.0;
    for (0..16) |i| tot += red[i];
    return tot;
}

/// Reference: tp2_allreduce_f32 followed by fn_hc_writeback_norm (flashnext.cl strided d = c * 256 + lid).
fn refAllReduceThenHcNorm(
    gpa: std.mem.Allocator,
    send0: []const f32,
    send1: []const f32,
    rank: usize,
    h: []u16,
    inj: []const u16,
    scale: []const f32,
    norm: []u16,
    eps: f32,
    rows: usize,
    D: usize,
) !void {
    const br = try gpa.alloc(f32, rows * D);
    defer gpa.free(br);
    for (0..rows * D) |i| {
        const mine = if (rank == 0) send0[i] else send1[i];
        const peer = if (rank == 0) send1[i] else send0[i];
        br[i] = tp_mod.spinSum(rank, mine, peer);
    }
    const nchunks = D / 256;
    for (0..rows) |r| {
        for (0..4) |s| {
            const h_base = (r * 4 + s) * D;
            const s_base = s * D;
            const b_base = r * D;
            const inj_v = bf2f(inj[r * 4 + s]);
            var ss_threads: [256]f32 = undefined;
            var hv_buf = try gpa.alloc(f32, D);
            defer gpa.free(hv_buf);
            for (0..256) |lid| {
                var ss: f32 = 0.0;
                for (0..nchunks) |c| {
                    const d = c * 256 + lid;
                    const branch = rbf(br[b_base + d]);
                    const v = rbf(@mulAdd(f32, branch, inj_v, bf2f(h[h_base + d])));
                    h[h_base + d] = f2bf(v);
                    hv_buf[d] = v;
                    ss = @mulAdd(f32, v, v, ss);
                }
                ss_threads[lid] = ss;
            }
            const tot = wgSum256(ss_threads);
            const rinv: f32 = 1.0 / @sqrt(tot / @as(f32, @floatFromInt(D)) + eps);
            for (0..256) |lid| {
                for (0..nchunks) |c| {
                    const d = c * 256 + lid;
                    norm[h_base + d] = f2bf((hv_buf[d] * rinv) * scale[s_base + d]);
                }
            }
        }
    }
}

/// Host mirror of tp2_allreduce_hc_norm_spin in zig/kernels/xpu/tp.cl.
fn fusedAllReduceHcNorm(
    gpa: std.mem.Allocator,
    send0: []const f32,
    send1: []const f32,
    rank: usize,
    h: []u16,
    inj: []const u16,
    scale: []const f32,
    norm: []u16,
    eps: f32,
    rows: usize,
    D: usize,
) !void {
    const nchunks = D / 256;
    const slot_f32 = tp_mod.SPIN_MAX_F32;
    const recv0 = try gpa.alloc(f32, 2 * slot_f32);
    defer gpa.free(recv0);
    const recv1 = try gpa.alloc(f32, 2 * slot_f32);
    defer gpa.free(recv1);
    @memset(recv0, 0.0);
    @memset(recv1, 0.0);

    var epochs0: [tp_mod.SPIN_MAX_ROWS]u32 = @splat(0);
    var epochs1: [tp_mod.SPIN_MAX_ROWS]u32 = @splat(0);
    var flags0: [tp_mod.SPIN_MAX_ROWS]u32 = @splat(0);
    var flags1: [tp_mod.SPIN_MAX_ROWS]u32 = @splat(0);

    for (0..rows) |r| {
        const ep0 = epochs0[r] +% 1;
        const ep1 = epochs1[r] +% 1;
        const off0 = @as(usize, tp_mod.spinSlot(ep0)) * slot_f32 + r * D;
        const off1 = @as(usize, tp_mod.spinSlot(ep1)) * slot_f32 + r * D;
        for (0..256) |lid| {
            for (0..nchunks) |c| {
                const d = c * 256 + lid;
                recv1[off0 + d] = send0[r * D + d];
                recv0[off1 + d] = send1[r * D + d];
            }
        }
        flags1[r] = ep0;
        flags0[r] = ep1;
        try std.testing.expect(tp_mod.spinArrived(flags0[r], ep0));
        try std.testing.expect(tp_mod.spinArrived(flags1[r], ep1));

        const local_send = if (rank == 0) send0 else send1;
        const local_recv = if (rank == 0) recv0 else recv1;
        const local_off = if (rank == 0) off0 else off1;

        var b = try gpa.alloc(f32, D);
        defer gpa.free(b);
        for (0..256) |lid| {
            for (0..nchunks) |c| {
                const d = c * 256 + lid;
                const mine = local_send[r * D + d];
                const peer = local_recv[local_off + d];
                b[d] = rbf(tp_mod.spinSum(rank, mine, peer));
            }
        }
        for (0..4) |s| {
            const h_base = (r * 4 + s) * D;
            const s_base = s * D;
            const inj_v = bf2f(inj[r * 4 + s]);
            var ss_threads: [256]f32 = undefined;
            var hv = try gpa.alloc(f32, D);
            defer gpa.free(hv);
            for (0..256) |lid| {
                var ss: f32 = 0.0;
                for (0..nchunks) |c| {
                    const d = c * 256 + lid;
                    const v = rbf(@mulAdd(f32, b[d], inj_v, bf2f(h[h_base + d])));
                    h[h_base + d] = f2bf(v);
                    hv[d] = v;
                    ss = @mulAdd(f32, v, v, ss);
                }
                ss_threads[lid] = ss;
            }
            const tot = wgSum256(ss_threads);
            const rinv: f32 = 1.0 / @sqrt(tot / @as(f32, @floatFromInt(D)) + eps);
            for (0..256) |lid| {
                for (0..nchunks) |c| {
                    const d = c * 256 + lid;
                    norm[h_base + d] = f2bf((hv[d] * rinv) * scale[s_base + d]);
                }
            }
        }
        epochs0[r] = ep0;
        epochs1[r] = ep1;
    }
}

test "tp spin: eligibility, wrap-around epoch arithmetic, and rank-ordered sum" {
    try std.testing.expect(tp_mod.spinEligible(true, 2, 2048));
    try std.testing.expect(tp_mod.spinEligible(true, 2, tp_mod.SPIN_MAX_F32));
    try std.testing.expect(!tp_mod.spinEligible(false, 2, 2048));
    try std.testing.expect(!tp_mod.spinEligible(true, 1, 2048));
    try std.testing.expect(!tp_mod.spinEligible(true, 4, 2048));
    try std.testing.expect(!tp_mod.spinEligible(true, 2, 0));
    try std.testing.expect(!tp_mod.spinEligible(true, 2, tp_mod.SPIN_MAX_F32 + 4));
    try std.testing.expect(!tp_mod.spinEligible(true, 2, 2046));

    // Wrap-around across u32 max
    try std.testing.expect(!tp_mod.spinArrived(0xFFFF_FFFF, 0));
    try std.testing.expect(tp_mod.spinArrived(0, 0));
    try std.testing.expect(tp_mod.spinArrived(1, 0));
    try std.testing.expect(tp_mod.spinArrived(0, 0xFFFF_FFFF));
    try std.testing.expectEqual(@as(u32, 0), tp_mod.spinSlot(0));
    try std.testing.expectEqual(@as(u32, 1), tp_mod.spinSlot(1));

    // Rank 0 and rank 1 produce bit-identical sums (rank0 + rank1)
    const a: f32 = 1.0e7;
    const b: f32 = -1.0e7 + 0.125;
    try std.testing.expectEqual(
        @as(u32, @bitCast(tp_mod.spinSum(0, a, b))),
        @as(u32, @bitCast(tp_mod.spinSum(1, b, a))),
    );
}

test "tp hc fuse: eligibility and cache-line-isolated per-row flag layout" {
    try std.testing.expect(tp_mod.spinHcNormEligibleArgs(true, 2, 1, 2048));
    try std.testing.expect(tp_mod.spinHcNormEligibleArgs(true, 2, 8, 2048));
    try std.testing.expect(tp_mod.spinHcNormEligibleArgs(true, 2, 48, 2048));
    try std.testing.expect(tp_mod.spinHcNormEligibleArgs(true, 2, 48, 2560));
    try std.testing.expect(!tp_mod.spinHcNormEligibleArgs(false, 2, 8, 2048));
    try std.testing.expect(!tp_mod.spinHcNormEligibleArgs(true, 1, 8, 2048));
    try std.testing.expect(!tp_mod.spinHcNormEligibleArgs(true, 4, 8, 2048));
    try std.testing.expect(!tp_mod.spinHcNormEligibleArgs(true, 2, 0, 2048));
    try std.testing.expect(!tp_mod.spinHcNormEligibleArgs(true, 2, 49, 2048));
    try std.testing.expect(!tp_mod.spinHcNormEligibleArgs(true, 2, 8, 1024));

    try std.testing.expectEqual(@as(usize, 64), tp_mod.SPIN_ROW_FLAG_BASE);
    try std.testing.expectEqual(@as(usize, 64 + 48 * 16), tp_mod.SPIN_ROW_EPOCH_BASE);
    try std.testing.expectEqual(@as(usize, 64 + 48 * 32), tp_mod.SPIN_FLAG_WORDS);
    try std.testing.expectEqual(@as(usize, 1600), tp_mod.SPIN_FLAG_WORDS);

    // Default options stay off; symbols remain linked.
    const opts: eng.Options = .{};
    try std.testing.expect(!opts.tp_spin);
    try std.testing.expect(!opts.tp_hc_fuse);
    _ = &tp_mod.TpComm.enableSpin;
    _ = &tp_mod.TpComm.allReduceHcNormSpin;
    _ = &fwd.Runner.loadTpSpin;
    _ = &fwd.Runner.loadTpHcFuse;
    _ = &tp_hc.eligible;
}

test "tp hc fuse: bit-exact parity vs tp2_allreduce_f32 + fn_hc_writeback_norm for D=2048 and D=2560" {
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0xC0DEC0DE);
    const rng = prng.random();
    const eps: f32 = 1.0e-6;

    for ([_]usize{ 2048, 2560 }) |D| {
        for ([_]usize{ 2, 8, 16 }) |rows| {
            const send0 = try gpa.alloc(f32, rows * D);
            defer gpa.free(send0);
            const send1 = try gpa.alloc(f32, rows * D);
            defer gpa.free(send1);
            const h_init = try gpa.alloc(u16, rows * 4 * D);
            defer gpa.free(h_init);
            const inj = try gpa.alloc(u16, rows * 4);
            defer gpa.free(inj);
            const scale = try gpa.alloc(f32, 4 * D);
            defer gpa.free(scale);

            for (send0) |*v| v.* = (rng.float(f32) - 0.5) * 4.0;
            for (send1) |*v| v.* = (rng.float(f32) - 0.5) * 4.0;
            for (h_init) |*v| v.* = f2bf((rng.float(f32) - 0.5) * 2.0);
            for (inj) |*v| v.* = f2bf((rng.float(f32) - 0.5) * 1.5);
            for (scale) |*v| v.* = 0.5 + rng.float(f32);

            for ([_]usize{ 0, 1 }) |rank| {
                const h_ref = try gpa.dupe(u16, h_init);
                defer gpa.free(h_ref);
                const norm_ref = try gpa.alloc(u16, rows * 4 * D);
                defer gpa.free(norm_ref);
                const h_fused = try gpa.dupe(u16, h_init);
                defer gpa.free(h_fused);
                const norm_fused = try gpa.alloc(u16, rows * 4 * D);
                defer gpa.free(norm_fused);

                try refAllReduceThenHcNorm(gpa, send0, send1, rank, h_ref, inj, scale, norm_ref, eps, rows, D);
                try fusedAllReduceHcNorm(gpa, send0, send1, rank, h_fused, inj, scale, norm_fused, eps, rows, D);

                try std.testing.expectEqualSlices(u16, h_ref, h_fused);
                try std.testing.expectEqualSlices(u16, norm_ref, norm_fused);
            }
        }
    }
}
