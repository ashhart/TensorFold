//! Host unit tests for Flash Next XPU chunked-WY DPAS3 Gated DeltaNet prefill (`XPU_GDN_CHUNK=1`).
const std = @import("std");
const gdn = @import("xpu_gdn_chunk.zig");
const geom = @import("xpu_shape.zig");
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

fn splitHiLo(x: f32) struct { hi: f32, lo: f32 } {
    const hi = rbf(x);
    return .{ .hi = hi, .lo = rbf(x - hi) };
}

/// Simulates DPAS3 dot product (`ah*bl + al*bh + ah*bh`) over `n` elements.
fn dpas3Dot(a: []const f32, b: []const f32) f32 {
    var acc: f32 = 0;
    for (a, b) |x, y| {
        const ax = splitHiLo(x);
        const by = splitHiLo(y);
        acc += ax.hi * by.lo;
        acc += ax.lo * by.hi;
        acc += ax.hi * by.hi;
    }
    return acc;
}

/// Scalar `fn_gdn_rows` reference for one value head (`D = 16` scaled test dim, exact recurrence).
fn scalarGdnRef(
    comptime D: usize,
    qn: []const [D]f32,
    kn: []const [D]f32,
    v: []const [D]f32,
    g: []const f32,
    beta: []const f32,
    state_io: *[D][D]f32, // [v][k]
    ys_out: [][D]f32,
) void {
    for (0..qn.len) |r| {
        for (0..D) |vv| {
            var dot: f32 = 0;
            for (0..D) |kk| {
                state_io[vv][kk] *= g[r];
                dot += state_io[vv][kk] * kn[r][kk];
            }
            const d = (v[r][vv] - dot) * beta[r];
            var y: f32 = 0;
            for (0..D) |kk| {
                state_io[vv][kk] += kn[r][kk] * d;
                y += state_io[vv][kk] * qn[r][kk];
            }
            ys_out[r][vv] = y;
        }
    }
}

/// Chunked-WY DPAS3 simulation matching `fn_gdn_chunk_prep` + `fn_gdn_chunk_scan` (`CK = 64`).
fn chunkedWySim(
    comptime D: usize,
    qn: []const [D]f32,
    kn: []const [D]f32,
    v: []const [D]f32,
    g: []const f32,
    beta: []const f32,
    state_io: *[D][D]f32, // [v][k]
    ys_out: [][D]f32,
) void {
    const CK = gdn.chunk_rows;
    const nc = gdn.chunkCount(qn.len);
    for (0..nc) |c| {
        const r0 = c * CK;
        const m = @min(CK, qn.len - r0);
        var gv: [CK]f32 = @splat(1.0);
        var bv: [CK]f32 = @splat(0.0);
        var gam: [CK]f32 = undefined;
        var Dmat: [CK][CK]f32 = @splat(@splat(0.0));
        for (0..CK) |i| {
            if (i < m) {
                gv[i] = g[r0 + i];
                bv[i] = beta[r0 + i];
            }
        }
        var p: f32 = 1.0;
        for (0..CK) |i| {
            p *= gv[i];
            gam[i] = p;
        }
        for (0..CK) |j| {
            var d: f32 = 1.0;
            Dmat[j][j] = 1.0;
            for (j + 1..CK) |i| {
                d *= gv[i];
                Dmat[i][j] = d;
            }
        }
        var L: [CK][CK]f32 = @splat(@splat(0.0));
        var QKc: [CK][CK]f32 = @splat(@splat(0.0));
        for (0..CK) |i| {
            const ri = r0 + @min(i, m - 1);
            for (0..i + 1) |j| {
                const rj = r0 + @min(j, m - 1);
                if (j < i) {
                    L[i][j] = bv[i] * Dmat[i][j] * dpas3Dot(&kn[ri], &kn[rj]);
                }
                QKc[i][j] = if (i < m and j < m) Dmat[i][j] * dpas3Dot(&qn[ri], &kn[rj]) else 0.0;
            }
        }
        // T = (I + L)^-1 (unit lower triangular).
        var T: [CK][CK]f32 = @splat(@splat(0.0));
        for (0..CK) |i| {
            T[i][i] = 1.0;
            for (0..i) |j| {
                var s: f32 = 0;
                for (j..i) |k| s += L[i][k] * T[k][j];
                T[i][j] = -s;
            }
        }
        var W: [CK][D]f32 = @splat(@splat(0.0));
        var U: [CK][D]f32 = @splat(@splat(0.0));
        for (0..CK) |i| {
            for (0..D) |d_idx| {
                var sw: f32 = 0;
                var su: f32 = 0;
                for (0..i + 1) |j| {
                    const rj = r0 + @min(j, m - 1);
                    sw += T[i][j] * (bv[j] * gam[j]) * kn[rj][d_idx];
                    su += T[i][j] * bv[j] * v[rj][d_idx];
                }
                W[i][d_idx] = sw;
                U[i][d_idx] = su;
            }
        }
        // Scan step: Delta = U - W H, Y = (gamma . Q) H + QKc Delta, H' = gamma_63 H + (D[63][.] . K)^T Delta.
        var delta: [CK][D]f32 = @splat(@splat(0.0));
        for (0..CK) |i| {
            const ri = r0 + @min(i, m - 1);
            var gq_row: [D]f32 = undefined;
            for (0..D) |k| gq_row[k] = gam[i] * qn[ri][k];
            for (0..D) |vv| {
                delta[i][vv] = U[i][vv] - dpas3Dot(&W[i], &state_io[vv]);
                if (i < m) ys_out[r0 + i][vv] = dpas3Dot(&gq_row, &state_io[vv]);
            }
        }
        for (0..m) |i| {
            for (0..D) |vv| {
                var qd: [CK]f32 = @splat(0.0);
                for (0..i + 1) |j| qd[j] = delta[j][vv];
                ys_out[r0 + i][vv] += dpas3Dot(QKc[i][0 .. i + 1], qd[0 .. i + 1]);
            }
        }
        const gc = gam[CK - 1];
        for (0..D) |vv| {
            var dcol: [CK]f32 = undefined;
            for (0..CK) |j| dcol[j] = delta[j][vv];
            for (0..D) |kk| {
                var dk_col: [CK]f32 = undefined;
                for (0..CK) |j| {
                    const rj = r0 + @min(j, m - 1);
                    dk_col[j] = (if (j < m) Dmat[CK - 1][j] else 0.0) * kn[rj][kk];
                }
                state_io[vv][kk] = state_io[vv][kk] * gc + dpas3Dot(&dk_col, &dcol);
            }
        }
    }
}

test "xpu gdn chunk: scratch sizing, chunk counts, grids, and format gating" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 1), gdn.chunkCount(1));
    try t.expectEqual(@as(usize, 1), gdn.chunkCount(64));
    try t.expectEqual(@as(usize, 2), gdn.chunkCount(65));
    try t.expectEqual(@as(usize, 128), gdn.chunkCount(8192));
    try t.expectEqual(@as(u32, 4), gdn.frontGridX(64));
    try t.expectEqual(@as(u32, 5), gdn.frontGridX(65));
    try t.expectEqual(@as(u32, 8), gdn.frontGridY(16, 32));
    try t.expectEqual(@as(u32, 4), gdn.frontGridY(8, 16));
    try t.expectEqual(@as(u32, 2), gdn.normGridX(64));
    try t.expectEqual(@as(u32, 3), gdn.normGridX(65));

    // Qwen4-35B TP=1 (nv=32) at chunk_cap=2048 -> 32 chunks * 32 heads = 1024 slots.
    const b35 = gdn.Scratch.bytesFor(32, 2048);
    try t.expectEqual(@as(usize, 1024 * gdn.Scratch.wt_slot * 2), b35.wt);
    try t.expectEqual(@as(usize, 1024 * gdn.Scratch.ut_slot * 4), b35.ut);
    try t.expectEqual(@as(usize, 1024 * gdn.Scratch.qkt_slot * 2), b35.qkt);
    try t.expectEqual(@as(usize, 1024 * gdn.Scratch.dv_slot * 4), b35.dv);
    try t.expectEqual(b35.wt + b35.ut + b35.qkt + b35.dv, b35.total());

    try t.expect(!gdn.shouldLoad(false, geom.qwen4_q4g32));
    try t.expect(gdn.shouldLoad(true, geom.qwen4_q4g32));
    try t.expect(gdn.shouldLoad(true, geom.flash_next));
    try t.expect(gdn.shouldLoad(true, geom.qwen4_fp8));
    var tfq_shape = geom.qwen4_fp8;
    tfq_shape.format = .tfq;
    try t.expect(!gdn.shouldLoad(true, tfq_shape));
}

test "xpu gdn chunk: 2-pass split-H DPAS3 chunked-WY matches scalar recurrence on full and partial chunks" {
    const t = std.testing;
    const D: usize = 16;
    var prng = std.Random.DefaultPrng.init(0x5a7f_1903_c8d2_41ee);
    const rng = prng.random();
    for ([_]usize{ 64, 100, 128 }) |rows| {
        const qn = try t.allocator.alloc([D]f32, rows);
        defer t.allocator.free(qn);
        const kn = try t.allocator.alloc([D]f32, rows);
        defer t.allocator.free(kn);
        const v = try t.allocator.alloc([D]f32, rows);
        defer t.allocator.free(v);
        const g = try t.allocator.alloc(f32, rows);
        defer t.allocator.free(g);
        const beta = try t.allocator.alloc(f32, rows);
        defer t.allocator.free(beta);
        const y_ref = try t.allocator.alloc([D]f32, rows);
        defer t.allocator.free(y_ref);
        const y_wy = try t.allocator.alloc([D]f32, rows);
        defer t.allocator.free(y_wy);

        for (0..rows) |r| {
            var qss: f32 = 0;
            var kss: f32 = 0;
            for (0..D) |d| {
                qn[r][d] = rng.float(f32) * 2.0 - 1.0;
                kn[r][d] = rng.float(f32) * 2.0 - 1.0;
                v[r][d] = (rng.float(f32) * 2.0 - 1.0) * 0.5;
                qss += qn[r][d] * qn[r][d];
                kss += kn[r][d] * kn[r][d];
            }
            const qi = 1.0 / (@sqrt(qss + 1e-6) * @sqrt(@as(f32, D)));
            const ki = 1.0 / @sqrt(kss + 1e-6);
            for (0..D) |d| {
                qn[r][d] *= qi;
                kn[r][d] *= ki;
            }
            g[r] = 0.88 + 0.11 * rng.float(f32);
            beta[r] = 0.05 + 0.35 * rng.float(f32);
        }

        var st_ref: [D][D]f32 = undefined;
        for (0..D) |vv| for (0..D) |kk| {
            st_ref[vv][kk] = (rng.float(f32) * 2.0 - 1.0) * 0.25;
        };
        var st_wy = st_ref;

        scalarGdnRef(D, qn, kn, v, g, beta, &st_ref, y_ref);
        chunkedWySim(D, qn, kn, v, g, beta, &st_wy, y_wy);

        var max_y_err: f32 = 0;
        var dot: f64 = 0;
        var n_ref: f64 = 0;
        var n_wy: f64 = 0;
        for (0..rows) |r| for (0..D) |d| {
            max_y_err = @max(max_y_err, @abs(y_ref[r][d] - y_wy[r][d]));
            dot += @as(f64, y_ref[r][d]) * @as(f64, y_wy[r][d]);
            n_ref += @as(f64, y_ref[r][d]) * @as(f64, y_ref[r][d]);
            n_wy += @as(f64, y_wy[r][d]) * @as(f64, y_wy[r][d]);
        };
        var max_st_err: f32 = 0;
        for (0..D) |vv| for (0..D) |kk| {
            max_st_err = @max(max_st_err, @abs(st_ref[vv][kk] - st_wy[vv][kk]));
        };
        const cos = dot / @sqrt(n_ref * n_wy);
        try t.expect(max_y_err <= 5e-6);
        try t.expect(max_st_err <= 5e-6);
        try t.expect(cos >= 0.9999999);
    }
}

test "xpu gdn chunk: kernel contraction pragma, 256-GRF build wiring, and fast front/norm presence" {
    const t = std.testing;
    const chunk_cl = @embedFile("fn_gdn_chunk_cl");
    const mixers_cl = @embedFile("fn_mixers_cl");
    const build = @embedFile("xpu_build_zig");

    const at = std.mem.indexOf(u8, chunk_cl, "#pragma OPENCL FP_CONTRACT OFF\n") orelse return error.ContractionPragmaMissing;
    var above = std.mem.splitScalar(u8, chunk_cl[0..at], '\n');
    while (above.next()) |line| try t.expect(line.len == 0 or std.mem.startsWith(u8, line, "//"));
    try t.expect(std.mem.indexOf(u8, chunk_cl, "FP_CONTRACT ON") == null);
    try t.expect(std.mem.indexOf(u8, chunk_cl, "void fn_gdn_chunk_prep(") != null);
    try t.expect(std.mem.indexOf(u8, chunk_cl, "void fn_gdn_chunk_scan(") != null);
    try t.expect(std.mem.indexOf(u8, mixers_cl, "void fn_gdn_front_fast(") != null);
    try t.expect(std.mem.indexOf(u8, mixers_cl, "void fn_gdn_norm_fast(") != null);

    try t.expectEqual(@as(usize, 1), std.mem.count(u8, build, "        .{ \"flashnext_gdnchunk\", \"zig/kernels/xpu/flashnext/fn_gdn_chunk.cl\", \"\" },\n"));
    try t.expect(std.mem.indexOf(u8, build, "!std.mem.endsWith(u8, k[0], \"_gdnchunk\")") != null);
}
