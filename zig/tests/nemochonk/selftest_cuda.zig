// Synthetic GPU kernel self-test and parity utilities for NemoChonk exact BF16 + native MXFP4 CUDA SM12.1.
const std = @import("std");
const cuda = @import("cuda");
const nc = @import("nemochonk_cuda");

pub fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

pub const Parity = struct {
    cos: f64,
    max_abs: f32,
    rmse: f64,
};

pub fn compareF32(a: []const f32, b: []const f32) Parity {
    std.debug.assert(a.len == b.len);
    var dot: f64 = 0;
    var na: f64 = 0;
    var nb: f64 = 0;
    var se: f64 = 0;
    var max_abs: f32 = 0;
    for (a, b) |x, y| {
        const d = @abs(x - y);
        if (d > max_abs) max_abs = d;
        dot += @as(f64, x) * @as(f64, y);
        na += @as(f64, x) * @as(f64, x);
        nb += @as(f64, y) * @as(f64, y);
        se += @as(f64, d) * @as(f64, d);
    }
    const denom = @sqrt(na) * @sqrt(nb);
    return .{
        .cos = if (denom > 0) dot / denom else 0,
        .max_abs = max_abs,
        .rmse = @sqrt(se / @as(f64, @floatFromInt(a.len))),
    };
}

pub fn compareBf16ToF32(bf: []const u16, ref: []const f32) Parity {
    std.debug.assert(bf.len == ref.len);
    var dot: f64 = 0;
    var na: f64 = 0;
    var nb: f64 = 0;
    var se: f64 = 0;
    var max_abs: f32 = 0;
    for (bf, ref) |xb, y| {
        const x = bf16ToF32(xb);
        const d = @abs(x - y);
        if (d > max_abs) max_abs = d;
        dot += @as(f64, x) * @as(f64, y);
        na += @as(f64, x) * @as(f64, x);
        nb += @as(f64, y) * @as(f64, y);
        se += @as(f64, d) * @as(f64, d);
    }
    const denom = @sqrt(na) * @sqrt(nb);
    return .{
        .cos = if (denom > 0) dot / denom else 0,
        .max_abs = max_abs,
        .rmse = @sqrt(se / @as(f64, @floatFromInt(ref.len))),
    };
}

pub fn readU32(bytes: []const u8, off: *usize) u32 {
    const v = std.mem.readInt(u32, bytes[off.*..][0..4], .little);
    off.* += 4;
    return v;
}

pub fn readF32Slice(gpa: std.mem.Allocator, bytes: []const u8, off: *usize) ![]f32 {
    const n = readU32(bytes, off);
    const out = try gpa.alloc(f32, n);
    for (out) |*dst| {
        dst.* = @bitCast(std.mem.readInt(u32, bytes[off.*..][0..4], .little));
        off.* += 4;
    }
    return out;
}

pub fn nowNs(io: std.Io) i128 {
    return std.Io.Clock.awake.now(io).nanoseconds;
}

// Small synthetic GPU kernel self-test (< 32 MiB VRAM) — runs without model weights on disk.
pub fn runKernelSelfTest(gpa: std.mem.Allocator, d: *const cuda.Driver, stream: cuda.Stream, k: *nc.kernels.Kernels) !void {
    std.debug.print("\n=== NemoChonk Exact BF16 CUDA SM12.1 Synthetic Kernel Self-Test (cuBLAS={}) ===\n", .{k.cublas != null});
    var prng = std.Random.DefaultPrng.init(42);
    var rng = prng.random();

    // 1. Test BF16 GEMV (r=1,2,3,4,5,8), bit-exact r1==r4, fused lmheadArgmaxR1, and cuBLAS/MMA on K=256 and K=1024.
    for ([_]u32{ 256, 1024 }) |K| {
        const M: u32 = 64;
        const N: u32 = 128;
        const h_x = try gpa.alloc(u16, M * K);
        defer gpa.free(h_x);
        const h_w = try gpa.alloc(u16, N * K);
        defer gpa.free(h_w);
        const h_ref = try gpa.alloc(f32, M * N);
        defer gpa.free(h_ref);

        for (h_x) |*v| v.* = @truncate(@as(u32, @bitCast((rng.float(f32) - 0.5) * 2.0)) >> 16);
        for (h_w) |*v| v.* = @truncate(@as(u32, @bitCast((rng.float(f32) - 0.5) * 1.5)) >> 16);
        for (0..M) |r| {
            for (0..N) |n| {
                var acc: f32 = 0;
                for (0..K) |ki| acc += bf16ToF32(h_x[r * K + ki]) * bf16ToF32(h_w[n * K + ki]);
                h_ref[r * N + n] = acc;
            }
        }

        var d_x = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(h_x));
        defer d_x.free();
        var d_w = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(h_w));
        defer d_w.free();
        var d_y = try cuda.DeviceBuffer.alloc(d, M * N * 4);
        defer d_y.free();
        const h_y = try gpa.alloc(f32, M * N);
        defer gpa.free(h_y);
        const h_r1 = try gpa.alloc(f32, N);
        defer gpa.free(h_r1);

        const dw = nc.kernels.DenseWeight{ .bf16 = .{ .w = nc.kernels.Ref.fromBuf(d_w), .N = N, .K = K } };
        for ([_]u32{ 1, 2, 3, 4, 5, 8, M }) |rows| {
            try k.dense(stream, nc.kernels.Ref.fromBuf(d_x), dw, nc.kernels.Ref.fromBuf(d_y), true, .{
                .K = K,
                .N = N,
                .rows = rows,
                .x_stride = K,
                .y_stride = N,
            });
            try stream.synchronize();
            try d_y.download(0, std.mem.sliceAsBytes(h_y[0 .. rows * N]));
            const p = compareF32(h_y[0 .. rows * N], h_ref[0 .. rows * N]);
            if (rows == 1) @memcpy(h_r1, h_y[0..N]);
            if (rows <= 8) {
                var max_d: f32 = 0;
                for (h_y[0..N], h_r1) |a_v, b_v| max_d = @max(max_d, @abs(a_v - b_v));
                if (max_d != 0.0) {
                    std.debug.print("  FAIL K={d} r={d} vs r=1 diff={d}\n", .{ K, rows, max_d });
                    return error.SelfTestFailed;
                }
            }
            if (rows == 1 or rows == 4 or rows == M) {
                std.debug.print("  BF16 K={d:<4} rows={d:<2}: cos={d:.6}, max_abs={d:.5}\n", .{ K, rows, p.cos, p.max_abs });
            }
            if (p.cos < 0.99999) return error.SelfTestFailed;
        }

        // Test fused BF16 lmheadArgmaxR1 vs unfused dense + argmaxF32.
        var d_parts = try cuda.DeviceBuffer.alloc(d, 2048 * 8);
        defer d_parts.free();
        var d_tok = try cuda.DeviceBuffer.alloc(d, 4);
        defer d_tok.free();
        var d_tok_ref = try cuda.DeviceBuffer.alloc(d, 4);
        defer d_tok_ref.free();
        const da1 = nc.kernels.DenseArgs{ .K = K, .N = N, .rows = 1, .x_stride = K, .y_stride = N };
        try k.dense(stream, nc.kernels.Ref.fromBuf(d_x), dw, nc.kernels.Ref.fromBuf(d_y), true, da1);
        try k.argmaxF32(stream, nc.kernels.Ref.fromBuf(d_y), nc.kernels.Ref.fromBuf(d_parts), nc.kernels.Ref.fromBuf(d_tok_ref), 1, N);
        const fused = try k.lmheadArgmaxR1(stream, nc.kernels.Ref.fromBuf(d_x), dw, null, null, nc.kernels.Ref.fromBuf(d_parts), nc.kernels.Ref.fromBuf(d_tok), da1);
        try stream.synchronize();
        var t_ref: u32 = 0;
        var t_fus: u32 = 0;
        try d_tok_ref.download(0, std.mem.asBytes(&t_ref));
        try d_tok.download(0, std.mem.asBytes(&t_fus));
        std.debug.print("  BF16 K={d:<4} lmheadArgmaxR1: ref={d}, fused={d}\n", .{ K, t_ref, t_fus });
        if (!fused or t_ref != t_fus) return error.SelfTestFailed;

        // Test cuBLAS + clamped_relu2_inplace vs GEMV r=4 on M=64, clamp_scale=16.0.
        if (K == 1024) {
            var d_y_bf = try cuda.DeviceBuffer.alloc(d, M * N * 2);
            defer d_y_bf.free();
            var d_y_ref = try cuda.DeviceBuffer.alloc(d, 4 * N * 2);
            defer d_y_ref.free();
            try k.dense(stream, nc.kernels.Ref.fromBuf(d_x), dw, nc.kernels.Ref.fromBuf(d_y_bf), false, .{
                .K = K,
                .N = N,
                .rows = M,
                .x_stride = K,
                .y_stride = N,
                .clamp_scale = 16.0,
            });
            try k.dense(stream, nc.kernels.Ref.fromBuf(d_x), dw, nc.kernels.Ref.fromBuf(d_y_ref), false, .{
                .K = K,
                .N = N,
                .rows = 4,
                .x_stride = K,
                .y_stride = N,
                .clamp_scale = 16.0,
            });
            try stream.synchronize();
            const got_bf = try gpa.alloc(u16, 4 * N);
            defer gpa.free(got_bf);
            const ref_bf = try gpa.alloc(u16, 4 * N);
            defer gpa.free(ref_bf);
            const ref_f = try gpa.alloc(f32, 4 * N);
            defer gpa.free(ref_f);
            try d_y_bf.download(0, std.mem.sliceAsBytes(got_bf));
            try d_y_ref.download(0, std.mem.sliceAsBytes(ref_bf));
            for (ref_bf, ref_f) |b, *f| f.* = bf16ToF32(b);
            const pc = compareBf16ToF32(got_bf, ref_f);
            std.debug.print("  BF16 cuBLAS+clampedReLU2 M=64 vs GEMV: cos={d:.6}, max_abs={d:.5}\n", .{ pc.cos, pc.max_abs });
            if (pc.cos < 0.9999) return error.SelfTestFailed;

            // Test bit-exact LBF11 pack -> unpack (memcmp == 0!) + GEMV r=1,4 vs raw BF16 (max_abs == 0.0!).
            var owned = nc.weights.Owned{ .gpa = gpa, .d = d };
            defer owned.deinit();
            var ps = try nc.weights_lbf11.PackStage.init(gpa, d, k, stream, N * (K >> 8));
            defer ps.deinit();
            const lw = try ps.packFromDevice(&owned, nc.kernels.Ref.fromBuf(d_w), N, K);
            var d_unp = try cuda.DeviceBuffer.alloc(d, N * K * 2);
            defer d_unp.free();
            try k.lbf11UnpackBf16(stream, lw, nc.kernels.Ref.fromBuf(d_unp));
            try stream.synchronize();
            const h_unp = try gpa.alloc(u16, N * K);
            defer gpa.free(h_unp);
            try d_unp.download(0, std.mem.sliceAsBytes(h_unp));
            const bit_exact = std.mem.eql(u16, h_w, h_unp);
            std.debug.print("  LBF11 pack->unpack memcmp==0: {}\n", .{bit_exact});
            if (!bit_exact) return error.SelfTestFailed;

            const dw_lbf = nc.kernels.DenseWeight{ .lbf11 = lw };
            for ([_]u32{ 1, 3, 4, 5, 8, 12, 16 }) |rows| {
                try k.dense(stream, nc.kernels.Ref.fromBuf(d_x), dw_lbf, nc.kernels.Ref.fromBuf(d_y), true, .{ .K = K, .N = N, .rows = rows, .x_stride = K, .y_stride = N });
                try stream.synchronize();
                try d_y.download(0, std.mem.sliceAsBytes(h_y[0 .. rows * N]));
                const pl = compareF32(h_y[0 .. rows * N], h_ref[0 .. rows * N]);
                if (rows <= 8) {
                    var md: f32 = 0;
                    for (h_y[0..N], h_r1) |a_v, b_v| md = @max(md, @abs(a_v - b_v));
                    if (rows == 1 or rows == 4 or rows == 8) std.debug.print("  LBF11 GEMV r={d} vs BF16 r=1 max_abs={d:.7}\n", .{ rows, md });
                    if (md != 0.0) return error.SelfTestFailed;
                } else {
                    if (rows == 12 or rows == 16) std.debug.print("  LBF11 Direct MMA r={d:<2} vs ref: cos={d:.6}, max_abs={d:.5}\n", .{ rows, pl.cos, pl.max_abs });
                    if (pl.cos < 0.99999) return error.SelfTestFailed;
                }
            }
            // Test LBF11 Split-K BF16 output (r=1,4) and Fused Multi-Row MMA LMHead+Argmax (r=2,8,16).
            var d_y_sk = try cuda.DeviceBuffer.alloc(d, 16 * N * 2);
            defer d_y_sk.free();
            const h_y_sk = try gpa.alloc(u16, 16 * N);
            defer gpa.free(h_y_sk);
            for ([_]u32{ 1, 4, 8, 16 }) |rows| {
                try k.dense(stream, nc.kernels.Ref.fromBuf(d_x), dw_lbf, nc.kernels.Ref.fromBuf(d_y_sk), false, .{ .K = K, .N = N, .rows = rows, .x_stride = K, .y_stride = N });
                try stream.synchronize();
                try d_y_sk.download(0, std.mem.sliceAsBytes(h_y_sk[0 .. rows * N]));
                const ps_bf = compareBf16ToF32(h_y_sk[0 .. rows * N], h_ref[0 .. rows * N]);
                if (ps_bf.cos < 0.9999) {
                    std.debug.print("  FAIL LBF11 BF16 out r={d}: cos={d:.6}\n", .{ rows, ps_bf.cos });
                    return error.SelfTestFailed;
                }
            }
            std.debug.print("  LBF11 Split-K & MMA BF16 output (r=1,4,8,16): PASS (cos>=0.9999)\n", .{});

            _ = try k.lmheadArgmaxR1(stream, nc.kernels.Ref.fromBuf(d_x), dw_lbf, null, null, nc.kernels.Ref.fromBuf(d_parts), nc.kernels.Ref.fromBuf(d_tok), da1);
            try stream.synchronize();
            var t_lbf: u32 = 0;
            try d_tok.download(0, std.mem.asBytes(&t_lbf));
            std.debug.print("  LBF11 lmheadArgmaxR1: ref={d}, lbf11={d}\n", .{ t_ref, t_lbf });
            if (t_lbf != t_ref) return error.SelfTestFailed;

            var d_parts_mr = try cuda.DeviceBuffer.alloc(d, 16 * 2048 * 8);
            defer d_parts_mr.free();
            var d_toks_mr = try cuda.DeviceBuffer.alloc(d, 16 * 4);
            defer d_toks_mr.free();
            var d_toks_ref = try cuda.DeviceBuffer.alloc(d, 16 * 4);
            defer d_toks_ref.free();
            var got_mr: [16]u32 = undefined;
            var exp_mr: [16]u32 = undefined;
            for ([_]u32{ 2, 4, 8, 12, 16 }) |rows| {
                const dam = nc.kernels.DenseArgs{ .K = K, .N = N, .rows = rows, .x_stride = K, .y_stride = N };
                try k.dense(stream, nc.kernels.Ref.fromBuf(d_x), dw_lbf, nc.kernels.Ref.fromBuf(d_y), true, dam);
                try k.argmaxF32(stream, nc.kernels.Ref.fromBuf(d_y), nc.kernels.Ref.fromBuf(d_parts_mr), nc.kernels.Ref.fromBuf(d_toks_ref), rows, N);
                const ok_mr = try k.lmheadArgmaxMr(stream, nc.kernels.Ref.fromBuf(d_x), dw_lbf, null, null, nc.kernels.Ref.fromBuf(d_parts_mr), nc.kernels.Ref.fromBuf(d_toks_mr), dam);
                try stream.synchronize();
                try d_toks_ref.download(0, std.mem.sliceAsBytes(exp_mr[0..rows]));
                try d_toks_mr.download(0, std.mem.sliceAsBytes(got_mr[0..rows]));
                if (!ok_mr or !std.mem.eql(u32, exp_mr[0..rows], got_mr[0..rows])) {
                    std.debug.print("  FAIL LBF11 lmheadArgmaxMr r={d}\n", .{rows});
                    return error.SelfTestFailed;
                }
            }
            std.debug.print("  LBF11 lmheadArgmaxMr (r=2,4,8,12,16): 100% exact match!\n", .{});

            // Test gateDown (N_gate=32, N_down=96 -> 128) for r=1, 4, 12, 64 (SK4, Direct MMA, cuBLAS/MMA).
            var d_yg = try cuda.DeviceBuffer.alloc(d, M * 32 * 4);
            defer d_yg.free();
            var d_yd = try cuda.DeviceBuffer.alloc(d, M * 96 * 2);
            defer d_yd.free();
            const h_yg = try gpa.alloc(f32, M * 32);
            defer gpa.free(h_yg);
            const h_yd = try gpa.alloc(u16, M * 96);
            defer gpa.free(h_yd);
            const exp_g = try gpa.alloc(f32, M * 32);
            defer gpa.free(exp_g);
            const exp_d = try gpa.alloc(f32, M * 96);
            defer gpa.free(exp_d);
            for (0..M) |r| {
                @memcpy(exp_g[r * 32 ..][0..32], h_ref[r * N ..][0..32]);
                @memcpy(exp_d[r * 96 ..][0..96], h_ref[r * N + 32 ..][0..96]);
            }
            for ([_]u32{ 1, 4, 12, M }) |rows| {
                try k.gateDown(stream, nc.kernels.Ref.fromBuf(d_x), dw_lbf, nc.kernels.Ref.fromBuf(d_yg), nc.kernels.Ref.fromBuf(d_yd), nc.kernels.Ref.fromBuf(d_unp), .{
                    .K = K,
                    .N_gate = 32,
                    .N_down = 96,
                    .rows = rows,
                });
                try stream.synchronize();
                try d_yg.download(0, std.mem.sliceAsBytes(h_yg[0 .. rows * 32]));
                try d_yd.download(0, std.mem.sliceAsBytes(h_yd[0 .. rows * 96]));
                const pg = compareF32(h_yg[0 .. rows * 32], exp_g[0 .. rows * 32]);
                const pd = compareBf16ToF32(h_yd[0 .. rows * 96], exp_d[0 .. rows * 96]);
                if (pg.cos < 0.9999 or pd.cos < 0.9999) {
                    std.debug.print("  FAIL LBF11 gateDown r={d}: gate_cos={d:.6} down_cos={d:.6}\n", .{ rows, pg.cos, pd.cos });
                    return error.SelfTestFailed;
                }
            }
            std.debug.print("  LBF11 gateDown (SK4 / Direct MMA / Unpack+MMA_GD r=1,4,12,64): PASS\n", .{});

            // Test nc_draft_top4_softmax against CPU reference softmax top-4 (restore r=1 logits in d_y).
            try k.dense(stream, nc.kernels.Ref.fromBuf(d_x), dw_lbf, nc.kernels.Ref.fromBuf(d_y), true, da1);
            var d_top4 = try cuda.DeviceBuffer.alloc(d, @sizeOf(nc.kernels.DraftTop4Out));
            defer d_top4.free();
            try k.draftTop4Softmax(stream, nc.kernels.Ref.fromBuf(d_y), null, nc.kernels.Ref.fromBuf(d_top4), 1, N, N);
            try stream.synchronize();
            var got_t4: nc.kernels.DraftTop4Out = undefined;
            try d_top4.download(0, std.mem.asBytes(&got_t4));
            var mv: f32 = -std.math.inf(f32);
            for (h_r1) |v| mv = @max(mv, v);
            var sum_e: f64 = 0;
            for (h_r1) |v| sum_e += @exp(@as(f64, v - mv));
            const exp_p0: f32 = @floatCast(1.0 / sum_e);
            const p0_err = @abs(got_t4.probs[0] - exp_p0);
            std.debug.print("  DraftTop4Softmax: top0={d} (ref={d}), p0={d:.5} (err={d:.6})\n", .{ got_t4.ids[0], t_ref, got_t4.probs[0], p0_err });
            if (got_t4.ids[0] != t_ref or p0_err > 1e-4) return error.SelfTestFailed;
        }
    }

    // 1b. Exhaustive 251x256 integer MXFP4 E2M1->BF16 LUT bit-exact selftest!
    {
        var zero_u32: u32 = 0;
        var d_mis = try cuda.DeviceBuffer.fromHost(d, std.mem.asBytes(&zero_u32));
        defer d_mis.free();
        try k.xpLutSelftest(stream, nc.kernels.Ref.fromBuf(d_mis));
        try stream.synchronize();
        var mis: u32 = 1;
        try d_mis.download(0, std.mem.asBytes(&mis));
        std.debug.print("  MXFP4 Integer LUT exhaustive (251x256 pairs) mismatches: {d}\n", .{mis});
        if (mis != 0) return error.SelfTestFailed;
    }

    // 1c. Test DSA Sparse Indexer MMA (64x64) vs Scalar & Fast 2-pass Radix Top-2048.
    {
        const rows_ix: u32 = 96;
        const ctx_ix: u32 = 2560;
        const topk_ix: u32 = 2048;
        const h_qi = try gpa.alloc(u16, rows_ix * 512);
        defer gpa.free(h_qi);
        const h_wi = try gpa.alloc(u16, rows_ix * 4);
        defer gpa.free(h_wi);
        const h_ik = try gpa.alloc(u8, ctx_ix * 132);
        defer gpa.free(h_ik);
        for (h_qi) |*v| v.* = @truncate(@as(u32, @bitCast((rng.float(f32) - 0.5) * 2.0)) >> 16);
        for (h_wi) |*v| v.* = @truncate(@as(u32, @bitCast((rng.float(f32) - 0.2) * 1.5)) >> 16);
        for (0..ctx_ix) |j| {
            const row = h_ik[j * 132 ..][0..132];
            for (0..128) |c| {
                const b = rng.int(u8);
                row[c] = if ((b & 0x7F) == 0x7F) 0x7E else b;
            }
            const sc_f: f32 = 0.0625;
            @memcpy(row[128..132], std.mem.asBytes(&sc_f));
        }
        const mrows_ix = try gpa.alloc(nc.kernels.DsaRow, rows_ix);
        defer gpa.free(mrows_ix);
        for (mrows_ix, 0..) |*mr, i| mr.* = .{ .slot = 0, .pos = ctx_ix - rows_ix + @as(u32, @intCast(i)) };

        var d_qi = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(h_qi));
        defer d_qi.free();
        var d_wi = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(h_wi));
        defer d_wi.free();
        var d_ik = try cuda.DeviceBuffer.fromHost(d, h_ik);
        defer d_ik.free();
        var d_mr = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(mrows_ix));
        defer d_mr.free();
        var d_sc_ref = try cuda.DeviceBuffer.alloc(d, rows_ix * ctx_ix * 4);
        defer d_sc_ref.free();
        var d_sc_mma = try cuda.DeviceBuffer.alloc(d, rows_ix * ctx_ix * 4);
        defer d_sc_mma.free();
        var d_tk = try cuda.DeviceBuffer.alloc(d, rows_ix * topk_ix * 4);
        defer d_tk.free();

        const da_ix = nc.kernels.DsaArgs{ .rows = rows_ix, .slot_keys = ctx_ix, .topk = topk_ix, .use_sparse = 1, .splits = 1, .qkv_stride = 4736, .has_ix = 1 };
        try k.dsaIxScores(stream, nc.kernels.Ref.fromBuf(d_qi), nc.kernels.Ref.fromBuf(d_wi), nc.kernels.Ref.fromBuf(d_ik), nc.kernels.Ref.fromBuf(d_mr), nc.kernels.Ref.fromBuf(d_sc_ref), ctx_ix, da_ix);
        try k.dsaIxScoresMma(stream, nc.kernels.Ref.fromBuf(d_qi), nc.kernels.Ref.fromBuf(d_wi), nc.kernels.Ref.fromBuf(d_ik), nc.kernels.Ref.fromBuf(d_mr), nc.kernels.Ref.fromBuf(d_sc_mma), ctx_ix, da_ix);
        try k.dsaIxTopk(stream, nc.kernels.Ref.fromBuf(d_sc_mma), nc.kernels.Ref.fromBuf(d_mr), nc.kernels.Ref.fromBuf(d_tk), da_ix);
        try stream.synchronize();

        const h_sr = try gpa.alloc(f32, rows_ix * ctx_ix);
        defer gpa.free(h_sr);
        const h_sm = try gpa.alloc(f32, rows_ix * ctx_ix);
        defer gpa.free(h_sm);
        const h_tk = try gpa.alloc(u32, rows_ix * topk_ix);
        defer gpa.free(h_tk);
        try d_sc_ref.download(0, std.mem.sliceAsBytes(h_sr));
        try d_sc_mma.download(0, std.mem.sliceAsBytes(h_sm));
        try d_tk.download(0, std.mem.sliceAsBytes(h_tk));

        var max_ix_err: f32 = 0;
        for (0..rows_ix) |r| {
            const c_end = mrows_ix[r].pos + 1;
            for (0..c_end) |j| {
                max_ix_err = @max(max_ix_err, @abs(h_sr[r * ctx_ix + j] - h_sm[r * ctx_ix + j]));
            }
        }
        // Verify fast top-2048 selects 2048 unique valid indices with min(selected) >= max(unselected).
        const seen = try gpa.alloc(bool, ctx_ix);
        defer gpa.free(seen);
        for (0..rows_ix) |r| {
            const c_end = mrows_ix[r].pos + 1;
            @memset(seen[0..c_end], false);
            var min_sel: f32 = std.math.inf(f32);
            for (0..topk_ix) |i| {
                const idx = h_tk[r * topk_ix + i];
                if (idx >= c_end or seen[idx]) {
                    std.debug.print("  FAIL dsaIxTopk_fast duplicate/oob r={d} idx={d}\n", .{ r, idx });
                    return error.SelfTestFailed;
                }
                seen[idx] = true;
                min_sel = @min(min_sel, h_sm[r * ctx_ix + idx]);
            }
            for (0..c_end) |j| {
                if (!seen[j] and h_sm[r * ctx_ix + j] > min_sel) {
                    std.debug.print("  FAIL dsaIxTopk_fast missed higher score r={d} j={d}\n", .{ r, j });
                    return error.SelfTestFailed;
                }
            }
        }
        std.debug.print("  DSA Indexer MMA vs Scalar (96x2560): max_abs={d:.6}, Radix Top-2048: EXACT!\n", .{max_ix_err});
        if (max_ix_err > 1e-3) return error.SelfTestFailed;
    }

    // 1d. Test MXFP4 Bucketed MMA (verify_mode=1 m<=4+MMA16, prefill_mode=0 TM=16/32/64) vs RP4 at 95B geometry!
    {
        const E: u32 = 512;
        const U_E: u32 = 4;
        const L: u32 = 768;
        const I: u32 = 4096;
        const topk: u32 = 10;
        const max_r: u32 = 96;
        const max_p: u32 = max_r * topk;
        const h_x = try gpa.alloc(u16, max_r * L);
        defer gpa.free(h_x);
        for (h_x) |*v| v.* = @truncate(@as(u32, @bitCast((rng.float(f32) - 0.5) * 2.0)) >> 16);
        var d_x = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(h_x));
        defer d_x.free();

        const w1p_sz: usize = I * (L / 2);
        const w1s_sz: usize = I * (L / 32);
        const w2p_sz: usize = L * (I / 2);
        const w2s_sz: usize = L * (I / 32);
        const per_e: usize = (w1p_sz + w1s_sz + w2p_sz + w2s_sz + 255) & ~@as(usize, 255);
        const h_eb = try gpa.alloc(u8, U_E * per_e);
        defer gpa.free(h_eb);
        for (h_eb) |*b| b.* = rng.int(u8);
        const scale_pool = [_]u8{ 0, 1, 14, 15, 118, 122, 125, 127 };
        for (0..U_E) |ei| {
            const base = ei * per_e;
            for (h_eb[base + w1p_sz ..][0..w1s_sz]) |*s| s.* = scale_pool[rng.int(u8) % scale_pool.len];
            for (h_eb[base + w1p_sz + w1s_sz + w2p_sz ..][0..w2s_sz]) |*s| s.* = scale_pool[rng.int(u8) % scale_pool.len];
        }
        var d_eb = try cuda.DeviceBuffer.fromHost(d, h_eb);
        defer d_eb.free();
        var tbl: [E]nc.kernels.ExpertPtrs = undefined;
        for (0..E) |ei| {
            const bp = d_eb.ptr + (ei % U_E) * per_e;
            tbl[ei] = .{ .w1p = bp, .w1s = bp + w1p_sz, .w2p = bp + w1p_sz + w1s_sz, .w2s = bp + w1p_sz + w1s_sz + w2p_sz };
        }
        var d_tbl = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(&tbl));
        defer d_tbl.free();

        var d_tids = try cuda.DeviceBuffer.alloc(d, max_p * 4);
        defer d_tids.free();
        var d_slots = try cuda.DeviceBuffer.alloc(d, E * 3 * 4);
        defer d_slots.free();
        var d_nslots = try cuda.DeviceBuffer.alloc(d, 64);
        defer d_nslots.free();
        var d_pairs = try cuda.DeviceBuffer.alloc(d, max_p * 4);
        defer d_pairs.free();
        var d_where = try cuda.DeviceBuffer.alloc(d, max_p * 4);
        defer d_where.free();
        const bstr: u32 = E + max_p / 16 + 32;
        var d_tiles = try cuda.DeviceBuffer.alloc(d, 3 * bstr * 16);
        defer d_tiles.free();
        var d_act_ref = try cuda.DeviceBuffer.alloc(d, max_p * I * 2);
        defer d_act_ref.free();
        var d_act_mma = try cuda.DeviceBuffer.alloc(d, max_p * I * 2);
        defer d_act_mma.free();
        var d_out_ref = try cuda.DeviceBuffer.alloc(d, max_p * L * 2);
        defer d_out_ref.free();
        var d_out_mma = try cuda.DeviceBuffer.alloc(d, max_p * L * 2);
        defer d_out_mma.free();
        var d_tw = try cuda.DeviceBuffer.alloc(d, max_p * 4);
        defer d_tw.free();
        var d_nw = try cuda.DeviceBuffer.alloc(d, L * 2);
        defer d_nw.free();
        var d_yn_ref = try cuda.DeviceBuffer.alloc(d, max_r * L * 2);
        defer d_yn_ref.free();
        var d_yn_mma = try cuda.DeviceBuffer.alloc(d, max_r * L * 2);
        defer d_yn_mma.free();
        {
            const h_tw = try gpa.alloc(f32, max_p);
            defer gpa.free(h_tw);
            for (h_tw) |*v| v.* = 0.3;
            try d_tw.upload(0, std.mem.sliceAsBytes(h_tw));
            const h_nw = try gpa.alloc(u16, L);
            defer gpa.free(h_nw);
            for (h_nw) |*v| v.* = @truncate(@as(u32, @bitCast(@as(f32, 1.0))) >> 16);
            try d_nw.upload(0, std.mem.sliceAsBytes(h_nw));
        }

        for ([_]u32{ 5, 6, 64, 96 }) |rows_m| {
            const pairs = rows_m * topk;
            const h_tids = try gpa.alloc(u32, pairs);
            defer gpa.free(h_tids);
            for (0..rows_m) |r| {
                h_tids[r * topk + 0] = 500;
                h_tids[r * topk + 1] = if (r < 40) 257 else 300;
                for (2..topk) |ki| h_tids[r * topk + ki] = @intCast((r * 7 + ki * 53) % E);
            }
            try d_tids.upload(0, std.mem.sliceAsBytes(h_tids));
            const up_a = nc.kernels.XpArgs{ .K = L, .N = I, .topk = topk, .rows = rows_m, .clamp_scale = 16.0 };
            const dn_a = nc.kernels.XpArgs{ .K = I, .N = L, .topk = topk, .rows = rows_m, .clamp_scale = 0.0 };
            const cb_a = nc.kernels.XpArgs{ .K = L, .N = L, .topk = topk, .rows = rows_m, .clamp_scale = 1e-5 };

            try k.routePlan(stream, nc.kernels.Ref.fromBuf(d_tids), nc.kernels.Ref.fromBuf(d_slots), nc.kernels.Ref.fromBuf(d_nslots), nc.kernels.Ref.fromBuf(d_pairs), nc.kernels.Ref.fromBuf(d_where), nc.kernels.Ref.fromBuf(d_tiles), .{ .pairs = pairs, .experts = E, .I = I, .L = L });
            try k.xpW1Rp4(stream, nc.kernels.Ref.fromBuf(d_x), nc.kernels.Ref.fromBuf(d_tbl), nc.kernels.Ref.fromBuf(d_slots), nc.kernels.Ref.fromBuf(d_nslots), nc.kernels.Ref.fromBuf(d_pairs), nc.kernels.Ref.fromBuf(d_act_ref), E, up_a, false);
            try k.xpW2Rp4(stream, nc.kernels.Ref.fromBuf(d_act_ref), nc.kernels.Ref.fromBuf(d_tbl), nc.kernels.Ref.fromBuf(d_slots), nc.kernels.Ref.fromBuf(d_nslots), nc.kernels.Ref.fromBuf(d_pairs), nc.kernels.Ref.fromBuf(d_out_ref), E, dn_a, false);
            try k.xpCombineNorm(stream, nc.kernels.Ref.fromBuf(d_out_ref), nc.kernels.Ref.fromBuf(d_where), nc.kernels.Ref.fromBuf(d_tw), nc.kernels.Ref.fromBuf(d_nw), nc.kernels.Ref.fromBuf(d_yn_ref), cb_a);

            const vmode: u32 = if (rows_m <= 16) 1 else 0;
            try k.routePlanBuckets(stream, nc.kernels.Ref.fromBuf(d_tids), nc.kernels.Ref.fromBuf(d_slots), nc.kernels.Ref.fromBuf(d_nslots), nc.kernels.Ref.fromBuf(d_pairs), nc.kernels.Ref.fromBuf(d_where), nc.kernels.Ref.fromBuf(d_tiles), .{ .pairs = pairs, .experts = E, .I = I, .L = L, .b_stride = bstr, .verify_mode = vmode });
            if (vmode == 1) {
                const max_s = @min(E, pairs);
                const max_m5 = @min(E, pairs / 5);
                try k.xpW1Rp4(stream, nc.kernels.Ref.fromBuf(d_x), nc.kernels.Ref.fromBuf(d_tbl), nc.kernels.Ref.fromBuf(d_slots), nc.kernels.Ref.fromBuf(d_nslots), nc.kernels.Ref.fromBuf(d_pairs), nc.kernels.Ref.fromBuf(d_act_mma), max_s, up_a, true);
                try k.xpW1MmaBucket(stream, 0, nc.kernels.Ref.fromBuf(d_x), nc.kernels.Ref.fromBuf(d_tbl), nc.kernels.Ref.fromBuf(d_tiles), nc.kernels.Ref.fromBuf(d_nslots), nc.kernels.Ref.fromBuf(d_pairs), nc.kernels.Ref.fromBuf(d_act_mma), max_m5, up_a);
                try k.xpW2Rp4(stream, nc.kernels.Ref.fromBuf(d_act_mma), nc.kernels.Ref.fromBuf(d_tbl), nc.kernels.Ref.fromBuf(d_slots), nc.kernels.Ref.fromBuf(d_nslots), nc.kernels.Ref.fromBuf(d_pairs), nc.kernels.Ref.fromBuf(d_out_mma), max_s, dn_a, true);
                try k.xpW2MmaBucket(stream, 0, nc.kernels.Ref.fromBuf(d_act_mma), nc.kernels.Ref.fromBuf(d_tbl), nc.kernels.Ref.fromBuf(d_tiles), nc.kernels.Ref.fromBuf(d_nslots), nc.kernels.Ref.fromBuf(d_out_mma), max_m5, dn_a);
            } else {
                try k.xpGatherX(stream, nc.kernels.Ref.fromBuf(d_x), nc.kernels.Ref.fromBuf(d_pairs), nc.kernels.Ref.fromBuf(d_out_mma), up_a);
                const max_t = [3]u32{ @min(E, pairs), @min(E, pairs / 17), pairs / 33 };
                inline for (0..3) |b| try k.xpW1MmaBucket(stream, b, nc.kernels.Ref.fromBuf(d_out_mma), nc.kernels.Ref.fromBuf(d_tbl), nc.kernels.Ref.fromBuf(d_tiles).at(b * bstr * 16), nc.kernels.Ref.fromBuf(d_nslots), null, nc.kernels.Ref.fromBuf(d_act_mma), max_t[b], up_a);
                inline for (0..3) |b| try k.xpW2MmaBucket(stream, b, nc.kernels.Ref.fromBuf(d_act_mma), nc.kernels.Ref.fromBuf(d_tbl), nc.kernels.Ref.fromBuf(d_tiles).at(b * bstr * 16), nc.kernels.Ref.fromBuf(d_nslots), nc.kernels.Ref.fromBuf(d_out_mma), max_t[b], dn_a);
            }
            try k.xpCombineNorm(stream, nc.kernels.Ref.fromBuf(d_out_mma), nc.kernels.Ref.fromBuf(d_where), nc.kernels.Ref.fromBuf(d_tw), nc.kernels.Ref.fromBuf(d_nw), nc.kernels.Ref.fromBuf(d_yn_mma), cb_a);
            try stream.synchronize();

            const yr = try gpa.alloc(u16, rows_m * L);
            defer gpa.free(yr);
            const ym = try gpa.alloc(u16, rows_m * L);
            defer gpa.free(ym);
            const yr_f = try gpa.alloc(f32, rows_m * L);
            defer gpa.free(yr_f);
            try d_yn_ref.download(0, std.mem.sliceAsBytes(yr));
            try d_yn_mma.download(0, std.mem.sliceAsBytes(ym));
            for (yr, yr_f) |b, *f| f.* = bf16ToF32(b);
            const py = compareBf16ToF32(ym, yr_f);
            std.debug.print("  MXFP4 95B-geom MMA vs RP4 (rows={d:<2} vmode={d}): cos={d:.6} (max={d:.4})\n", .{
                rows_m, vmode, py.cos, py.max_abs,
            });
            if (py.cos < 0.999) return error.SelfTestFailed;
        }
    }

    try @import("selftest_cuda_prefill.zig").run(gpa, d, stream, k, &rng);
    try @import("selftest_cuda_det.zig").run(gpa, d, stream, k, &rng);
    try @import("selftest_cuda_exl3.zig").run(gpa, d, stream, k, &rng);

    std.debug.print("=== ALL SYNTHETIC KERNEL SELF-TESTS PASSED! ===\n", .{});
}
