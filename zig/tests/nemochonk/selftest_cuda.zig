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
pub fn runKernelSelfTest(gpa: std.mem.Allocator, d: *const cuda.Driver, stream: cuda.Stream, k: *const nc.kernels.Kernels) !void {
    std.debug.print("\n=== NemoChonk Exact BF16 CUDA SM12.1 Synthetic Kernel Self-Test (cuBLAS={}) ===\n", .{k.cublas != null});
    var prng = std.Random.DefaultPrng.init(42);
    const rng = prng.random();

    // 1. Test BF16 GEMV (r=1,2,3,4,5,8), bit-exact r1==r4, fused lmheadArgmaxR1, and cuBLAS/MMA on K=256 and.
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

        // Test fused FP32-accumulating MMA vs GEMV r=4 on M=64, clamp_scale=16.0 (exact 0-ULP witness + seam).
        if (K == 1024) {
            var d_y_bf = try cuda.DeviceBuffer.alloc(d, M * N * 2);
            defer d_y_bf.free();
            var d_y_ref = try cuda.DeviceBuffer.alloc(d, 4 * N * 2);
            defer d_y_ref.free();
            const got_bf = try gpa.alloc(u16, 4 * N);
            defer gpa.free(got_bf);
            const ref_bf = try gpa.alloc(u16, 4 * N);
            defer gpa.free(ref_bf);

            // Deterministic witness: dot = 1.0 + 3/256 = 1.01171875 must yield exact 0x3f82 (never 0x3f84).
            const h_wx = try gpa.alloc(u16, M * K);
            defer gpa.free(h_wx);
            const h_ww = try gpa.alloc(u16, N * K);
            defer gpa.free(h_ww);
            @memset(h_wx, 0);
            @memset(h_ww, 0);
            for (0..M) |r| {
                h_wx[r * K + 0] = 0x3f80;
                h_wx[r * K + 1] = 0x3c40;
            }
            for (0..N) |n| {
                h_ww[n * K + 0] = 0x3f80;
                h_ww[n * K + 1] = 0x3f80;
            }
            var d_wx = try cuda.DeviceBuffer.alloc(d, M * K * 2);
            defer d_wx.free();
            var d_ww = try cuda.DeviceBuffer.alloc(d, N * K * 2);
            defer d_ww.free();
            try d_wx.upload(0, std.mem.sliceAsBytes(h_wx));
            try d_ww.upload(0, std.mem.sliceAsBytes(h_ww));
            const dw_wit = nc.kernels.DenseWeight{ .bf16 = .{ .w = nc.kernels.Ref.fromBuf(d_ww), .N = N, .K = K } };
            try k.dense(stream, nc.kernels.Ref.fromBuf(d_wx), dw_wit, nc.kernels.Ref.fromBuf(d_y_bf), false, .{
                .K = K,
                .N = N,
                .rows = M,
                .x_stride = K,
                .y_stride = N,
                .clamp_scale = 16.0,
            });
            try k.dense(stream, nc.kernels.Ref.fromBuf(d_wx), dw_wit, nc.kernels.Ref.fromBuf(d_y_ref), false, .{
                .K = K,
                .N = N,
                .rows = 4,
                .x_stride = K,
                .y_stride = N,
                .clamp_scale = 16.0,
            });
            try stream.synchronize();
            try d_y_bf.download(0, std.mem.sliceAsBytes(got_bf));
            try d_y_ref.download(0, std.mem.sliceAsBytes(ref_bf));
            const wit_exact = std.mem.eql(u16, got_bf, ref_bf) and got_bf[0] == 0x3f82;
            std.debug.print("  BF16 MMA+clampedReLU2 exact witness (0x3f82): got=0x{x:0>4} ref=0x{x:0>4} exact={}\n", .{ got_bf[0], ref_bf[0], wit_exact });
            if (!wit_exact) return error.SelfTestFailed;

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
            const ref_f = try gpa.alloc(f32, 4 * N);
            defer gpa.free(ref_f);
            try d_y_bf.download(0, std.mem.sliceAsBytes(got_bf));
            try d_y_ref.download(0, std.mem.sliceAsBytes(ref_bf));
            var max_ulp: u16 = 0;
            for (got_bf, ref_bf, ref_f) |gb, rb, *f| {
                f.* = bf16ToF32(rb);
                const ulp: u16 = if (gb >= rb) gb - rb else rb - gb;
                if (ulp > max_ulp) max_ulp = ulp;
            }
            const pc = compareBf16ToF32(got_bf, ref_f);
            std.debug.print("  BF16 MMA+clampedReLU2 M=64 vs GEMV: cos={d:.6}, max_abs={d:.5}, max_ulp={d}\n", .{ pc.cos, pc.max_abs, max_ulp });
            if (pc.cos < 0.99999 or max_ulp > 1) return error.SelfTestFailed;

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
            for ([_]u32{ 1, 3, 4, 5, 8 }) |rows| {
                try k.dense(stream, nc.kernels.Ref.fromBuf(d_x), dw_lbf, nc.kernels.Ref.fromBuf(d_y), true, .{ .K = K, .N = N, .rows = rows, .x_stride = K, .y_stride = N });
                try stream.synchronize();
                try d_y.download(0, std.mem.sliceAsBytes(h_y[0 .. rows * N]));
                var md: f32 = 0;
                for (h_y[0..N], h_r1) |a_v, b_v| md = @max(md, @abs(a_v - b_v));
                if (rows == 1 or rows == 4) std.debug.print("  LBF11 GEMV r={d} vs BF16 r=1 max_abs={d:.7}\n", .{ rows, md });
                if (md != 0.0) return error.SelfTestFailed;
            }
            _ = try k.lmheadArgmaxR1(stream, nc.kernels.Ref.fromBuf(d_x), dw_lbf, null, null, nc.kernels.Ref.fromBuf(d_parts), nc.kernels.Ref.fromBuf(d_tok), da1);
            try stream.synchronize();
            var t_lbf: u32 = 0;
            try d_tok.download(0, std.mem.asBytes(&t_lbf));
            std.debug.print("  LBF11 lmheadArgmaxR1: ref={d}, lbf11={d}\n", .{ t_ref, t_lbf });
            if (t_lbf != t_ref) return error.SelfTestFailed;

            // Test nc_draft_top4_softmax against CPU reference softmax top-4.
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

    // 2. Test DSA Tiled BF16-MMA Prefill vs Direct MQA (rows = 64, exact BF16 KV).
    {
        const rows_d: u32 = 64;
        const stride_d: u32 = 4608;
        const h_qkv = try gpa.alloc(u16, rows_d * stride_d);
        defer gpa.free(h_qkv);
        for (h_qkv) |*v| v.* = @truncate(@as(u32, @bitCast((rng.float(f32) - 0.5) * 1.5)) >> 16);
        var d_qkv = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(h_qkv));
        defer d_qkv.free();
        var d_kv = try cuda.DeviceBuffer.alloc(d, rows_d * 1024);
        defer d_kv.free();
        var d_ix = try cuda.DeviceBuffer.alloc(d, rows_d * 132);
        defer d_ix.free();
        var d_tk = try cuda.DeviceBuffer.alloc(d, rows_d * 4);
        defer d_tk.free();
        var d_out_dir = try cuda.DeviceBuffer.alloc(d, rows_d * 4096 * 2);
        defer d_out_dir.free();
        var d_out_mma = try cuda.DeviceBuffer.alloc(d, rows_d * 4096 * 2);
        defer d_out_mma.free();

        const mr = try gpa.alloc(nc.kernels.DsaRow, rows_d);
        defer gpa.free(mr);
        for (mr, 0..) |*m, i| m.* = .{ .slot = 0, .pos = @intCast(i) };
        var d_mr = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(mr));
        defer d_mr.free();

        const da = nc.kernels.DsaArgs{
            .rows = rows_d,
            .slot_keys = rows_d,
            .topk = 2048,
            .use_sparse = 0,
            .splits = 1,
            .qkv_stride = stride_d,
            .has_ix = 0,
        };
        try k.dsaKvIxWrite(stream, nc.kernels.Ref.fromBuf(d_qkv), nc.kernels.Ref.fromBuf(d_kv), nc.kernels.Ref.fromBuf(d_qkv), nc.kernels.Ref.fromBuf(d_qkv), nc.kernels.Ref.fromBuf(d_ix), nc.kernels.Ref.fromBuf(d_mr), da);
        try k.dsaMqaDirect(stream, nc.kernels.Ref.fromBuf(d_qkv), nc.kernels.Ref.fromBuf(d_kv), nc.kernels.Ref.fromBuf(d_mr), nc.kernels.Ref.fromBuf(d_tk), nc.kernels.Ref.fromBuf(d_out_dir), da);
        try k.dsaMqaPrefillMma(stream, nc.kernels.Ref.fromBuf(d_qkv), nc.kernels.Ref.fromBuf(d_kv), nc.kernels.Ref.fromBuf(d_mr), nc.kernels.Ref.fromBuf(d_tk), nc.kernels.Ref.fromBuf(d_out_mma), da);
        try stream.synchronize();

        const h_dir = try gpa.alloc(u16, rows_d * 4096);
        defer gpa.free(h_dir);
        const h_mma = try gpa.alloc(u16, rows_d * 4096);
        defer gpa.free(h_mma);
        const h_dir_f = try gpa.alloc(f32, rows_d * 4096);
        defer gpa.free(h_dir_f);
        try d_out_dir.download(0, std.mem.sliceAsBytes(h_dir));
        try d_out_mma.download(0, std.mem.sliceAsBytes(h_mma));
        for (h_dir, h_dir_f) |b, *f| f.* = bf16ToF32(b);
        const p_dsa = compareBf16ToF32(h_mma, h_dir_f);
        std.debug.print("  DSA Prefill MMA vs Direct (64 tok): cos={d:.6}, max_abs={d:.5}\n", .{ p_dsa.cos, p_dsa.max_abs });
        if (p_dsa.cos < 0.9999) return error.SelfTestFailed;
    }

    // 3. Test GDP Chunkwise MMA vs Sequential GDP (rows = 64).
    {
        const rows_g: u32 = 64;
        const stride_g: u32 = 18528;
        var c = nc.config.Config{};
        c.num_gdp = 1;
        c.num_dsa = 0;
        var st_seq = try nc.state.State.init(gpa, d, c, .{ .slots = 1, .log_rows = 4, .max_ctx = 128 }, false);
        defer st_seq.deinit();
        var st_chk = try nc.state.State.init(gpa, d, c, .{ .slots = 1, .log_rows = 4, .max_ctx = 128 }, false);
        defer st_chk.deinit();

        const h_qkvg = try gpa.alloc(u16, rows_g * stride_g);
        defer gpa.free(h_qkvg);
        for (h_qkvg) |*v| v.* = @truncate(@as(u32, @bitCast((rng.float(f32) - 0.5) * 1.0)) >> 16);
        var d_qkvg_seq = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(h_qkvg));
        defer d_qkvg_seq.free();
        var d_qkvg_chk = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(h_qkvg));
        defer d_qkvg_chk.free();

        const h_cw = try gpa.alloc(u16, 9216 * 4);
        defer gpa.free(h_cw);
        for (h_cw) |*v| v.* = @truncate(@as(u32, @bitCast((rng.float(f32) - 0.5) * 0.5)) >> 16);
        var d_cw = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(h_cw));
        defer d_cw.free();
        const h_small = try gpa.alloc(u16, 1536);
        defer gpa.free(h_small);
        for (h_small) |*v| v.* = @truncate(@as(u32, @bitCast(@as(f32, 0.5))) >> 16);
        var d_small = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(h_small));
        defer d_small.free();

        const gw = nc.kernels.GdpWeights{
            .conv_q = d_cw.ptr,
            .conv_k = d_cw.ptr,
            .conv_v = d_cw.ptr,
            .A_log = d_small.ptr,
            .dt_bias = d_small.ptr,
            .o_norm = d_small.ptr,
        };
        var d_gb = try cuda.DeviceBuffer.alloc(d, rows_g * 24 * 4 * 4);
        defer d_gb.free();
        var d_u = try cuda.DeviceBuffer.alloc(d, rows_g * 1536 * 4);
        defer d_u.free();
        var d_y_seq = try cuda.DeviceBuffer.alloc(d, rows_g * 1536 * 2);
        defer d_y_seq.free();
        var d_y_chk = try cuda.DeviceBuffer.alloc(d, rows_g * 1536 * 2);
        defer d_y_chk.free();
        const gseg = [_]nc.kernels.GdpSeg{.{ .first = 0, .rows = rows_g, .kept = 0, .flags = nc.kernels.seg_commit, .slot = 0 }};
        var d_gseg = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(&gseg));
        defer d_gseg.free();

        try k.gdpRound(stream, nc.kernels.Ref.fromBuf(d_qkvg_seq), nc.kernels.Ref.fromBuf(d_gb), nc.kernels.Ref.fromBuf(d_u), nc.kernels.Ref.fromBuf(d_small), nc.kernels.Ref.fromBuf(d_y_seq), nc.kernels.Ref.fromBuf(d_gseg), 1, rows_g, st_seq.gdpState(0, 0), gw, .{ .log_rows = 4, .eps = 1e-5 });
        const ca_info = nc.round.gdpChunkArgs(rows_g, 0, 1e-5);
        var d_scr = try cuda.DeviceBuffer.alloc(d, @intCast(ca_info.total_bytes));
        defer d_scr.free();
        try k.gdpChunkMma(stream, nc.kernels.Ref.fromBuf(d_qkvg_chk), nc.kernels.Ref.fromBuf(d_scr), nc.kernels.Ref.fromBuf(d_u), nc.kernels.Ref.fromBuf(d_small), nc.kernels.Ref.fromBuf(d_y_chk), st_chk.gdpState(0, 0), gw, ca_info.args);
        try stream.synchronize();

        const out_seq = try gpa.alloc(u16, rows_g * 1536);
        defer gpa.free(out_seq);
        const out_chk = try gpa.alloc(u16, rows_g * 1536);
        defer gpa.free(out_chk);
        try d_y_seq.download(0, std.mem.sliceAsBytes(out_seq));
        try d_y_chk.download(0, std.mem.sliceAsBytes(out_chk));

        const out_seq_f = try gpa.alloc(f32, rows_g * 1536);
        defer gpa.free(out_seq_f);
        for (out_seq, out_seq_f) |b, *f| f.* = bf16ToF32(b);
        const p_gdp = compareBf16ToF32(out_chk, out_seq_f);

        const s_seq = try gpa.alloc(f32, 24 * 64 * 128);
        defer gpa.free(s_seq);
        const s_chk = try gpa.alloc(f32, 24 * 64 * 128);
        defer gpa.free(s_chk);
        try st_seq.gdp[0].S.download(0, std.mem.sliceAsBytes(s_seq));
        try st_chk.gdp[0].S.download(0, std.mem.sliceAsBytes(s_chk));
        const p_state = compareF32(s_chk, s_seq);
        std.debug.print("  GDP ChunkMMA vs Seq (64 tok): out_cos={d:.6} (max={d:.5}), state_cos={d:.6} (max={d:.5})\n", .{
            p_gdp.cos, p_gdp.max_abs, p_state.cos, p_state.max_abs,
        });
        if (p_gdp.cos < 0.999 or p_state.cos < 0.999) return error.SelfTestFailed;
    }

    std.debug.print("=== ALL SYNTHETIC KERNEL SELF-TESTS PASSED! ===\n", .{});
}
