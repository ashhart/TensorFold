//! Synthetic DSA BF16-MMA and GDP Chunkwise MMA prefill parity self-tests for NemoChonk CUDA.
const std = @import("std");
const cuda = @import("cuda");
const nc = @import("nemochonk_cuda");
const selftest = @import("selftest_cuda.zig");

const bf16ToF32 = selftest.bf16ToF32;
const compareF32 = selftest.compareF32;
const compareBf16ToF32 = selftest.compareBf16ToF32;

pub fn run(
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    stream: cuda.Stream,
    k: *const nc.kernels.Kernels,
    rng: *std.Random,
) !void {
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
        const da = nc.kernels.DsaArgs{ .rows = rows_d, .slot_keys = rows_d, .topk = 2048, .use_sparse = 0, .splits = 1, .qkv_stride = stride_d, .has_ix = 0 };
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
        const gw = nc.kernels.GdpWeights{ .conv_q = d_cw.ptr, .conv_k = d_cw.ptr, .conv_v = d_cw.ptr, .A_log = d_small.ptr, .dt_bias = d_small.ptr, .o_norm = d_small.ptr };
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
        const ca_info = nc.round.gdpChunkArgs(rows_g, 0, 1e-5, 24);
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
        std.debug.print("  GDP ChunkMMA vs Seq (64 tok): out_cos={d:.6} (max={d:.5}), state_cos={d:.6} (max={d:.5})\n", .{ p_gdp.cos, p_gdp.max_abs, p_state.cos, p_state.max_abs });
        if (p_gdp.cos < 0.999 or p_state.cos < 0.999) return error.SelfTestFailed;
    }
}
