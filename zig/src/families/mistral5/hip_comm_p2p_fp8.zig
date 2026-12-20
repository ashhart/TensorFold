//! Mistral 5 HIP TP2 64-CU FP8 P2P-VRAM Ring AllReduce & 2-chunk overlapped i8w32 prefill P2P (Wave 18B/22D).
const std = @import("std");
const types = @import("hip_types.zig");
const comm_p2p = @import("hip_comm_p2p.zig");
const ops_w15 = @import("hip_ops_w15.zig");

pub const p2p_fp8_ring_slots: usize = 2;
pub const p2p_fp8_flag_base: usize = 1056;
pub const p2p_fp8_cus: u32 = 64;

pub fn p2pFp8PackBytes(rows: usize, cols: usize, lat: usize) usize {
    const a = std.mem.alignForward(usize, rows * cols, 16) + rows * 4;
    return if (lat == 0) a else std.mem.alignForward(usize, a, 16) + std.mem.alignForward(usize, rows * lat, 16) + rows * 4;
}

pub fn splitOverlappedHalfRows(rows: i32) struct { r0: i32, r1: i32 } {
    const r0_i: i32 = @divTrunc(rows, 2) & ~@as(i32, 127);
    const r0: i32 = if (r0_i >= 128 and rows - r0_i >= 128) r0_i else @divTrunc(rows, 2);
    return .{ .r0 = r0, .r1 = rows - r0 };
}

pub fn canOverlapI8W32Ar(eng: anytype, lin: types.LinearWeight, rows: i32, K: i32) bool {
    if (eng.world != 2 or !eng.p2p_enabled or !eng.policy.w15_i8 or rows < 256) return false;
    if (lin.i8w32_w == 0 or lin.i8w32_scales == 0 or K < 32 or (K & 31) != 0) return false;
    const rk0 = &eng.ranks[0];
    if (rk0.exl3_w_scratch == 0 or rk0.exl3_dense_xq == 0 or rk0.exl3_dense_xsc == 0) return false;
    if (rk0.fp8_ar_send == 0 or rk0.fp8_ar_recv == 0 or rk0.comm_stream == null) return false;
    if (rk0.k.w15.i8w32_dequant_to_fp8 == null or rk0.k.w15.fp8_wmma_gemm == null) return false;
    const dim_u: usize = eng.cfg.dim;
    const rows_u: usize = @intCast(rows);
    const w_fp8_b: usize = std.mem.alignForward(usize, dim_u * @as(usize, @intCast(K)), 256);
    return w_fp8_b + dim_u * 4 <= rk0.exl3_w_scratch_bytes and rows_u * dim_u > 65536;
}

pub fn canOverlapOutAr(eng: anytype, lin: types.LinearWeight, rows: i32, K: i32) bool {
    return comm_p2p.canOverlapExl3Ar(eng, lin, rows, K) or canOverlapI8W32Ar(eng, lin, rows, K);
}

pub fn runOutAndArWideWriteOverlapped(eng: anytype, li: usize, kind: comm_p2p.Exl3OutKind, rows: i32, K: i32, read_li: ?usize, read_kind: u8) !bool {
    const lin0 = switch (kind) {
        .dense_w2 => eng.ranks[0].layers[li].dense_ffn.w2,
        .shared_w2_plus_routed => eng.ranks[0].layers[li].moe.shared_w2,
        .gdp_wo => eng.ranks[0].layers[li].gdp.wo,
        .mqa_wo => eng.ranks[0].layers[li].mqa.wo,
    };
    if (canOverlapI8W32Ar(eng, lin0, rows, K)) {
        return runI8W32OutAndArWideWriteOverlapped(eng, li, kind, rows, K, read_li, read_kind);
    }
    return comm_p2p.runExl3OutAndArWideWriteOverlapped(eng, li, kind, rows, K, read_li, read_kind);
}

/// 2-half row-pipelined i8w32->FP8 WMMA output + SDMA FP8 P2P AR + fused wide_write/read_norm/quant.
pub fn runI8W32OutAndArWideWriteOverlapped(
    eng: anytype,
    li: usize,
    kind: comm_p2p.Exl3OutKind,
    rows: i32,
    K: i32,
    read_li: ?usize,
    read_kind: u8,
) !bool {
    const dim_u: usize = eng.cfg.dim;
    const dim: i32 = @intCast(dim_u);
    const k_u: usize = @intCast(K);
    const split = splitOverlappedHalfRows(rows);
    const r0 = split.r0;
    const r1 = split.r1;
    const r0_u: usize = @intCast(r0);
    const r1_u: usize = @intCast(r1);
    const pack0: usize = std.mem.alignForward(usize, r0_u * dim_u, 16) + r0_u * 4;
    const off1: usize = std.mem.alignForward(usize, pack0, 16);
    const pack1: usize = std.mem.alignForward(usize, r1_u * dim_u, 16) + r1_u * 4;
    const w_fp8_b: usize = std.mem.alignForward(usize, dim_u * k_u, 256);
    const r0_rk = &eng.ranks[0];
    const r1_rk = &eng.ranks[1];
    const add_routed = (kind == .shared_w2_plus_routed);
    const is_ffn = (kind == .dense_w2 or kind == .shared_w2_plus_routed);
    const dim_sh: i32 = @divExact(dim, @as(i32, @intCast(r0_rk.dims.world)));
    const dim_sh_u: usize = @intCast(dim_sh);
    const grid_n: u32 = @intCast(@divTrunc(dim + 255, 256));

    // Phase 1: quant all rows (reusing fused dense_xq when already valid), dequant W once, Half 0 GEMM + FP8 pack.
    for (eng.ranks, 0..) |*rk, ri| {
        try eng.hip.setDevice(rk.device_id);
        const lin = switch (kind) {
            .dense_w2 => rk.layers[li].dense_ffn.w2,
            .shared_w2_plus_routed => rk.layers[li].moe.shared_w2,
            .gdp_wo => rk.layers[li].gdp.wo,
            .mqa_wo => rk.layers[li].mqa.wo,
        };
        const in_buf: u64 = switch (kind) {
            .dense_w2, .shared_w2_plus_routed => rk.dense_inter,
            .gdp_wo => rk.gdp_norm_out,
            .mqa_wo => rk.mqa_out,
        };
        const out_buf: u64 = if (is_ffn) rk.ffn_out else rk.mixer_out;
        var pxq = rk.exl3_dense_xq;
        var pxsc = rk.exl3_dense_xsc;
        var pr_all = rows;
        var pk = K;
        if (!rk.hasDenseQuant(in_buf, 1, rows, K)) {
            var px = in_buf;
            var q_args = [_]?*anyopaque{ &px, &pxq, &pxsc, &pr_all, &pk };
            try eng.hip.launchOn(rk.stream, rk.k.w15.quant_bf16_to_fp8_row, .{ @intCast(rows), 1, 1 }, .{ 256, 1, 1 }, 0, &q_args);
            rk.setDenseQuant(in_buf, 1, rows, K);
        }
        var pw_i8 = lin.i8w32_w;
        var pws_f16 = lin.i8w32_scales;
        var pw_fp8 = rk.exl3_w_scratch;
        var pw_rsc = rk.exl3_w_scratch + w_fp8_b;
        var pn = dim;
        var d_args = [_]?*anyopaque{ &pw_i8, &pws_f16, &pw_fp8, &pw_rsc, &pn, &pk };
        try eng.hip.launchOn(rk.stream, rk.k.w15.i8w32_dequant_to_fp8, .{ @intCast(@divTrunc(dim + 3, 4)), 1, 1 }, .{ 128, 1, 1 }, 0, &d_args);
        var py0 = out_buf;
        var pyd: i32 = 1;
        var pr0 = r0;
        var g0_args = [_]?*anyopaque{ &pw_fp8, &pw_rsc, &pxq, &pxsc, &py0, &pyd, &pr0, &pn, &pk };
        try eng.hip.launchOn(rk.stream, rk.k.w15.fp8_wmma_gemm, .{ grid_n, @intCast(@divTrunc(r0 + 127, 128)), 1 }, .{ 256, 1, 1 }, 0, &g0_args);
        if (add_routed) {
            const col_off: i32 = @as(i32, @intCast(rk.dims.rank)) * dim_sh;
            var pdst = out_buf; var psrc = rk.routed_out; var pfc = dim; var pco = col_off; var psc = dim_sh;
            const tot0: i64 = @as(i64, r0) * dim_sh;
            var a0_args = [_]?*anyopaque{ &pdst, &psrc, &pr0, &pfc, &pco, &psc };
            try eng.hip.launchOn(rk.stream, rk.k.add_bf16_col_slice, .{ @intCast(@divTrunc(tot0 + 255, 256)), 1, 1 }, .{ 256, 1, 1 }, 0, &a0_args);
        }
        var psrc0 = out_buf; var pdst0 = rk.fp8_ar_send; var pc = dim;
        var pk0_args = [_]?*anyopaque{ &psrc0, &pdst0, &pr0, &pc };
        try eng.hip.launchOn(rk.stream, rk.k.bf16_to_fp8_pack, .{ @intCast(r0_u), 1, 1 }, .{ 256, 1, 1 }, 0, &pk0_args);
        try eng.hip.recordEvent(if (ri == 0) r0_rk.p2p_ev_ready else r1_rk.p2p_ev_ready, rk.stream);
    }

    // Phase 2: launch Half 0 bidirectional SDMA P2P on comm_stream (channel 0).
    try comm_p2p.launchFp8P2pHalfCopy(eng, 0, 0, pack0);

    // Phase 3: OVERLAPPED Half 1 GEMM (reuses dequantized W in exl3_w_scratch!) + optional addRouted + FP8 pack.
    for (eng.ranks, 0..) |*rk, ri| {
        try eng.hip.setDevice(rk.device_id);
        const out_buf: u64 = if (is_ffn) rk.ffn_out else rk.mixer_out;
        var pw_fp8 = rk.exl3_w_scratch;
        var pw_rsc = rk.exl3_w_scratch + w_fp8_b;
        var pxq1 = rk.exl3_dense_xq + r0_u * k_u;
        var pxsc1 = rk.exl3_dense_xsc + r0_u * 4;
        var py1 = out_buf + r0_u * dim_u * 2;
        var pyd: i32 = 1; var pr1 = r1; var pn = dim; var pk = K;
        var g1_args = [_]?*anyopaque{ &pw_fp8, &pw_rsc, &pxq1, &pxsc1, &py1, &pyd, &pr1, &pn, &pk };
        try eng.hip.launchOn(rk.stream, rk.k.w15.fp8_wmma_gemm, .{ grid_n, @intCast(@divTrunc(r1 + 127, 128)), 1 }, .{ 256, 1, 1 }, 0, &g1_args);
        if (add_routed) {
            const col_off: i32 = @as(i32, @intCast(rk.dims.rank)) * dim_sh;
            var pdst = py1; var psrc = rk.routed_out + r0_u * dim_sh_u * 2; var pfc = dim; var pco = col_off; var psc = dim_sh;
            const tot1: i64 = @as(i64, r1) * dim_sh;
            var a1_args = [_]?*anyopaque{ &pdst, &psrc, &pr1, &pfc, &pco, &psc };
            try eng.hip.launchOn(rk.stream, rk.k.add_bf16_col_slice, .{ @intCast(@divTrunc(tot1 + 255, 256)), 1, 1 }, .{ 256, 1, 1 }, 0, &a1_args);
        }
        var psrc1 = py1; var pdst1 = rk.fp8_ar_send + off1; var pc = dim;
        var pk1_args = [_]?*anyopaque{ &psrc1, &pdst1, &pr1, &pc };
        try eng.hip.launchOn(rk.stream, rk.k.bf16_to_fp8_pack, .{ @intCast(r1_u), 1, 1 }, .{ 256, 1, 1 }, 0, &pk1_args);
        try eng.hip.recordEvent(if (ri == 0) r0_rk.p2p_ev_ready_b else r1_rk.p2p_ev_ready_b, rk.stream);
    }

    // Phase 4: launch Half 1 bidirectional SDMA P2P on comm_stream (channel 1).
    try comm_p2p.launchFp8P2pHalfCopy(eng, 1, off1, pack1);

    // Phase 5: wait Half 0 SDMA and run Half 0 wres+norm+quant OVERLAPPED with Half 1 SDMA.
    try comm_p2p.waitFp8P2pChannel(eng, 0);
    for (eng.ranks) |*rk| {
        try eng.hip.setDevice(rk.device_id);
        const out_buf: u64 = if (is_ffn) rk.ffn_out else rk.mixer_out;
        try comm_p2p.fp8PeerAddWideWriteReadNormAt(eng, rk, out_buf, 0, 0, li, is_ffn, read_li, read_kind, r0, rows);
    }
    // Phase 6: wait Half 1 SDMA and run Half 1 wres+norm+quant (completing fused dense_xq for all rows).
    try comm_p2p.waitFp8P2pChannel(eng, 1);
    for (eng.ranks) |*rk| {
        try eng.hip.setDevice(rk.device_id);
        const out_buf: u64 = if (is_ffn) rk.ffn_out else rk.mixer_out;
        try comm_p2p.fp8PeerAddWideWriteReadNormAt(eng, rk, out_buf, r0_u, off1, li, is_ffn, read_li, read_kind, r1, rows);
    }
    return read_kind != 0;
}

pub fn canUseP2pFp8Prefill(eng: anytype, rows: i32, cols: i32, lat: i32) bool {
    if (eng.world != 2 or !eng.p2p_enabled or eng.ranks[0].p2p_fp8_ring == 0 or eng.ranks[0].p2p_in_flag == 0) return false;
    if (rows < @as(i32, @intCast(p2p_fp8_cus)) or cols <= 0 or cols > 6144 or (cols & 7) != 0 or lat < 0 or (lat & 7) != 0) return false;
    return p2pFp8PackBytes(@intCast(rows), @intCast(cols), @intCast(lat)) <= eng.p2p_fp8_slot_bytes;
}

pub fn launchP2pFp8ArWres(eng: anytype, rows: i32, bufs: [2]u64, write_li: usize, write_is_ffn: bool, read_li: ?usize, read_kind: u8) !void {
    const si: usize = eng.p2p_fp8_seq & (p2p_fp8_ring_slots - 1);
    eng.p2p_fp8_seq +%= 1;
    const sb = eng.p2p_fp8_slot_bytes;
    const foff = si * comm_p2p.p2p_flag_stride + p2p_fp8_flag_base * 4;
    var pr = rows;
    var pnres: i32 = @intCast(eng.cfg.wide_residual.num_residuals);
    var pdim: i32 = @intCast(eng.cfg.dim);
    var pmf: f32 = eng.cfg.wide_residual.max_forget;
    var peps: f32 = eng.cfg.norm_eps;
    for (eng.ranks, 0..) |*rk, ri| {
        const peer = &eng.ranks[1 - ri];
        try eng.hip.setDevice(rk.device_id);
        const wconn = if (write_is_ffn) rk.layers[write_li].ffn_conn else rk.layers[write_li].attn_conn;
        var pbuf = bufs[ri];
        var ppeer = peer.p2p_fp8_ring + si * sb;
        var ploc = rk.p2p_fp8_ring + si * sb;
        var prf = peer.p2p_in_flag + foff;
        var plf = rk.p2p_in_flag + foff;
        var pls = rk.p2p_seq + foff;
        var pst = rk.streams;
        var pwl = wconn.write_logit;
        var prl_w = wconn.retention_logit;
        const rn = comm_p2p.selectReadNorm(rk, read_li, read_kind);
        var prl_r = rn.rl;
        var pnw = rn.nw;
        var pout = rn.out;
        var args = [_]?*anyopaque{ &pbuf, &ppeer, &ploc, &prf, &plf, &pls, &pst, &pwl, &prl_w, &prl_r, &pnw, &pout, &pr, &pnres, &pdim, &pmf, &peps };
        try eng.hip.launchOn(rk.stream, rk.k.w15.p2p_fp8_ar_wres, .{ p2p_fp8_cus, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
        if (pout != 0 and pout == rk.dense_q_src) rk.clearDenseQuant();
    }
}

pub fn launchP2pFp8ArPairWres(eng: anytype, rows: i32, li: usize, lat: i32) !void {
    const si: usize = eng.p2p_fp8_seq & (p2p_fp8_ring_slots - 1);
    eng.p2p_fp8_seq +%= 1;
    const sb = eng.p2p_fp8_slot_bytes;
    const foff = si * comm_p2p.p2p_flag_stride + p2p_fp8_flag_base * 4;
    var pr = rows;
    var pdim: i32 = @intCast(eng.cfg.dim);
    var plat = lat;
    var pnres: i32 = @intCast(eng.cfg.wide_residual.num_residuals);
    var pmf: f32 = eng.cfg.wide_residual.max_forget;
    var peps: f32 = eng.cfg.norm_eps;
    for (eng.ranks, 0..) |*rk, ri| {
        const peer = &eng.ranks[1 - ri];
        try eng.hip.setDevice(rk.device_id);
        const l = &rk.layers[li];
        var pba = rk.mixer_out;
        var pbb = rk.latent_out;
        var ppeer = peer.p2p_fp8_ring + si * sb;
        var ploc = rk.p2p_fp8_ring + si * sb;
        var prf = peer.p2p_in_flag + foff;
        var plf = rk.p2p_in_flag + foff;
        var pls = rk.p2p_seq + foff;
        var pst = rk.streams;
        var pwl = l.attn_conn.write_logit;
        var prl_w = l.attn_conn.retention_logit;
        var prl_r = l.ffn_conn.read_logit;
        var pnw = l.ffn_norm;
        var pout = rk.ffn_in;
        var args = [_]?*anyopaque{ &pba, &pbb, &ppeer, &ploc, &prf, &plf, &pls, &pst, &pwl, &prl_w, &prl_r, &pnw, &pout, &pr, &pdim, &plat, &pnres, &pmf, &peps };
        try eng.hip.launchOn(rk.stream, rk.k.w15.p2p_fp8_ar_pair_wres, .{ p2p_fp8_cus, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
        if (pout == rk.dense_q_src) rk.clearDenseQuant();
    }
}

pub fn launchP2pFp8ArBf16(eng: anytype, rows: i32, cols: i32, bufs: [2]u64) !void {
    const si: usize = eng.p2p_fp8_seq & (p2p_fp8_ring_slots - 1);
    eng.p2p_fp8_seq +%= 1;
    const sb = eng.p2p_fp8_slot_bytes;
    const foff = si * comm_p2p.p2p_flag_stride + p2p_fp8_flag_base * 4;
    var pr = rows;
    var pc = cols;
    for (eng.ranks, 0..) |*rk, ri| {
        const peer = &eng.ranks[1 - ri];
        try eng.hip.setDevice(rk.device_id);
        var pbuf = bufs[ri];
        var ppeer = peer.p2p_fp8_ring + si * sb;
        var ploc = rk.p2p_fp8_ring + si * sb;
        var prf = peer.p2p_in_flag + foff;
        var plf = rk.p2p_in_flag + foff;
        var pls = rk.p2p_seq + foff;
        var args = [_]?*anyopaque{ &pbuf, &ppeer, &ploc, &prf, &plf, &pls, &pr, &pc };
        try eng.hip.launchOn(rk.stream, rk.k.w15.p2p_fp8_ar_bf16, .{ p2p_fp8_cus, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
    }
}

pub fn p2pDecodeRowStrideBytes(cols: usize) usize {
    return std.mem.alignForward(usize, std.mem.alignForward(usize, cols, 16) + 16, 128);
}

pub fn p2pDecodePairStrideBytes(cols_a: usize, cols_b: usize) usize {
    return p2pDecodeRowStrideBytes(cols_a) + if (cols_b > 0) p2pDecodeRowStrideBytes(cols_b) else 0;
}

pub fn p2pDecodeBlockDim(cols: i32) u32 {
    const n16: usize = @intCast(@divTrunc(cols + 15, 16));
    const aligned = std.mem.alignForward(usize, @max(n16, 32), 32);
    return @intCast(@min(aligned, 256));
}

pub fn canUseP2pFp8DecodeAr(eng: anytype, rows: i32, cols_a: i32, cols_b: i32) bool {
    if (eng.world != 2 or !eng.p2p_enabled or !eng.policy.shm_ar) return false;
    if (rows < 1 or rows > 64 or cols_a <= 0 or cols_a > 4096 or (cols_a & 31) != 0) return false;
    if (cols_b < 0 or cols_b > 1024 or (cols_b & 7) != 0) return false;
    const rk0 = &eng.ranks[0];
    if (rk0.p2p_in_buf == 0 or rk0.k.w16.w25_p2p_fp8_ar_wres_quant == null) return false;
    const stride = p2pDecodePairStrideBytes(@intCast(cols_a), @intCast(cols_b));
    const rows_u: usize = @intCast(rows);
    return rows_u * stride <= eng.p2p_ar_slot_bytes and (rows_u + 1) * 16 * 4 <= p2p_fp8_flag_base * 4;
}

/// Wave 25B/37B single-launch per-row FP8-wire P2P AR + WideResidual + RMSNorm + INT8-g32/FP8 quant (M=1..64).
pub fn launchP2pFp8DecodeArWres(
    eng: anytype,
    rows: i32,
    bufs: [2]u64,
    write_li: usize,
    write_is_ffn: bool,
    read_li: ?usize,
    read_kind: u8,
) !void {
    const si: usize = eng.p2p_ar_seq & (comm_p2p.p2p_ring_slots - 1);
    eng.p2p_ar_seq +%= 1;
    const sb = eng.p2p_ar_slot_bytes;
    var pr = rows;
    var pnres: i32 = @intCast(eng.cfg.wide_residual.num_residuals);
    var pdim: i32 = @intCast(eng.cfg.dim);
    var pmf: f32 = eng.cfg.wide_residual.max_forget;
    var peps: f32 = eng.cfg.norm_eps;
    for (eng.ranks, 0..) |*rk, ri| {
        const peer = &eng.ranks[1 - ri];
        try eng.hip.setDevice(rk.device_id);
        const wconn = if (write_is_ffn) rk.layers[write_li].ffn_conn else rk.layers[write_li].attn_conn;
        var pbuf = bufs[ri];
        var prem_buf = peer.p2p_in_buf + si * sb;
        var ploc_in = rk.p2p_in_buf + si * sb;
        var prem_flg = peer.p2p_in_flag + si * comm_p2p.p2p_flag_stride;
        var ploc_flg = rk.p2p_in_flag + si * comm_p2p.p2p_flag_stride;
        var ploc_seq = rk.p2p_seq + si * comm_p2p.p2p_flag_stride;
        var pst = rk.streams;
        var pwl = wconn.write_logit;
        var prl_w = wconn.retention_logit;
        const rn = comm_p2p.selectReadNorm(rk, read_li, read_kind);
        var prl_r = rn.rl;
        var pnw = rn.nw;
        var pout = rn.out;
        const qm = if (read_kind != 0) ops_w15.nextConsumerQuantMode(eng, rk, read_li, read_kind, rows) else 0;
        var pq: u64 = if (qm != 0) rk.exl3_dense_xq else 0;
        var pqsc: u64 = if (qm != 0) rk.exl3_dense_xsc else 0;
        var pqm = qm;
        var pact: u64 = if (eng.exact_rows_active) rk.d_step_meta + 12 else if (eng.capture_exact_rows) rk.d_actual_rows else 0;
        var pskip: u64 = if (eng.capture_skip_flag and rk.d_actual_rows != 0) rk.d_actual_rows + 8 else 0;
        var args = [_]?*anyopaque{ &pbuf, &prem_buf, &ploc_in, &prem_flg, &ploc_flg, &ploc_seq, &pst, &pwl, &prl_w, &prl_r, &pnw, &pout, &pq, &pqsc, &pqm, &pact, &pskip, &pr, &pnres, &pdim, &pmf, &peps };
        try eng.hip.launchOn(rk.stream, rk.k.w16.w25_p2p_fp8_ar_wres_quant, .{ @intCast(rows), 1, 1 }, .{ p2pDecodeBlockDim(pdim), 1, 1 }, 0, &args);
        if (qm != 0) rk.setDenseQuant(pout, qm, rows, pdim) else if (pout != 0 and pout == rk.dense_q_src) rk.clearDenseQuant();
    }
}

/// Wave 25B/37B single-launch per-row FP8-wire Pair P2P AR (mixer+latent) + WideResidual + RMSNorm + quant (M=1..64).
pub fn launchP2pFp8DecodeArPairWres(eng: anytype, rows: i32, li: usize, lat: i32) !void {
    const si: usize = eng.p2p_ar_seq & (comm_p2p.p2p_ring_slots - 1);
    eng.p2p_ar_seq +%= 1;
    const sb = eng.p2p_ar_slot_bytes;
    var pr = rows;
    var pdim: i32 = @intCast(eng.cfg.dim);
    var plat = lat;
    var pnres: i32 = @intCast(eng.cfg.wide_residual.num_residuals);
    var pmf: f32 = eng.cfg.wide_residual.max_forget;
    var peps: f32 = eng.cfg.norm_eps;
    for (eng.ranks, 0..) |*rk, ri| {
        const peer = &eng.ranks[1 - ri];
        try eng.hip.setDevice(rk.device_id);
        const l = &rk.layers[li];
        var pba = rk.mixer_out;
        var pbb = rk.latent_out;
        var prem_buf = peer.p2p_in_buf + si * sb;
        var ploc_in = rk.p2p_in_buf + si * sb;
        var prem_flg = peer.p2p_in_flag + si * comm_p2p.p2p_flag_stride;
        var ploc_flg = rk.p2p_in_flag + si * comm_p2p.p2p_flag_stride;
        var ploc_seq = rk.p2p_seq + si * comm_p2p.p2p_flag_stride;
        var pst = rk.streams;
        var pwl = l.attn_conn.write_logit;
        var prl_w = l.attn_conn.retention_logit;
        var prl_r = l.ffn_conn.read_logit;
        var pnw = l.ffn_norm;
        var pout = rk.ffn_in;
        const qm = ops_w15.nextConsumerQuantMode(eng, rk, li, 2, rows);
        var pq: u64 = if (qm != 0) rk.exl3_dense_xq else 0;
        var pqsc: u64 = if (qm != 0) rk.exl3_dense_xsc else 0;
        var pqm = qm;
        var pact: u64 = if (eng.exact_rows_active) rk.d_step_meta + 12 else if (eng.capture_exact_rows) rk.d_actual_rows else 0;
        var pskip: u64 = if (eng.capture_skip_flag and rk.d_actual_rows != 0) rk.d_actual_rows + 8 else 0;
        var args = [_]?*anyopaque{ &pba, &pr, &pdim, &pbb, &plat, &prem_buf, &ploc_in, &prem_flg, &ploc_flg, &ploc_seq, &pst, &pwl, &prl_w, &prl_r, &pnw, &pout, &pq, &pqsc, &pqm, &pact, &pskip, &pnres, &pmf, &peps };
        try eng.hip.launchOn(rk.stream, rk.k.w16.w25_p2p_fp8_ar_pair_wres_quant, .{ @intCast(rows), 1, 1 }, .{ p2pDecodeBlockDim(pdim), 1, 1 }, 0, &args);
        if (qm != 0) rk.setDenseQuant(pout, qm, rows, pdim) else if (pout == rk.dense_q_src) rk.clearDenseQuant();
    }
}

/// Wave 25B/37B single-launch per-row FP8-wire P2P BF16 AllReduce (M=1..64, d_actual_rows + d_skip_flag aware).
pub fn launchP2pFp8DecodeArBf16(eng: anytype, rows: i32, cols: i32, bufs: [2]u64) !void {
    const si: usize = eng.p2p_ar_seq & (comm_p2p.p2p_ring_slots - 1);
    eng.p2p_ar_seq +%= 1;
    const sb = eng.p2p_ar_slot_bytes;
    var pr = rows;
    var pc = cols;
    for (eng.ranks, 0..) |*rk, ri| {
        const peer = &eng.ranks[1 - ri];
        try eng.hip.setDevice(rk.device_id);
        var pbuf = bufs[ri];
        var prem_buf = peer.p2p_in_buf + si * sb;
        var ploc_in = rk.p2p_in_buf + si * sb;
        var prem_flg = peer.p2p_in_flag + si * comm_p2p.p2p_flag_stride;
        var ploc_flg = rk.p2p_in_flag + si * comm_p2p.p2p_flag_stride;
        var ploc_seq = rk.p2p_seq + si * comm_p2p.p2p_flag_stride;
        var pact: u64 = if (eng.exact_rows_active) rk.d_step_meta + 12 else if (eng.capture_exact_rows) rk.d_actual_rows else 0;
        var pskip: u64 = if (eng.capture_skip_flag and rk.d_actual_rows != 0) rk.d_actual_rows + 8 else 0;
        var args = [_]?*anyopaque{ &pbuf, &prem_buf, &ploc_in, &prem_flg, &ploc_flg, &ploc_seq, &pact, &pskip, &pr, &pc };
        try eng.hip.launchOn(rk.stream, rk.k.w16.w25_p2p_fp8_ar_bf16, .{ @intCast(rows), 1, 1 }, .{ p2pDecodeBlockDim(pc), 1, 1 }, 0, &args);
    }
}

/// Wave 25B/37B single-launch per-row FP8-wire Pair P2P BF16 AllReduce (M=1..64, d_actual_rows + d_skip_flag aware).
pub fn launchP2pFp8DecodeArPairBf16(eng: anytype, rows: i32, cols_a: i32, bufs_a: [2]u64, cols_b: i32, bufs_b: [2]u64) !void {
    const si: usize = eng.p2p_ar_seq & (comm_p2p.p2p_ring_slots - 1);
    eng.p2p_ar_seq +%= 1;
    const sb = eng.p2p_ar_slot_bytes;
    var pr = rows;
    var pca = cols_a;
    var pcb = cols_b;
    for (eng.ranks, 0..) |*rk, ri| {
        const peer = &eng.ranks[1 - ri];
        try eng.hip.setDevice(rk.device_id);
        var pba = bufs_a[ri];
        var pbb = bufs_b[ri];
        var prem_buf = peer.p2p_in_buf + si * sb;
        var ploc_in = rk.p2p_in_buf + si * sb;
        var prem_flg = peer.p2p_in_flag + si * comm_p2p.p2p_flag_stride;
        var ploc_flg = rk.p2p_in_flag + si * comm_p2p.p2p_flag_stride;
        var ploc_seq = rk.p2p_seq + si * comm_p2p.p2p_flag_stride;
        var pact: u64 = if (eng.exact_rows_active) rk.d_step_meta + 12 else if (eng.capture_exact_rows) rk.d_actual_rows else 0;
        var pskip: u64 = if (eng.capture_skip_flag and rk.d_actual_rows != 0) rk.d_actual_rows + 8 else 0;
        var args = [_]?*anyopaque{ &pba, &pr, &pca, &pbb, &pcb, &prem_buf, &ploc_in, &prem_flg, &ploc_flg, &ploc_seq, &pact, &pskip };
        try eng.hip.launchOn(rk.stream, rk.k.w16.w25_p2p_fp8_ar_pair_bf16, .{ @intCast(rows), 1, 1 }, .{ p2pDecodeBlockDim(pca), 1, 1 }, 0, &args);
    }
}

fn bf16RoundHost(x: f32) f32 {
    const u: u32 = @bitCast(x);
    const r: u32 = (u + (((u >> 16) & 1) + 0x7fff)) & 0xffff_0000;
    return @bitCast(r);
}

fn fp8E4m3QuantDequantHost(x: f32, inv: f32, sc: f32) f32 {
    // IEEE E4M3FN round-trip model (matching gfx1201 v_cvt_pk_fp8_f32 / v_cvt_pk_f32_fp8).
    const c = std.math.clamp(x * inv, -448.0, 448.0);
    const u: u32 = @bitCast(c);
    const sign: u32 = u & 0x8000_0000;
    const ax = @abs(c);
    if (ax == 0.0) return 0.0;
    const bits: u32 = @bitCast(ax);
    const exp_i: i32 = @as(i32, @intCast((bits >> 23) & 0xff)) - 127;
    if (exp_i < -9) return 0.0;
    var q: f32 = undefined;
    if (exp_i < -6) {
        q = @round(ax * 512.0) / 512.0;
    } else {
        const step = std.math.ldexp(@as(f32, 1.0), exp_i - 3);
        q = @round(ax / step) * step;
    }
    const q_bits: u32 = @bitCast(q);
    return @as(f32, @bitCast(sign | q_bits)) * sc;
}

test "p2p fp8 prefill ring flags and 2-half overlapped split fit disjointly" {
    try std.testing.expect((p2p_fp8_flag_base + p2p_fp8_cus) * 4 <= comm_p2p.p2p_flag_stride);
    try std.testing.expect(p2pFp8PackBytes(4096, 3072, 512) <= 4096 * (3072 + 512) + 4096 * 8 + 512);
    const s4k = splitOverlappedHalfRows(4096);
    try std.testing.expectEqual(@as(i32, 2048), s4k.r0);
    try std.testing.expectEqual(@as(i32, 2048), s4k.r1);
    const s256 = splitOverlappedHalfRows(256);
    try std.testing.expectEqual(@as(i32, 128), s256.r0);
    try std.testing.expectEqual(@as(i32, 128), s256.r1);
    const s300 = splitOverlappedHalfRows(300);
    try std.testing.expectEqual(@as(i32, 128), s300.r0);
    try std.testing.expectEqual(@as(i32, 172), s300.r1);
    const pack0 = std.mem.alignForward(usize, @as(usize, @intCast(s4k.r0)) * 3072, 16) + @as(usize, @intCast(s4k.r0)) * 4;
    const off1 = std.mem.alignForward(usize, pack0, 16);
    const pack1 = std.mem.alignForward(usize, @as(usize, @intCast(s4k.r1)) * 3072, 16) + @as(usize, @intCast(s4k.r1)) * 4;
    try std.testing.expect(off1 + pack1 <= 4096 * (3072 + 512) + 4096 * 8 + 512);
}

test "wave25/37b single-launch decode FP8 P2P AR bounds and bit-exact parity for M=1..64" {
    const dim: usize = 3072;
    const lat: usize = 512;
    const slot_bytes = std.mem.alignForward(usize, 256 * (dim + lat + 16) * 2, 256);
    for ([_]usize{ 1, 4, 8, 16, 32, 48, 64 }) |m| {
        const s_single = p2pDecodeRowStrideBytes(dim);
        const s_pair = p2pDecodePairStrideBytes(dim, lat);
        try std.testing.expectEqual(@as(usize, 3200), s_single);
        try std.testing.expectEqual(@as(usize, 3840), s_pair);
        try std.testing.expectEqual(@as(usize, 0), s_single & 127);
        try std.testing.expectEqual(@as(usize, 0), s_pair & 127);
        try std.testing.expectEqual(@as(u32, 192), p2pDecodeBlockDim(3072));
        try std.testing.expectEqual(@as(u32, 256), p2pDecodeBlockDim(4096));
        try std.testing.expect(m * s_pair <= slot_bytes);
        // Per-row 64B cacheline flags foff=(r+1)*16 stay strictly below prefill p2p_fp8_flag_base=1056.
        try std.testing.expect((m + 1) * 16 <= p2p_fp8_flag_base);
    }
    // Bit-exact parity between 2-launch FP8 P2P reference (pack + peer_add_wres_norm_i8g32) and Wave 25B fused path.
    const d_test: usize = 64;
    const nres: usize = 4;
    const eps: f32 = 1e-5;
    const ww = [4]f32{ 1.1, 0.9, 1.05, 0.85 };
    const ret = [4]f32{ 0.92, 0.95, 0.88, 0.97 };
    const rf = [4]f32{ 0.4, 0.6, 0.35, 0.55 };
    var nw: [d_test]f32 = undefined;
    for (0..d_test) |c| nw[c] = bf16RoundHost(0.75 + 0.01 * @as(f32, @floatFromInt(c % 17)));
    for ([_]usize{ 1, 4, 8, 16, 32, 48, 64 }) |m| {
        for (0..m) |r| {
            var loc_r: [d_test]f32 = undefined;
            var peer_r: [d_test]f32 = undefined;
            var amax_p: f32 = 0.0;
            for (0..d_test) |c| {
                const fidx: f32 = @floatFromInt((r * 31 + c * 7) % 29);
                loc_r[c] = bf16RoundHost((fidx - 14.0) * 0.125);
                peer_r[c] = bf16RoundHost((@as(f32, @floatFromInt((r * 13 + c * 5) % 23)) - 11.0) * 0.125);
                amax_p = @max(amax_p, @abs(peer_r[c]));
            }
            const sc_p = amax_p * (1.0 / 448.0);
            const inv_p = if (amax_p > 0.0) 448.0 / amax_p else 0.0;
            var st_ref: [nres * d_test]f32 = undefined;
            var st_w25: [nres * d_test]f32 = undefined;
            for (0..nres * d_test) |k| {
                const v = @as(f32, @floatFromInt(@as(i32, @intCast(k % 19)) - 9)) * 0.0625;
                st_ref[k] = v;
                st_w25[k] = v;
            }
            var mix_ref: [d_test]f32 = undefined;
            var mix_w25: [d_test]f32 = undefined;
            var ssq_ref: f32 = 0.0;
            var ssq_w25: f32 = 0.0;
            for (0..d_test) |c| {
                const p_dq = fp8E4m3QuantDequantHost(peer_r[c], inv_p, sc_p);
                const u_ref = bf16RoundHost(@mulAdd(f32, p_dq, 1.0, loc_r[c]));
                const u_w25 = bf16RoundHost(@mulAdd(f32, p_dq, 1.0, loc_r[c]));
                var a_ref: f32 = 0.0;
                var a_w25: f32 = 0.0;
                for (0..nres) |s| {
                    st_ref[s * d_test + c] = @mulAdd(f32, st_ref[s * d_test + c], ret[s], u_ref * ww[s]);
                    st_w25[s * d_test + c] = @mulAdd(f32, st_w25[s * d_test + c], ret[s], u_w25 * ww[s]);
                    a_ref = @mulAdd(f32, rf[s], st_ref[s * d_test + c], a_ref);
                    a_w25 = @mulAdd(f32, rf[s], st_w25[s * d_test + c], a_w25);
                }
                mix_ref[c] = bf16RoundHost(a_ref);
                mix_w25[c] = bf16RoundHost(a_w25);
                ssq_ref += mix_ref[c] * mix_ref[c];
                ssq_w25 += mix_w25[c] * mix_w25[c];
            }
            const inv_ref = 1.0 / @sqrt(ssq_ref / @as(f32, @floatFromInt(d_test)) + eps);
            const inv_w25 = 1.0 / @sqrt(ssq_w25 / @as(f32, @floatFromInt(d_test)) + eps);
            var nv_ref: [d_test]f32 = undefined;
            var nv_w25: [d_test]f32 = undefined;
            for (0..d_test) |c| {
                nv_ref[c] = bf16RoundHost(mix_ref[c] * inv_ref * nw[c]);
                nv_w25[c] = bf16RoundHost(mix_w25[c] * inv_w25 * nw[c]);
                try std.testing.expectEqual(@as(u32, @bitCast(nv_ref[c])), @as(u32, @bitCast(nv_w25[c])));
            }
            for (0..d_test / 32) |g| {
                var gmax: f32 = 0.0;
                for (0..32) |j| gmax = @max(gmax, @abs(nv_w25[g * 32 + j]));
                const qinv = if (gmax > 0.0) 127.0 / gmax else 0.0;
                for (0..32) |j| {
                    const q0: i8 = @intFromFloat(@round(nv_ref[g * 32 + j] * qinv));
                    const q1: i8 = @intFromFloat(@round(nv_w25[g * 32 + j] * qinv));
                    try std.testing.expectEqual(q0, q1);
                }
            }
        }
    }
}
