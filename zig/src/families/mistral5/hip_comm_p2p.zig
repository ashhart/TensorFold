//! Mistral 5 HIP TP2 direct VRAM P2P AllReduce buffers and async comm-stream overlapped prefill P2P.
const std = @import("std");
const types = @import("hip_types.zig");
const hip_ops = @import("hip_ops.zig");
const ops_w15 = @import("hip_ops_w15.zig");
const ops_w20 = @import("hip_ops_w20.zig");

const fp8_ring = @import("hip_comm_p2p_fp8.zig");

pub const p2p_ring_slots: usize = 4;
pub const p2p_draft_ring_slots: usize = 8;
pub const p2p_flag_stride: usize = 8192;
pub const p2p_fp8_ring_slots = fp8_ring.p2p_fp8_ring_slots;
pub const p2p_fp8_flag_base = fp8_ring.p2p_fp8_flag_base;
pub const p2p_fp8_cus = fp8_ring.p2p_fp8_cus;
pub const p2pFp8PackBytes = fp8_ring.p2pFp8PackBytes;
pub const canUseP2pFp8Prefill = fp8_ring.canUseP2pFp8Prefill;
pub const launchP2pFp8ArWres = fp8_ring.launchP2pFp8ArWres;
pub const launchP2pFp8ArPairWres = fp8_ring.launchP2pFp8ArPairWres;
pub const launchP2pFp8ArBf16 = fp8_ring.launchP2pFp8ArBf16;
pub const canOverlapOutAr = fp8_ring.canOverlapOutAr;
pub const runOutAndArWideWriteOverlapped = fp8_ring.runOutAndArWideWriteOverlapped;

/// Allocates per-rank local VRAM ring buffers for direct GPU-to-GPU PCIe P2P AllReduce (M=1..256 and prefill FP8 ring).
pub fn initP2pArBufs(eng: anytype, prefill_chunk_max: usize) !void {
    if (eng.world != 2 or !eng.p2p_enabled) return;
    const slot_elems = @min(prefill_chunk_max, 256) * (eng.cfg.dim + eng.cfg.moe.expert_latent_dim + 16);
    const slot_bytes = std.mem.alignForward(usize, slot_elems * 2, 256);
    const fp8_slot = std.mem.alignForward(usize, prefill_chunk_max * (eng.cfg.dim + eng.cfg.moe.expert_latent_dim) + prefill_chunk_max * 8 + 512, 256);
    for (eng.ranks) |*rk| {
        try eng.hip.setDevice(rk.device_id);
        rk.p2p_in_buf = try rk.trackAlloc(&eng.hip, p2p_ring_slots * slot_bytes);
        rk.p2p_fp8_ring = try rk.trackAlloc(&eng.hip, p2p_fp8_ring_slots * fp8_slot);
        rk.p2p_in_flag = try rk.trackAlloc(&eng.hip, p2p_ring_slots * p2p_flag_stride);
        rk.p2p_seq = try rk.trackAlloc(&eng.hip, p2p_ring_slots * p2p_flag_stride);
        rk.p2p_draft_vals = try rk.trackAlloc(&eng.hip, p2p_draft_ring_slots * 64 * 4);
        rk.p2p_draft_ids = try rk.trackAlloc(&eng.hip, p2p_draft_ring_slots * 64 * 4);
        rk.p2p_draft_flag = try rk.trackAlloc(&eng.hip, p2p_draft_ring_slots * 64);
        rk.p2p_draft_seq = try rk.trackAlloc(&eng.hip, p2p_draft_ring_slots * 64);
        rk.batch_draft.p2p_vals = try rk.trackAlloc(&eng.hip, p2p_draft_ring_slots * 16 * 64 * 4);
        rk.batch_draft.p2p_ids = try rk.trackAlloc(&eng.hip, p2p_draft_ring_slots * 16 * 64 * 4);
        rk.batch_draft.p2p_flag = try rk.trackAlloc(&eng.hip, p2p_draft_ring_slots * 16 * 4);
        rk.batch_draft.p2p_seq = try rk.trackAlloc(&eng.hip, p2p_draft_ring_slots * 16 * 4);
        try eng.hip.zero(rk.p2p_in_flag, p2p_ring_slots * p2p_flag_stride);
        try eng.hip.zero(rk.p2p_seq, p2p_ring_slots * p2p_flag_stride);
        try eng.hip.zero(rk.p2p_draft_flag, p2p_draft_ring_slots * 64);
        try eng.hip.zero(rk.p2p_draft_seq, p2p_draft_ring_slots * 64);
        try eng.hip.zero(rk.batch_draft.p2p_flag, p2p_draft_ring_slots * 16 * 4);
        try eng.hip.zero(rk.batch_draft.p2p_seq, p2p_draft_ring_slots * 16 * 4);
    }
    eng.p2p_ar_slot_elems = slot_elems;
    eng.p2p_ar_slot_bytes = slot_bytes;
    eng.p2p_fp8_slot_bytes = fp8_slot;
}

pub fn canOverlapPrefillP2p(eng: anytype, rows: i32, latent: i32) bool {
    const ar_rows: usize = @intCast(rows);
    _ = latent;
    return eng.world == 2 and eng.p2p_enabled and eng.ranks[0].fp8_ar_send != 0 and eng.ranks[0].comm_stream != null and ar_rows > 256;
}

/// Launches bidirectional SDMA `peerCopyAsync` for a packed FP8 buffer slice on `comm_stream`.
pub fn launchFp8P2pHalfCopy(eng: anytype, channel: u8, off: usize, bytes: usize) !void {
    const r0 = &eng.ranks[0];
    const r1 = &eng.ranks[1];
    const ev_r0 = if (channel == 0) r0.p2p_ev_ready else r0.p2p_ev_ready_b;
    const ev_r1 = if (channel == 0) r1.p2p_ev_ready else r1.p2p_ev_ready_b;
    const ev_d0 = if (channel == 0) r0.p2p_ev_done else r0.p2p_ev_done_b;
    const ev_d1 = if (channel == 0) r1.p2p_ev_done else r1.p2p_ev_done_b;
    try eng.hip.setDevice(r0.device_id);
    try eng.hip.streamWaitEvent(r0.comm_stream, ev_r0); try eng.hip.streamWaitEvent(r0.comm_stream, ev_r1);
    try eng.hip.peerCopyAsync(r1.fp8_ar_recv + off, r1.device_id, r0.fp8_ar_send + off, r0.device_id, bytes, r0.comm_stream);
    try eng.hip.recordEvent(ev_d0, r0.comm_stream);
    try eng.hip.setDevice(r1.device_id);
    try eng.hip.streamWaitEvent(r1.comm_stream, ev_r1); try eng.hip.streamWaitEvent(r1.comm_stream, ev_r0);
    try eng.hip.peerCopyAsync(r0.fp8_ar_recv + off, r0.device_id, r1.fp8_ar_send + off, r1.device_id, bytes, r1.comm_stream);
    try eng.hip.recordEvent(ev_d1, r1.comm_stream);
}

/// Packs `src_off_buf` into `fp8_ar_send + send_off` on `rk.stream` and launches bidirectional P2P on `comm_stream`.
pub fn startFp8P2pChannel(eng: anytype, channel: u8, rows: i32, cols: i32, send_off: usize) !void {
    const ar_rows: usize = @intCast(rows);
    const cols_u: usize = @intCast(cols);
    const pack_bytes: usize = std.mem.alignForward(usize, ar_rows * cols_u, 16) + ar_rows * 4;
    const ev_r0 = if (channel == 0) eng.ranks[0].p2p_ev_ready else eng.ranks[0].p2p_ev_ready_b;
    const ev_r1 = if (channel == 0) eng.ranks[1].p2p_ev_ready else eng.ranks[1].p2p_ev_ready_b;
    for (eng.ranks, 0..) |*rk, ri| {
        try eng.hip.setDevice(rk.device_id);
        var psrc = if (channel == 0) rk.mixer_out else rk.latent_out;
        var pdst = rk.fp8_ar_send + send_off; var pr = rows; var pc = cols;
        var args = [_]?*anyopaque{ &psrc, &pdst, &pr, &pc };
        try eng.hip.launchOn(rk.stream, rk.k.bf16_to_fp8_pack, .{ @intCast(ar_rows), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
        try eng.hip.recordEvent(if (ri == 0) ev_r0 else ev_r1, rk.stream);
    }
    try launchFp8P2pHalfCopy(eng, channel, send_off, pack_bytes);
}

/// Waits on BOTH ranks' `comm_stream` completion events for `channel` on each rank's compute stream.
pub fn waitFp8P2pChannel(eng: anytype, channel: u8) !void {
    const r0 = &eng.ranks[0];
    const r1 = &eng.ranks[1];
    const ev_d0 = if (channel == 0) r0.p2p_ev_done else r0.p2p_ev_done_b;
    const ev_d1 = if (channel == 0) r1.p2p_ev_done else r1.p2p_ev_done_b;
    try eng.hip.setDevice(r0.device_id);
    try eng.hip.streamWaitEvent(r0.stream, ev_d0);
    try eng.hip.streamWaitEvent(r0.stream, ev_d1);
    try eng.hip.setDevice(r1.device_id);
    try eng.hip.streamWaitEvent(r1.stream, ev_d1);
    try eng.hip.streamWaitEvent(r1.stream, ev_d0);
}

/// Launches bidirectional P2P swap of row-sharded DSA `topk_indices_buf` on `comm_stream` (channel C).
pub fn startTopkHalfP2p(eng: anytype, rows_r0: usize, rows_r1: usize, topk: usize) !void {
    const r0 = &eng.ranks[0];
    const r1 = &eng.ranks[1];
    const b0: usize = rows_r0 * topk * 4;
    const b1: usize = rows_r1 * topk * 4;
    try eng.hip.setDevice(r0.device_id);
    try eng.hip.recordEvent(r0.p2p_ev_ready_c, r0.stream);
    try eng.hip.setDevice(r1.device_id);
    try eng.hip.recordEvent(r1.p2p_ev_ready_c, r1.stream);

    try eng.hip.setDevice(r0.device_id);
    try eng.hip.streamWaitEvent(r0.comm_stream, r0.p2p_ev_ready_c);
    try eng.hip.streamWaitEvent(r0.comm_stream, r1.p2p_ev_ready_c);
    if (b0 > 0) try eng.hip.peerCopyAsync(r1.topk_indices_buf, r1.device_id, r0.topk_indices_buf, r0.device_id, b0, r0.comm_stream);
    try eng.hip.recordEvent(r0.p2p_ev_done_c, r0.comm_stream);

    try eng.hip.setDevice(r1.device_id);
    try eng.hip.streamWaitEvent(r1.comm_stream, r1.p2p_ev_ready_c);
    try eng.hip.streamWaitEvent(r1.comm_stream, r0.p2p_ev_ready_c);
    if (b1 > 0) try eng.hip.peerCopyAsync(r0.topk_indices_buf + b0, r0.device_id, r1.topk_indices_buf + b0, r1.device_id, b1, r1.comm_stream);
    try eng.hip.recordEvent(r1.p2p_ev_done_c, r1.comm_stream);
}

pub fn waitTopkHalfP2p(eng: anytype) !void {
    const r0 = &eng.ranks[0];
    const r1 = &eng.ranks[1];
    try eng.hip.setDevice(r0.device_id);
    try eng.hip.streamWaitEvent(r0.stream, r0.p2p_ev_done_c);
    try eng.hip.streamWaitEvent(r0.stream, r1.p2p_ev_done_c);
    try eng.hip.setDevice(r1.device_id);
    try eng.hip.streamWaitEvent(r1.stream, r1.p2p_ev_done_c);
    try eng.hip.streamWaitEvent(r1.stream, r0.p2p_ev_done_c);
}

pub fn fp8PeerAddWideWriteReadNorm(eng: anytype, rk: anytype, local_buf: u64, write_li: usize, write_is_ffn: bool, read_li: ?usize, read_kind: u8, rows: i32) !void {
    return fp8PeerAddWideWriteReadNormAt(eng, rk, local_buf, 0, 0, write_li, write_is_ffn, read_li, read_kind, rows, rows);
}

pub fn fp8PeerAddWideWriteReadNormAt(
    eng: anytype,
    rk: anytype,
    local_buf: u64,
    row_off: usize,
    recv_off: usize,
    write_li: usize,
    write_is_ffn: bool,
    read_li: ?usize,
    read_kind: u8,
    rows: i32,
    total_rows: i32,
) !void {
    const wconn = if (write_is_ffn) rk.layers[write_li].ffn_conn else rk.layers[write_li].attn_conn;
    const dim_u: usize = eng.cfg.dim;
    const nres_u: usize = eng.cfg.wide_residual.num_residuals;
    var ploc = local_buf + row_off * dim_u * 2;
    var ppeer = rk.fp8_ar_recv + recv_off;
    var pst = rk.streams + row_off * nres_u * dim_u * 4;
    var pwl = wconn.write_logit;
    var prl_w = wconn.retention_logit;
    const rn = selectReadNorm(rk, read_li, read_kind);
    var prl_r = rn.rl; var pnw = rn.nw;
    var pout: u64 = if (rn.out != 0) rn.out + row_off * dim_u * 2 else 0;
    var pr = rows; var pnres: i32 = @intCast(nres_u);
    var pdim: i32 = @intCast(dim_u); var pmf: f32 = eng.cfg.wide_residual.max_forget; var peps: f32 = eng.cfg.norm_eps;
    const qm: i32 = if (read_kind != 0) ops_w15.nextConsumerQuantMode(eng, rk, read_li, read_kind, total_rows) else 0;
    const use_w31 = (rk.k.w17.w31_fp8_peer_add_wres_read_norm_quant != null and (dim_u & 31) == 0 and dim_u <= 4096);
    if (qm != 0 or use_w31) {
        const sc_stride: usize = if (qm == 2) (dim_u / 32) * 4 else 4;
        var pq: u64 = if (qm != 0) rk.exl3_dense_xq + row_off * dim_u else 0;
        var pqsc: u64 = if (qm != 0) rk.exl3_dense_xsc + row_off * sc_stride else 0; var pqm = qm;
        var args = [_]?*anyopaque{ &ploc, &ppeer, &pst, &pwl, &prl_w, &prl_r, &pnw, &pout, &pq, &pqsc, &pqm, &pr, &pnres, &pdim, &pmf, &peps };
        try eng.hip.launchOn(rk.stream, if (use_w31) rk.k.w17.w31_fp8_peer_add_wres_read_norm_quant else rk.k.w15.w16_fp8_peer_add_wres_read_norm_quant, .{ @intCast(rows), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
        if (qm != 0 and row_off + @as(usize, @intCast(rows)) == @as(usize, @intCast(total_rows))) rk.setDenseQuant(rn.out, qm, total_rows, pdim) else rk.clearDenseQuant();
        return;
    }
    var args = [_]?*anyopaque{ &ploc, &ppeer, &pst, &pwl, &prl_w, &prl_r, &pnw, &pout, &pr, &pnres, &pdim, &pmf, &peps };
    try eng.hip.launchOn(rk.stream, rk.k.w11_fp8_peer_add_wres_read_norm, .{ @intCast(rows), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
    if (rn.out != 0 and rn.out == rk.dense_q_src) rk.clearDenseQuant();
}

pub fn canOverlapExl3Ar(eng: anytype, lin: types.LinearWeight, rows: i32, K: i32) bool {
    if (eng.world != 2 or !eng.p2p_enabled or !eng.policy.exl3_int8 or rows < 256) return false;
    if (!lin.exl3_mul24 or lin.exl3_k2 != 12) return false;
    const rk0 = &eng.ranks[0];
    if (rk0.exl3_w_scratch == 0 or rk0.fp8_ar_send == 0 or rk0.comm_stream == null) return false;
    const dim_u: usize = eng.cfg.dim;
    const rows_u: usize = @intCast(rows);
    return dim_u * @as(usize, @intCast(K)) <= rk0.exl3_w_scratch_bytes and rows_u * dim_u > 65536;
}

pub const Exl3OutKind = enum { dense_w2, shared_w2_plus_routed, gdp_wo, mqa_wo };

/// 2-half row-pipelined EXL3 output projection + FP8 P2P AllReduce + fused wide_write/read_norm.
pub fn runExl3OutAndArWideWriteOverlapped(eng: anytype, li: usize, kind: Exl3OutKind, rows: i32, K: i32, read_li: ?usize, read_kind: u8) !bool {
    const dim_u: usize = eng.cfg.dim;
    const dim: i32 = @intCast(dim_u);
    const k_u: usize = @intCast(K);
    const sp = fp8_ring.splitOverlappedHalfRows(rows);
    const r0 = sp.r0;
    const r1 = sp.r1;
    const r0_u: usize = @intCast(r0);
    const r1_u: usize = @intCast(r1);
    const pack0: usize = std.mem.alignForward(usize, r0_u * dim_u, 16) + r0_u * 4;
    const off1: usize = std.mem.alignForward(usize, pack0, 16);
    const pack1: usize = std.mem.alignForward(usize, r1_u * dim_u, 16) + r1_u * 4;
    const r0_rk = &eng.ranks[0];
    const r1_rk = &eng.ranks[1];
    const add_routed = (kind == .shared_w2_plus_routed);
    const is_ffn = (kind == .dense_w2 or kind == .shared_w2_plus_routed);
    const dim_sh: i32 = @divExact(dim, @as(i32, @intCast(r0_rk.dims.world)));
    const dim_sh_u: usize = @intCast(dim_sh);

    // Phase 1: rot_quant all rows, dequant W once, GEMM Half 0, optional addRouted Half 0, FP8 pack Half 0.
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
        const n_tiles: i64 = if (lin.exl3_n_tiles > 0) lin.exl3_n_tiles else @divTrunc(@as(i64, dim), 16);
        var stride_k: i64 = n_tiles * 48;
        var stride_nb: i64 = 8 * 48;
        var px = in_buf; var psuh = lin.exl3_suh;
        var pxq = rk.exl3_dense_xq; var pxsc = rk.exl3_dense_xsc; var pxsum = rk.exl3_dense_xsum;
        var pr_all = rows; var pk = K;
        var pt = lin.exl3_trellis; var pw = rk.exl3_w_scratch; var pn = dim;
        var psvh = lin.exl3_svh; var py0 = out_buf; var pyd: i32 = 1; var pr0 = r0;
        var d_args = [_]?*anyopaque{ &pt, &stride_k, &stride_nb, &pw, &pn, &pk };
        const use_fp8 = eng.policy.exl3_fp8 and (K & 127) == 0 and (dim & 127) == 0;
        if (use_fp8) {
            var pact: u64 = 0;
            var r_args = [_]?*anyopaque{ &px, &psuh, &pxq, &pxsc, &pact, &pr_all, &pk };
            try eng.hip.launchOn(rk.stream, rk.k.w18.exl3_rot_quant_fp8, .{ @intCast(@divTrunc(rows + 7, 8)), 1, 1 }, .{ 256, 1, 1 }, 0, &r_args);
            try eng.hip.launchOn(rk.stream, rk.k.w18.exl3_mul24_dequant_k12_fp8, .{ @intCast(@divTrunc(dim, 128)), @intCast(@divTrunc(K, 16)), 1 }, .{ 256, 1, 1 }, 0, &d_args);
            var g0_args = [_]?*anyopaque{ &pxq, &pxsc, &pw, &psvh, &py0, &pyd, &pr0, &pn, &pk };
            try eng.hip.launchOn(rk.stream, rk.k.w18.fp8_wmma_gemm_k12_epi, .{ @intCast(@divTrunc(dim, 128)), @intCast(@divTrunc(r0 + 127, 128)), 1 }, .{ 256, 1, 1 }, 0, &g0_args);
        } else {
            var r_args = [_]?*anyopaque{ &px, &psuh, &pxq, &pxsc, &pxsum, &pr_all, &pk };
            try eng.hip.launchOn(rk.stream, rk.k.exl3_rot_quant_i8, .{ @intCast(@divTrunc(rows + 3, 4)), 1, 1 }, .{ 128, 1, 1 }, 0, &r_args);
            try eng.hip.launchOn(rk.stream, rk.k.exl3_mul24_dequant_k12_i8, .{ @intCast(@divTrunc(dim, 128)), @intCast(@divTrunc(K, 16)), 1 }, .{ 256, 1, 1 }, 0, &d_args);
            var g0_args = [_]?*anyopaque{ &pxq, &pxsc, &pxsum, &pw, &psvh, &py0, &pyd, &pr0, &pn, &pk };
            try eng.hip.launchOn(rk.stream, rk.k.w14.i8_wmma_gemm_k12_epi, .{ @intCast(@divTrunc(dim, 128)), @intCast(@divTrunc(r0 + 127, 128)), 1 }, .{ 256, 1, 1 }, 0, &g0_args);
        }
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

    // Phase 2: launch Half 0 P2P on comm_stream (channel 0).
    try launchFp8P2pHalfCopy(eng, 0, 0, pack0);

    // Phase 3: OVERLAPPED Half 1 GEMM (reuses exl3_w_scratch!) + optional addRouted + FP8 pack.
    for (eng.ranks, 0..) |*rk, ri| {
        try eng.hip.setDevice(rk.device_id);
        const lin = switch (kind) {
            .dense_w2 => rk.layers[li].dense_ffn.w2,
            .shared_w2_plus_routed => rk.layers[li].moe.shared_w2,
            .gdp_wo => rk.layers[li].gdp.wo,
            .mqa_wo => rk.layers[li].mqa.wo,
        };
        const out_buf: u64 = if (is_ffn) rk.ffn_out else rk.mixer_out;
        var pxq1 = rk.exl3_dense_xq + r0_u * k_u;
        var pxsc1 = rk.exl3_dense_xsc + r0_u * 4;
        var pxsum1 = rk.exl3_dense_xsum + r0_u * 4;
        var pw = rk.exl3_w_scratch; var psvh = lin.exl3_svh;
        var py1 = out_buf + r0_u * dim_u * 2;
        var pyd: i32 = 1; var pr1 = r1; var pn = dim; var pk = K;
        const use_fp8 = eng.policy.exl3_fp8 and (K & 127) == 0 and (dim & 127) == 0;
        if (use_fp8) {
            var g1_args = [_]?*anyopaque{ &pxq1, &pxsc1, &pw, &psvh, &py1, &pyd, &pr1, &pn, &pk };
            try eng.hip.launchOn(rk.stream, rk.k.w18.fp8_wmma_gemm_k12_epi, .{ @intCast(@divTrunc(dim, 128)), @intCast(@divTrunc(r1 + 127, 128)), 1 }, .{ 256, 1, 1 }, 0, &g1_args);
        } else {
            var g1_args = [_]?*anyopaque{ &pxq1, &pxsc1, &pxsum1, &pw, &psvh, &py1, &pyd, &pr1, &pn, &pk };
            try eng.hip.launchOn(rk.stream, rk.k.w14.i8_wmma_gemm_k12_epi, .{ @intCast(@divTrunc(dim, 128)), @intCast(@divTrunc(r1 + 127, 128)), 1 }, .{ 256, 1, 1 }, 0, &g1_args);
        }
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

    // Phase 4: launch Half 1 P2P on comm_stream (channel 1).
    try launchFp8P2pHalfCopy(eng, 1, off1, pack1);

    // Phase 5: wait Half 0 P2P and run Half 0 wres_read_norm OVERLAPPED with Half 1 P2P.
    try waitFp8P2pChannel(eng, 0);
    for (eng.ranks) |*rk| {
        try eng.hip.setDevice(rk.device_id);
        const out_buf: u64 = if (is_ffn) rk.ffn_out else rk.mixer_out;
        try fp8PeerAddWideWriteReadNormAt(eng, rk, out_buf, 0, 0, li, is_ffn, read_li, read_kind, r0, rows);
    }
    // Phase 6: wait Half 1 P2P and run Half 1 wres_read_norm.
    try waitFp8P2pChannel(eng, 1);
    for (eng.ranks) |*rk| {
        try eng.hip.setDevice(rk.device_id);
        const out_buf: u64 = if (is_ffn) rk.ffn_out else rk.mixer_out;
        try fp8PeerAddWideWriteReadNormAt(eng, rk, out_buf, r0_u, off1, li, is_ffn, read_li, read_kind, r1, rows);
    }
    return read_kind != 0;
}

pub fn fp8PeerAddLatent(eng: anytype, rk: anytype, rows: i32, latent: i32, off_b: usize) !void {
    var pbuf = rk.latent_out;
    var ppeer = rk.fp8_ar_recv + off_b;
    var pr = rows;
    var pc = latent;
    var args = [_]?*anyopaque{ &pbuf, &ppeer, &pr, &pc };
    try eng.hip.launchOn(rk.stream, rk.k.fp8_peer_add_bf16, .{ @intCast(rows), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
}

pub fn runSharedBranch(eng: anytype, rk: anytype, li: usize, rows: i32, dim: i32) !void {
    const m = &rk.layers[li].moe;
    const shared_h: i32 = @intCast(rk.dims.shared_hidden);
    if (try ops_w20.runFfnW1Relu2W2W26(eng, rk, m.shared_w1, m.shared_w2, rk.ffn_in, rk.ffn_out, rows, shared_h, dim)) return;
    try hip_ops.gemvLinearRows(eng, rk, m.shared_w1, rk.ffn_in, rk.dense_inter, rows, shared_h, dim, false);
    try ops_w15.clampedRelu2ForLinear(eng, rk, m.shared_w2, rk.dense_inter, rows, shared_h);
    try hip_ops.gemvLinearRows(eng, rk, m.shared_w2, rk.dense_inter, rk.ffn_out, rows, dim, shared_h, false);
}

pub fn runUpProjBranch(eng: anytype, rk: anytype, li: usize, rows: i32, dim: i32, latent: i32) !void {
    const m = &rk.layers[li].moe;
    const dim_sh: i32 = @divExact(dim, @as(i32, @intCast(rk.dims.world)));
    try ops_w15.rmsNormForLinear(eng, rk, rk.latent_out, m.expert_norm, rk.latent_norm, m.up_proj, false, rows, latent);
    try hip_ops.gemvLinearRows(eng, rk, m.up_proj, rk.latent_norm, rk.routed_out, rows, dim_sh, latent, false);
}

pub fn addRoutedColSlice(eng: anytype, rk: anytype, rows: i32, dim: i32) !void {
    const dim_sh: i32 = @divExact(dim, @as(i32, @intCast(rk.dims.world)));
    var pdst = rk.ffn_out; var psrc = rk.routed_out; var pr = rows;
    var pfc = dim; var pco: i32 = @as(i32, @intCast(rk.dims.rank)) * dim_sh; var psc = dim_sh;
    const tot: i64 = @as(i64, rows) * dim_sh;
    var args = [_]?*anyopaque{ &pdst, &psrc, &pr, &pfc, &pco, &psc };
    try eng.hip.launchOn(rk.stream, rk.k.add_bf16_col_slice, .{ @intCast(@divTrunc(tot + 255, 256)), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
}

pub fn finishCoalMoeOverlapped(eng: anytype, li: usize, rows: i32, dim: i32, latent: i32, off_b: usize, up_first: bool, read_li: ?usize, read_kind: u8) !bool {
    const shared_h: i32 = @intCast(eng.ranks[0].dims.shared_hidden);
    const can_pipe = canOverlapOutAr(eng, eng.ranks[0].layers[li].moe.shared_w2, rows, shared_h);
    if (up_first) {
        try waitFp8P2pChannel(eng, 1);
        for (eng.ranks) |*rk| {
            try eng.hip.setDevice(rk.device_id);
            try fp8PeerAddLatent(eng, rk, rows, latent, off_b);
            try runUpProjBranch(eng, rk, li, rows, dim, latent);
        }
        try waitFp8P2pChannel(eng, 0);
        for (eng.ranks) |*rk| {
            try eng.hip.setDevice(rk.device_id);
            try fp8PeerAddWideWriteReadNorm(eng, rk, rk.mixer_out, li, false, li, 2, rows);
            const m = &rk.layers[li].moe;
            if (!can_pipe and try ops_w20.runFfnW1Relu2W2W26(eng, rk, m.shared_w1, m.shared_w2, rk.ffn_in, rk.ffn_out, rows, shared_h, dim)) {
                try addRoutedColSlice(eng, rk, rows, dim);
            } else {
                try hip_ops.gemvLinearRows(eng, rk, m.shared_w1, rk.ffn_in, rk.dense_inter, rows, shared_h, dim, false);
                try ops_w15.clampedRelu2ForLinear(eng, rk, m.shared_w2, rk.dense_inter, rows, shared_h);
                if (!can_pipe) {
                    try hip_ops.gemvLinearRows(eng, rk, m.shared_w2, rk.dense_inter, rk.ffn_out, rows, dim, shared_h, false);
                    try addRoutedColSlice(eng, rk, rows, dim);
                }
            }
        }
        if (can_pipe) { _ = try runOutAndArWideWriteOverlapped(eng, li, .shared_w2_plus_routed, rows, shared_h, read_li, read_kind); return true; }
        return false;
    } else {
        try waitFp8P2pChannel(eng, 0);
        for (eng.ranks) |*rk| {
            try eng.hip.setDevice(rk.device_id);
            try fp8PeerAddWideWriteReadNorm(eng, rk, rk.mixer_out, li, false, li, 2, rows);
            const m = &rk.layers[li].moe;
            if (can_pipe or !try ops_w20.runFfnW1Relu2W2W26(eng, rk, m.shared_w1, m.shared_w2, rk.ffn_in, rk.ffn_out, rows, shared_h, dim)) {
                try hip_ops.gemvLinearRows(eng, rk, m.shared_w1, rk.ffn_in, rk.dense_inter, rows, shared_h, dim, false);
                if (!can_pipe) {
                    try ops_w15.clampedRelu2ForLinear(eng, rk, m.shared_w2, rk.dense_inter, rows, shared_h);
                    try hip_ops.gemvLinearRows(eng, rk, m.shared_w2, rk.dense_inter, rk.ffn_out, rows, dim, shared_h, false);
                }
            }
        }
        try waitFp8P2pChannel(eng, 1);
        for (eng.ranks) |*rk| {
            try eng.hip.setDevice(rk.device_id);
            try fp8PeerAddLatent(eng, rk, rows, latent, off_b);
            if (!can_pipe and try ops_w20.runMoeUpProjAddW26(eng, rk, &rk.layers[li].moe, rows, dim, latent)) continue;
            try runUpProjBranch(eng, rk, li, rows, dim, latent);
            if (can_pipe) try ops_w15.clampedRelu2ForLinear(eng, rk, rk.layers[li].moe.shared_w2, rk.dense_inter, rows, shared_h) else try addRoutedColSlice(eng, rk, rows, dim);
        }
        if (can_pipe) { _ = try runOutAndArWideWriteOverlapped(eng, li, .shared_w2_plus_routed, rows, shared_h, read_li, read_kind); return true; }
        return false;
    }
}

pub fn canUseP2pAr(eng: anytype, elems: usize) bool {
    return eng.world == 2 and eng.p2p_enabled and eng.policy.shm_ar and eng.ranks[0].p2p_in_buf != 0 and elems <= eng.p2p_ar_slot_elems;
}

pub fn launchP2pArBf16(eng: anytype, count: i32, bufs: [2]u64) !void {
    const dim_i: i32 = @intCast(eng.cfg.dim);
    const lat_i: i32 = @intCast(eng.cfg.moe.expert_latent_dim);
    const cols: i32 = if (@rem(count, dim_i) == 0 and @divTrunc(count, dim_i) >= 1 and @divTrunc(count, dim_i) <= 256) dim_i
        else if (@rem(count, lat_i) == 0 and @divTrunc(count, lat_i) >= 1 and @divTrunc(count, lat_i) <= 256) lat_i else 0;
    const pmr_val: i32 = if (cols > 0) @divTrunc(count, cols) else 1;
    if (cols > 0 and pmr_val >= 4 and fp8_ring.canUseP2pFp8DecodeAr(eng, pmr_val, cols, 0))
        return fp8_ring.launchP2pFp8DecodeArBf16(eng, pmr_val, cols, bufs);
    const si: usize = eng.p2p_ar_seq & (p2p_ring_slots - 1);
    eng.p2p_ar_seq +%= 1;
    const sb = eng.p2p_ar_slot_bytes;
    var pn: i64 = count;
    for (eng.ranks, 0..) |*rk, ri| {
        const peer = &eng.ranks[1 - ri];
        try eng.hip.setDevice(rk.device_id);
        var pbuf = bufs[ri];
        var prem_buf = peer.p2p_in_buf + si * sb; var ploc_in = rk.p2p_in_buf + si * sb;
        var prem_flg = peer.p2p_in_flag + si * p2p_flag_stride; var ploc_flg = rk.p2p_in_flag + si * p2p_flag_stride;
        var ploc_seq = rk.p2p_seq + si * p2p_flag_stride;
        const pact: u64 = if (eng.exact_rows_active) rk.d_step_meta + 12 else if (eng.capture_exact_rows) rk.d_actual_rows else 0;
        if (eng.capture_skip_flag and rk.d_actual_rows != 0) {
            var pskip: u64 = rk.d_actual_rows + 8;
            var args = [_]?*anyopaque{ &pbuf, &prem_buf, &ploc_in, &prem_flg, &ploc_flg, &ploc_seq, &pskip, &pn };
            try eng.hip.launchOn(rk.stream, rk.k.w16.p2p_ar_bf16_cond, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
        } else if (cols > 0 and pmr_val >= 9 and pmr_val <= 256) {
            var pdar = pact; var pmr: i32 = pmr_val; var pc: i32 = cols;
            const gx: u32 = @intCast(if (pmr <= 8) 1 else @min(pmr, 32));
            var args = [_]?*anyopaque{ &pbuf, &prem_buf, &ploc_in, &prem_flg, &ploc_flg, &ploc_seq, &pdar, &pmr, &pc };
            try eng.hip.launchOn(rk.stream, rk.k.w15.p2p_ar_bf16_exact, .{ gx, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
        } else {
            var pdar: u64 = if (cols > 0) pact else 0; var pmr: i32 = pmr_val; var pc: i32 = if (cols > 0) cols else count;
            var args = [_]?*anyopaque{ &pbuf, &prem_buf, &ploc_in, &prem_flg, &ploc_flg, &ploc_seq, &pdar, &pmr, &pc };
            try eng.hip.launchOn(rk.stream, rk.k.w15.p2p_ar_bf16_m8, .{ 1, 1, 1 }, .{ 512, 1, 1 }, 0, &args);
        }
    }
}

pub fn launchP2pArPair(eng: anytype, count_a: i32, bufs_a: [2]u64, count_b: i32, bufs_b: [2]u64) !void {
    const dim_i: i32 = @intCast(eng.cfg.dim);
    const lat_i: i32 = @intCast(eng.cfg.moe.expert_latent_dim);
    if (@rem(count_a, dim_i) == 0) {
        const pr = @divTrunc(count_a, dim_i);
        if (pr >= 4 and count_b == pr * lat_i and fp8_ring.canUseP2pFp8DecodeAr(eng, pr, dim_i, lat_i))
            return fp8_ring.launchP2pFp8DecodeArPairBf16(eng, pr, dim_i, bufs_a, lat_i, bufs_b);
    }
    const si: usize = eng.p2p_ar_seq & (p2p_ring_slots - 1);
    eng.p2p_ar_seq +%= 1;
    const sb = eng.p2p_ar_slot_bytes;
    var pna: i64 = count_a; var pnb: i64 = count_b;
    for (eng.ranks, 0..) |*rk, ri| {
        const peer = &eng.ranks[1 - ri];
        try eng.hip.setDevice(rk.device_id);
        var pba = bufs_a[ri]; var pbb = bufs_b[ri];
        var prem_buf = peer.p2p_in_buf + si * sb; var ploc_in = rk.p2p_in_buf + si * sb;
        var prem_flg = peer.p2p_in_flag + si * p2p_flag_stride; var ploc_flg = rk.p2p_in_flag + si * p2p_flag_stride;
        var ploc_seq = rk.p2p_seq + si * p2p_flag_stride;
        if (eng.capture_skip_flag and rk.d_actual_rows != 0) {
            var pskip: u64 = rk.d_actual_rows + 8;
            var args = [_]?*anyopaque{ &pba, &pna, &pbb, &pnb, &prem_buf, &ploc_in, &prem_flg, &ploc_flg, &ploc_seq, &pskip };
            try eng.hip.launchOn(rk.stream, rk.k.w16.p2p_ar_pair_cond, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
        } else {
            var args = [_]?*anyopaque{ &pba, &pna, &pbb, &pnb, &prem_buf, &ploc_in, &prem_flg, &ploc_flg, &ploc_seq };
            try eng.hip.launchOn(rk.stream, rk.k.w15.p2p_ar_pair_m8, .{ 1, 1, 1 }, .{ 512, 1, 1 }, 0, &args);
        }
    }
}

pub fn launchP2pArPairWres(eng: anytype, rows: i32, li: usize, n_b: i32) !void {
    const plat_chk: i32 = if (rows > 0) @divTrunc(n_b, rows) else 0;
    if (rows >= 4 and @rem(n_b, rows) == 0 and fp8_ring.canUseP2pFp8DecodeAr(eng, rows, @intCast(eng.cfg.dim), plat_chk))
        return fp8_ring.launchP2pFp8DecodeArPairWres(eng, rows, li, plat_chk);
    const si: usize = eng.p2p_ar_seq & (p2p_ring_slots - 1);
    eng.p2p_ar_seq +%= 1;
    const sb = eng.p2p_ar_slot_bytes;
    var pr = rows; var pdim: i32 = @intCast(eng.cfg.dim); var pnb = n_b; var plat: i32 = @divTrunc(n_b, rows);
    var pnres: i32 = @intCast(eng.cfg.wide_residual.num_residuals);
    var pmf: f32 = eng.cfg.wide_residual.max_forget; var peps: f32 = eng.cfg.norm_eps;
    for (eng.ranks, 0..) |*rk, ri| {
        const peer = &eng.ranks[1 - ri];
        try eng.hip.setDevice(rk.device_id);
        const l = &rk.layers[li];
        var pba = rk.mixer_out; var pbb = rk.latent_out;
        var prem_buf = peer.p2p_in_buf + si * sb; var ploc_in = rk.p2p_in_buf + si * sb;
        var prem_flg = peer.p2p_in_flag + si * p2p_flag_stride; var ploc_flg = rk.p2p_in_flag + si * p2p_flag_stride;
        var ploc_seq = rk.p2p_seq + si * p2p_flag_stride;
        var pst = rk.streams; var pwl = l.attn_conn.write_logit; var prl_w = l.attn_conn.retention_logit;
        var prl_r = l.ffn_conn.read_logit; var pnw = l.ffn_norm; var pout = rk.ffn_in;
        var pact: u64 = if (eng.exact_rows_active) rk.d_step_meta + 12 else if (eng.capture_exact_rows) rk.d_actual_rows else 0;
        const qm = ops_w15.nextConsumerQuantMode(eng, rk, li, 2, rows);
        const w20_ok = (eng.cfg.dim <= 4096 and (eng.cfg.dim & 31) == 0);
        if ((qm != 0 or (rows >= 9 and w20_ok)) and rows >= 1 and rows <= 256) {
            const gx: u32 = @intCast(if (rows <= 8) 1 else @min(rows, 32));
            const bx: u32 = if (rows <= 8) 512 else 256;
            var pq: u64 = if (qm != 0) rk.exl3_dense_xq else 0; var pqsc: u64 = if (qm != 0) rk.exl3_dense_xsc else 0; var pqm = qm;
            var args = [_]?*anyopaque{ &pba, &pr, &pdim, &pbb, &plat, &prem_buf, &ploc_in, &prem_flg, &ploc_flg, &ploc_seq, &pst, &pwl, &prl_w, &prl_r, &pnw, &pout, &pq, &pqsc, &pqm, &pact, &pnres, &pmf, &peps };
            try eng.hip.launchOn(rk.stream, rk.k.w15.w16_p2p_ar_pair_wres_exact_quant, .{ gx, 1, 1 }, .{ bx, 1, 1 }, 0, &args);
            if (qm != 0) rk.setDenseQuant(pout, qm, rows, pdim) else if (pout == rk.dense_q_src) rk.clearDenseQuant();
        } else if (rows >= 1 and rows <= 8) {
            var args = [_]?*anyopaque{ &pba, &pr, &pdim, &pbb, &plat, &prem_buf, &ploc_in, &prem_flg, &ploc_flg, &ploc_seq, &pst, &pwl, &prl_w, &prl_r, &pnw, &pout, &pact, &pnres, &pmf, &peps };
            try eng.hip.launchOn(rk.stream, rk.k.w15.p2p_ar_pair_wres_m8, .{ 1, 1, 1 }, .{ 512, 1, 1 }, 0, &args);
            if (pout == rk.dense_q_src) rk.clearDenseQuant();
        } else if (rows >= 9 and rows <= 256) {
            const gx: u32 = @intCast(if (rows <= 8) 1 else @min(rows, 32));
            var args = [_]?*anyopaque{ &pba, &pr, &pdim, &pbb, &plat, &prem_buf, &ploc_in, &prem_flg, &ploc_flg, &ploc_seq, &pst, &pwl, &prl_w, &prl_r, &pnw, &pout, &pact, &pnres, &pmf, &peps };
            try eng.hip.launchOn(rk.stream, rk.k.w15.p2p_ar_pair_wres_exact, .{ gx, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
            if (pout == rk.dense_q_src) rk.clearDenseQuant();
        } else {
            var args = [_]?*anyopaque{ &pba, &pr, &pdim, &pbb, &pnb, &prem_buf, &ploc_in, &prem_flg, &ploc_flg, &ploc_seq, &pst, &pwl, &prl_w, &prl_r, &pnw, &pout, &pnres, &pmf, &peps };
            try eng.hip.launchOn(rk.stream, rk.k.w10_p2p_ar_pair_wres, .{ 1, 1, 1 }, .{ 512, 1, 1 }, 0, &args);
            if (pout == rk.dense_q_src) rk.clearDenseQuant();
        }
    }
}

pub fn selectReadNorm(rk: anytype, read_li: ?usize, read_kind: u8) struct { rl: u64, nw: u64, out: u64 } {
    return switch (read_kind) {
        1 => .{ .rl = rk.layers[read_li.?].attn_conn.read_logit, .nw = rk.layers[read_li.?].attn_norm, .out = rk.norm_buf },
        2 => .{ .rl = rk.layers[read_li.?].ffn_conn.read_logit, .nw = rk.layers[read_li.?].ffn_norm, .out = rk.ffn_in },
        3 => .{ .rl = rk.layers[read_li.?].moe.shortcut_read_logit, .nw = rk.layers[read_li.?].moe.shortcut_pre_norm, .out = rk.shortcut_buf },
        4 => .{ .rl = rk.readout_logit, .nw = rk.final_norm, .out = rk.norm_buf },
        else => .{ .rl = 0, .nw = 0, .out = 0 },
    };
}

pub fn launchP2pArWres(eng: anytype, rows: i32, bufs: [2]u64, write_li: usize, write_is_ffn: bool, read_li: ?usize, read_kind: u8) !void {
    if (rows >= 4 and fp8_ring.canUseP2pFp8DecodeAr(eng, rows, @intCast(eng.cfg.dim), 0))
        return fp8_ring.launchP2pFp8DecodeArWres(eng, rows, bufs, write_li, write_is_ffn, read_li, read_kind);
    const si: usize = eng.p2p_ar_seq & (p2p_ring_slots - 1);
    eng.p2p_ar_seq +%= 1;
    const sb = eng.p2p_ar_slot_bytes;
    var pr = rows; var pnres: i32 = @intCast(eng.cfg.wide_residual.num_residuals);
    var pdim: i32 = @intCast(eng.cfg.dim); var pmf: f32 = eng.cfg.wide_residual.max_forget; var peps: f32 = eng.cfg.norm_eps;
    for (eng.ranks, 0..) |*rk, ri| {
        const peer = &eng.ranks[1 - ri];
        try eng.hip.setDevice(rk.device_id);
        const wconn = if (write_is_ffn) rk.layers[write_li].ffn_conn else rk.layers[write_li].attn_conn;
        var pbuf = bufs[ri];
        var prem_buf = peer.p2p_in_buf + si * sb; var ploc_in = rk.p2p_in_buf + si * sb;
        var prem_flg = peer.p2p_in_flag + si * p2p_flag_stride; var ploc_flg = rk.p2p_in_flag + si * p2p_flag_stride;
        var ploc_seq = rk.p2p_seq + si * p2p_flag_stride;
        var pst = rk.streams; var pwl = wconn.write_logit; var prl_w = wconn.retention_logit;
        const rn = selectReadNorm(rk, read_li, read_kind);
        var prl_r = rn.rl; var pnw = rn.nw; var pout = rn.out;
        var pact: u64 = if (eng.exact_rows_active) rk.d_step_meta + 12 else if (eng.capture_exact_rows) rk.d_actual_rows else 0;
        const qm = if (read_kind != 0) ops_w15.nextConsumerQuantMode(eng, rk, read_li, read_kind, rows) else 0;
        const w20_ok = (eng.cfg.dim <= 4096 and (eng.cfg.dim & 31) == 0);
        if ((qm != 0 or (rows >= 9 and w20_ok)) and rows >= 1 and rows <= 256) {
            const gx: u32 = @intCast(if (rows <= 8) 1 else @min(rows, 32));
            const bx: u32 = if (rows <= 8) 512 else 256;
            var pq: u64 = if (qm != 0) rk.exl3_dense_xq else 0; var pqsc: u64 = if (qm != 0) rk.exl3_dense_xsc else 0; var pqm = qm;
            var args = [_]?*anyopaque{ &pbuf, &prem_buf, &ploc_in, &prem_flg, &ploc_flg, &ploc_seq, &pst, &pwl, &prl_w, &prl_r, &pnw, &pout, &pq, &pqsc, &pqm, &pact, &pr, &pnres, &pdim, &pmf, &peps };
            try eng.hip.launchOn(rk.stream, rk.k.w15.w16_p2p_ar_wres_exact_quant, .{ gx, 1, 1 }, .{ bx, 1, 1 }, 0, &args);
            if (qm != 0) rk.setDenseQuant(pout, qm, rows, pdim) else if (pout != 0 and pout == rk.dense_q_src) rk.clearDenseQuant();
        } else if (rows >= 1 and rows <= 8) {
            var args = [_]?*anyopaque{ &pbuf, &prem_buf, &ploc_in, &prem_flg, &ploc_flg, &ploc_seq, &pst, &pwl, &prl_w, &prl_r, &pnw, &pout, &pact, &pr, &pnres, &pdim, &pmf, &peps };
            try eng.hip.launchOn(rk.stream, rk.k.w15.p2p_ar_wres_m8, .{ 1, 1, 1 }, .{ 512, 1, 1 }, 0, &args);
            if (pout != 0 and pout == rk.dense_q_src) rk.clearDenseQuant();
        } else if (rows >= 9 and rows <= 256) {
            const gx: u32 = @intCast(if (rows <= 8) 1 else @min(rows, 32));
            var args = [_]?*anyopaque{ &pbuf, &prem_buf, &ploc_in, &prem_flg, &ploc_flg, &ploc_seq, &pst, &pwl, &prl_w, &prl_r, &pnw, &pout, &pact, &pr, &pnres, &pdim, &pmf, &peps };
            try eng.hip.launchOn(rk.stream, rk.k.w15.p2p_ar_wres_exact, .{ gx, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
            if (pout != 0 and pout == rk.dense_q_src) rk.clearDenseQuant();
        } else {
            var args = [_]?*anyopaque{ &pbuf, &prem_buf, &ploc_in, &prem_flg, &ploc_flg, &ploc_seq, &pst, &pwl, &prl_w, &prl_r, &pnw, &pout, &pr, &pnres, &pdim, &pmf, &peps };
            try eng.hip.launchOn(rk.stream, rk.k.w10_p2p_ar_wres, .{ 1, 1, 1 }, .{ 512, 1, 1 }, 0, &args);
            if (pout != 0 and pout == rk.dense_q_src) rk.clearDenseQuant();
        }
    }
}
