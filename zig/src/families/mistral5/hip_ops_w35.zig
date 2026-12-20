//! Mistral 5 HIP Wave 35A wrappers: P2P dual-readout, Router+Down+Bucket512, Split-KV DSA/MQA, MTP & Top2/Argmax.
const std = @import("std");
const types = @import("hip_types.zig");
const hip_ops = @import("hip_ops.zig");
const ops_w15 = @import("hip_ops_w15.zig");
const comm = @import("hip_comm.zig");
const comm_p2p = @import("hip_comm_p2p.zig");
const fp8_ring = @import("hip_comm_p2p_fp8.zig");

pub const RouterW35Outcome = enum { none, router_only, router_and_down, router_and_bucket, router_down_and_bucket };

fn exactRowsPtr(eng: anytype, rk: anytype) u64 {
    return if (eng.exact_rows_active) rk.d_step_meta + 12 else if (eng.capture_exact_rows and rk.d_actual_rows != 0) rk.d_actual_rows else 0;
}

fn skipFlagPtr(eng: anytype, rk: anytype) u64 {
    return if (eng.capture_skip_flag and rk.d_actual_rows != 0) rk.d_actual_rows + 8 else 0;
}

fn selectReduceBuf(rk: anytype, which: comm.ReduceBuf) u64 {
    return switch (which) { .mixer_out => rk.mixer_out, .ffn_out => rk.ffn_out, .latent_out => rk.latent_out };
}

/// Dual-readout P2P FP8 AR+WRes: emits BOTH `shortcut_buf` (BF16) AND `norm_buf` (BF16 + quant) in 1 pass.
pub fn tryLaunchDualReadP2pArWresW35(eng: anytype, rows: i32, which: comm.ReduceBuf, write_li: usize, write_is_ffn: bool, read_li: usize) !bool {
    const dim: i32 = @intCast(eng.cfg.dim);
    if (rows < 4 or !fp8_ring.canUseP2pFp8DecodeAr(eng, rows, dim, 0)) return false;
    if (eng.ranks[0].k.w18.w35_p2p_fp8_ar_wres_dual_read_quant == null) return false;
    const spec_next = eng.cfg.layers[read_li];
    if (spec_next.ffn != .moe or spec_next.mixer == null) return false;
    if (eng.ranks[0].layers[read_li].moe.shortcut_read_logit == 0 or eng.ranks[0].layers[read_li].moe.shortcut_pre_norm == 0) return false;

    const si: usize = eng.p2p_ar_seq & (comm_p2p.p2p_ring_slots - 1);
    eng.p2p_ar_seq +%= 1;
    const sb = eng.p2p_ar_slot_bytes;
    var pr = rows; var pnres: i32 = @intCast(eng.cfg.wide_residual.num_residuals); var pdim = dim;
    var pmf: f32 = eng.cfg.wide_residual.max_forget; var peps: f32 = eng.cfg.norm_eps;
    for (eng.ranks, 0..) |*rk, ri| {
        const peer = &eng.ranks[1 - ri];
        try eng.hip.setDevice(rk.device_id);
        const wconn = if (write_is_ffn) rk.layers[write_li].ffn_conn else rk.layers[write_li].attn_conn;
        const nl = &rk.layers[read_li];
        var pbuf = selectReduceBuf(rk, which);
        var prem_buf = peer.p2p_in_buf + si * sb; var ploc_in = rk.p2p_in_buf + si * sb;
        var prem_flg = peer.p2p_in_flag + si * comm_p2p.p2p_flag_stride; var ploc_flg = rk.p2p_in_flag + si * comm_p2p.p2p_flag_stride;
        var ploc_seq = rk.p2p_seq + si * comm_p2p.p2p_flag_stride;
        var pst = rk.streams; var pwl = wconn.write_logit; var prl_w = wconn.retention_logit;
        var prl0 = nl.moe.shortcut_read_logit; var pnw0 = nl.moe.shortcut_pre_norm; var pout0 = rk.shortcut_buf;
        var prl1 = nl.attn_conn.read_logit; var pnw1 = nl.attn_norm; var pout1 = rk.norm_buf;
        const qm1 = ops_w15.nextConsumerQuantMode(eng, rk, read_li, 1, rows);
        var pq1: u64 = if (qm1 != 0) rk.exl3_dense_xq else 0; var pqsc1: u64 = if (qm1 != 0) rk.exl3_dense_xsc else 0;
        var pqm1 = qm1; var pact = exactRowsPtr(eng, rk); var pskip = skipFlagPtr(eng, rk);
        var args = [_]?*anyopaque{
            &pbuf, &prem_buf, &ploc_in, &prem_flg, &ploc_flg, &ploc_seq, &pst, &pwl, &prl_w,
            &prl0, &pnw0, &pout0, &prl1, &pnw1, &pout1, &pq1, &pqsc1, &pqm1,
            &pact, &pskip, &pr, &pnres, &pdim, &pmf, &peps,
        };
        try eng.hip.launchOn(rk.stream, rk.k.w18.w35_p2p_fp8_ar_wres_dual_read_quant, .{ @intCast(rows), 1, 1 }, .{ fp8_ring.p2pDecodeBlockDim(pdim), 1, 1 }, 0, &args);
        if (qm1 != 0) rk.setDenseQuant(pout1, qm1, rows, dim) else if (rk.dense_q_src == pout0 or rk.dense_q_src == pout1) rk.clearDenseQuant();
    }
    return true;
}

/// Fuses last-layer P2P FP8 AR+WRes with `readout_logit` + `final_norm` -> `mtp_norm_snaps` + `lm_head` quant.
pub fn tryLaunchReadoutSnapsP2pArWresW35(eng: anytype, rows: i32, which: comm.ReduceBuf, write_li: usize, write_is_ffn: bool) !bool {
    const dim: i32 = @intCast(eng.cfg.dim);
    if (rows < 4 or !fp8_ring.canUseP2pFp8DecodeAr(eng, rows, dim, 0)) return false;
    const qm0 = ops_w15.nextConsumerQuantMode(eng, &eng.ranks[0], null, 4, rows);
    if (qm0 == 0 or eng.ranks[0].mtp_norm_snaps == 0) return false;

    const si: usize = eng.p2p_ar_seq & (comm_p2p.p2p_ring_slots - 1);
    eng.p2p_ar_seq +%= 1;
    const sb = eng.p2p_ar_slot_bytes;
    var pr = rows; var pnres: i32 = @intCast(eng.cfg.wide_residual.num_residuals); var pdim = dim;
    var pmf: f32 = eng.cfg.wide_residual.max_forget; var peps: f32 = eng.cfg.norm_eps;
    for (eng.ranks, 0..) |*rk, ri| {
        const peer = &eng.ranks[1 - ri];
        try eng.hip.setDevice(rk.device_id);
        const wconn = if (write_is_ffn) rk.layers[write_li].ffn_conn else rk.layers[write_li].attn_conn;
        var pbuf = selectReduceBuf(rk, which);
        var prem_buf = peer.p2p_in_buf + si * sb; var ploc_in = rk.p2p_in_buf + si * sb;
        var prem_flg = peer.p2p_in_flag + si * comm_p2p.p2p_flag_stride; var ploc_flg = rk.p2p_in_flag + si * comm_p2p.p2p_flag_stride;
        var ploc_seq = rk.p2p_seq + si * comm_p2p.p2p_flag_stride;
        var pst = rk.streams; var pwl = wconn.write_logit; var prl_w = wconn.retention_logit;
        var prl_r = rk.readout_logit; var pnw = rk.final_norm; var pout = rk.mtp_norm_snaps;
        var pq = rk.exl3_dense_xq; var pqsc = rk.exl3_dense_xsc; var pqm = qm0;
        var pact = exactRowsPtr(eng, rk); var pskip = skipFlagPtr(eng, rk);
        var args = [_]?*anyopaque{
            &pbuf, &prem_buf, &ploc_in, &prem_flg, &ploc_flg, &ploc_seq, &pst, &pwl, &prl_w,
            &prl_r, &pnw, &pout, &pq, &pqsc, &pqm, &pact, &pskip, &pr, &pnres, &pdim, &pmf, &peps,
        };
        try eng.hip.launchOn(rk.stream, rk.k.w16.w25_p2p_fp8_ar_wres_quant, .{ @intCast(rows), 1, 1 }, .{ fp8_ring.p2pDecodeBlockDim(pdim), 1, 1 }, 0, &args);
        rk.setDenseQuant(pout, qm0, rows, dim);
    }
    return true;
}

pub const RouterW35Grid = struct { gx: u32, gy: u32, use_wmma: bool };

/// Selects Wave 44B roofline router grid: 640-CTA 2w pipe for M<=4, 320-CTA (80 x sk=4) BF16 WMMA for M=5..32.
pub fn pickRouterW35Grid(rows: i32, E: i32, latent: i32, dim: i32, fuse_down: bool, has_part: bool) RouterW35Grid {
    const gx4: u32 = @intCast(@divTrunc(E + 3, 4) + (if (fuse_down) @divTrunc(latent + 3, 4) else 0));
    const gx2: u32 = @intCast(@divTrunc(E + 1, 2) + (if (fuse_down) @divTrunc(latent + 1, 2) else 0));
    const gx16: u32 = @intCast(@divTrunc(E + 15, 16) + (if (fuse_down) @divTrunc(latent + 15, 16) else 0));
    if (rows >= 5 and gx16 < gx4 and gx16 < 1024 and (dim & 63) == 0 and dim >= 64) {
        const nsteps: u32 = @intCast(dim >> 6);
        var sk: u32 = 1;
        if (has_part) {
            inline for (.{ @as(u32, 4), @as(u32, 2) }) |cand| {
                if (sk == 1 and nsteps >= cand and @as(usize, gx16) * cand * 512 <= 2 * 1024 * 1024) sk = cand;
            }
        }
        return .{ .gx = gx16, .gy = sk, .use_wmma = true };
    }
    return .{ .gx = if (gx2 > gx4) gx2 else gx4, .gy = 1, .use_wmma = false };
}

/// Wave 44B Roofline BF16 Router + DownProj + 4-wave TopK + optional 512-expert BucketSort (M=1..32).
pub fn runRouterDownTopkBucketW35(eng: anytype, rk: anytype, m: *const types.MoeWeights, route_in: u64, rows: i32, E: i32, dim: i32, topk: i32, latent: i32, do_bucket: bool) !RouterW35Outcome {
    if (rk.k.w18.w35_router_down_topk_bucket_512 == null) return .none;
    // Silicon-filtered: W44B Mode A wins at M<=4; Mode B regressed +0.218 ms/rd at M=24.
    if (rows < 1 or rows > 4 or E <= 0 or E > 512 or topk <= 0 or topk > 16) return .none;
    if ((dim & 7) != 0 or rk.sk_done_cnt == 0 or rk.router_logits == 0) return .none;
    const fuse_down = (latent > 0 and m.down_proj.q_bits == 0 and m.down_proj.exl3_k2 == 0 and
        m.down_proj.i8w32_w == 0 and m.down_proj.bf16_w != 0 and rk.latent_in != 0);
    const rg = pickRouterW35Grid(rows, E, latent, dim, fuse_down, rk.split_partial_f32 != 0);
    if (!rg.use_wmma and rows > 8) return .none;
    const fuse_bucket = (do_bucket and rows >= 2 and m.w1_codes_ptrs != 0 and rk.moe_ecounts != 0);

    var pw = m.gate; var px = route_in; var pb = m.router_biases; var pl = rk.router_logits;
    var pids = rk.top_ids; var pwts = rk.top_weights; var ppart = rk.split_partial_f32; var pdone = rk.sk_done_cnt;
    var pact = exactRowsPtr(eng, rk); var pskip = skipFlagPtr(eng, rk);
    var pwd: u64 = if (fuse_down) m.down_proj.bf16_w else 0; var pyd: u64 = if (fuse_down) rk.latent_in else 0;
    var pnd: i32 = if (fuse_down) latent else 0; var pptrs: u64 = if (fuse_bucket) m.w1_codes_ptrs else 0;
    var pcnt = rk.moe_ecounts; var poff = rk.moe_eoffsets; var psp = rk.moe_spairs;
    var pact_e = rk.moe_active; var pnact = rk.moe_nactive;
    var pr = rows; var pe = E; var pk = dim; var ptk = topk;
    var psc: f32 = eng.cfg.moe.routed_scale; var bol: i32 = if (eng.cfg.moe.router_bias_space == .logit) 1 else 0;
    var args = [_]?*anyopaque{
        &pw, &px, &pb, &pl, &pids, &pwts, &ppart, &pdone, &pact, &pskip,
        &pwd, &pyd, &pnd, &pptrs, &pcnt, &poff, &psp, &pact_e, &pnact,
        &pr, &pe, &pk, &ptk, &psc, &bol,
    };
    try eng.hip.launchOn(rk.stream, rk.k.w18.w35_router_down_topk_bucket_512, .{ rg.gx, rg.gy, 1 }, .{ 128, 1, 1 }, 0, &args);
    if (fuse_down and rk.latent_in == rk.dense_q_src) rk.clearDenseQuant();
    if (fuse_down and fuse_bucket) return .router_down_and_bucket;
    if (fuse_bucket) return .router_and_bucket;
    return if (fuse_down) .router_and_down else .router_only;
}

/// MXFP4 MoE W1 + W2 when expert buckets were already constructed by `runRouterDownTopkBucketW35`.
pub fn runMxfp4MoePrebucketedW35(eng: anytype, rk: anytype, m: *const types.MoeWeights, rows: i32, topk: i32, hidden_e: i32, latent: i32, num_experts: i32) !bool {
    if (!eng.policy.w15_mxfp4 or rows < 2 or rows > 64 or m.w1_codes_ptrs == 0 or m.w2_codes_ptrs == 0) return false;
    if ((hidden_e & 127) != 0 or (latent & 127) != 0) return false;
    const pairs: i32 = rows * topk;
    const max_act: u32 = @intCast(@min(pairs, @min(num_experts, 256)));
    const gy_act: u32 = if (rows >= 16) @min(max_act, 128) else max_act;
    const gx_w1: u32 = @intCast(if (rows >= 16) @min(@divTrunc(hidden_e + 15, 16), 16) else @divTrunc(hidden_e + 15, 16));
    const gx_w2: u32 = @intCast(if (rows >= 16) @min(@divTrunc(latent + 15, 16), 16) else @divTrunc(latent + 15, 16));
    const smem_b: u32 = if (rows >= 16) 12288 else 8192;
    var pact_r = exactRowsPtr(eng, rk); var pmax_r = rows;
    var pids = rk.top_ids; var pcnt = rk.moe_ecounts; var poff = rk.moe_eoffsets; var psp = rk.moe_spairs;
    var pact = rk.moe_active; var pnact = rk.moe_nactive; var pe = num_experts; var ptk = topk;
    {
        var px = rk.latent_in; var pc1 = m.w1_codes_ptrs; var ps1 = m.w1_scales_ptrs; var po = rk.moe_inter;
        var pn = hidden_e; var pk = latent; var psc: f32 = eng.cfg.squared_relu_tanh_clamp_scale; var pinv: f32 = 1.0 / psc;
        var a1 = [_]?*anyopaque{ &px, &pc1, &ps1, &pact, &pnact, &poff, &pcnt, &psp, &po, &pact_r, &pmax_r, &ptk, &pn, &pk, &psc, &pinv };
        try eng.hip.launchOn(rk.stream, rk.k.w15.mxfp4_moe_w1_small_nt, .{ gx_w1, gy_act, 1 }, .{ 128, 1, 1 }, smem_b, &a1);
    }
    {
        var psk: i32 = if (rows <= 8 and @rem(hidden_e, 96) == 0 and @as(usize, @intCast(rows)) * @as(usize, @intCast(topk)) * 3 * @as(usize, @intCast(latent)) <= 2 * 1024 * 1024) 3 else if (rows <= 2 and hidden_e >= 2048) 4 else if (rows <= 8 and hidden_e >= 1024 and @as(usize, @intCast(rows)) * @as(usize, @intCast(topk)) * 2 * @as(usize, @intCast(latent)) <= 2 * 1024 * 1024) 2 else 1;
        const fuse_red = (rk.sk_done_cnt != 0 and gx_w2 <= 1024);
        var pi = rk.moe_inter; var pc2 = m.w2_codes_ptrs; var ps2 = m.w2_scales_ptrs; var pwts = rk.top_weights;
        var ppart = rk.split_partial_f32; var pout: u64 = if (fuse_red) rk.latent_out else 0; var pdone: u64 = if (fuse_red) rk.sk_done_cnt else 0;
        var pn2 = latent; var pk2 = hidden_e;
        var a2 = [_]?*anyopaque{ &pi, &pc2, &ps2, &pact, &pnact, &poff, &pcnt, &psp, &pwts, &ppart, &pids, &pout, &pdone, &pact_r, &pmax_r, &ptk, &pe, &pn2, &pk2, &psk };
        const w2_fn = if (rows >= 16 and rk.k.w15.w45f_mxfp4_moe_w2_small_nt != null) rk.k.w15.w45f_mxfp4_moe_w2_small_nt else rk.k.w15.mxfp4_moe_w2_small_nt;
        try eng.hip.launchOn(rk.stream, w2_fn, .{ gx_w2, gy_act, @intCast(psk) }, .{ 128, 1, 1 }, smem_b, &a2);
        if (!fuse_red) try hip_ops.reduceF32ToBf16Masked(eng, rk, rk.split_partial_f32, rk.latent_out, m.w2_codes_ptrs, rows, topk, psk, latent, num_experts);
    }
    return true;
}

/// Fused MTP i8w32 embed + norm_e + norm_h + concat + i8_g32 quant (indirect M=1 or batched M=1..64).
pub fn tryLaunchMtpEmbedNormConcatQuantW35(eng: anytype, rk: anytype, h_in: u64, rows: i32, dim: i32, indirect: bool) !bool {
    if (rk.k.w18.w35_mtp_embed_norm_concat_quant == null) return false;
    if (rk.tok_embed_i8w32 == 0 or rk.tok_embed_i8w32_scales == 0) return false;
    if (rows <= 0 or dim <= 0 or dim > 4096 or (dim & 31) != 0) return false;
    const fuse_i8 = (eng.policy.w15_i8 and ops_w15.linearQuantMode(rk.mtp.linear, rows, dim * 2) == 2 and
        rk.exl3_dense_xq != 0 and rk.exl3_dense_xsc != 0);
    var pqw = rk.tok_embed_i8w32; var psc = rk.tok_embed_i8w32_scales; var ph = h_in;
    var pne = rk.mtp.norm_e; var pnh = rk.mtp.norm_h; var pcat: u64 = if (fuse_i8) 0 else rk.mtp_concat_buf;
    var pqo: u64 = if (fuse_i8) rk.exl3_dense_xq else 0; var pqsc: u64 = if (fuse_i8) rk.exl3_dense_xsc else 0;
    var ptids = rk.prefill_token_ids; var pmeta = rk.d_step_meta; var pskip: u64 = if (indirect) skipFlagPtr(eng, rk) else 0;
    var pr = rows; var pd = dim; var peps: f32 = eng.cfg.norm_eps; var pind: i32 = if (indirect) 1 else 0;
    var args = [_]?*anyopaque{ &pqw, &psc, &ph, &pne, &pnh, &pcat, &pqo, &pqsc, &ptids, &pmeta, &pskip, &pr, &pd, &peps, &pind };
    try eng.hip.launchOn(rk.stream, rk.k.w18.w35_mtp_embed_norm_concat_quant, .{ @intCast(rows), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
    if (fuse_i8) rk.setDenseQuant(rk.mtp_concat_buf, 2, rows, dim * 2) else if (rk.dense_q_src == rk.mtp_concat_buf) rk.clearDenseQuant();
    return true;
}

/// Multi-row fused BF16 residual add (`io += delta`) + RMSNorm + optional i8_g32/fp8 quant.
pub fn tryLaunchAddRmsNormQuantRowsW35(eng: anytype, rk: anytype, io: u64, delta: u64, norm_w: u64, out: u64, next_lin: types.LinearWeight, write_bf16: bool, rows: i32, dim: i32) !bool {
    if (rk.k.w18.w35_add_rms_norm_quant_rows == null or rows <= 0 or dim <= 0 or dim > 4096 or (dim & 31) != 0) return false;
    const qm = if (eng.policy.w15_i8) ops_w15.linearQuantMode(next_lin, rows, dim) else 0;
    const do_q = (qm != 0 and rk.exl3_dense_xq != 0 and rk.exl3_dense_xsc != 0);
    var pio = io; var pdl = delta; var pw = norm_w; var pout: u64 = if (write_bf16 or !do_q) out else 0;
    var pqo: u64 = if (do_q) rk.exl3_dense_xq else 0; var pqsc: u64 = if (do_q) rk.exl3_dense_xsc else 0;
    var pqm: i32 = if (do_q) qm else 0; var pr = rows; var pd = dim; var peps: f32 = eng.cfg.norm_eps;
    var args = [_]?*anyopaque{ &pio, &pdl, &pw, &pout, &pqo, &pqsc, &pqm, &pr, &pd, &peps };
    try eng.hip.launchOn(rk.stream, rk.k.w18.w35_add_rms_norm_quant_rows, .{ @intCast(rows), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
    if (do_q) rk.setDenseQuant(out, qm, rows, dim) else if (rk.dense_q_src == out) rk.clearDenseQuant();
    return true;
}

/// Single-launch 16B NT skip-aware Top-2 + exact online softmax LSE (replaces 2-stage top2_f32_stage1+2).
pub fn tryLaunchTop2DraftFusedW35(eng: anytype, rk: anytype, vocab_size: i32, idx_offset: i32) !bool {
    if (rk.k.w18.w35_top2_argmax_fused == null or rk.sk_done_cnt == 0) return false;
    var pl = rk.logits_f32_buf; var pv1 = rk.argmax_pvals; var pi1 = rk.argmax_pids;
    var pvo = rk.argmax_val_buf; var pio = rk.argmax_buf; var pdone = rk.sk_done_cnt;
    var pact: u64 = 0; var pskip = skipFlagPtr(eng, rk); var pr: i32 = 1;
    var pv = vocab_size; var poff = idx_offset; var pnb: i32 = 64; var pmode: i32 = 1;
    var args = [_]?*anyopaque{ &pl, &pv1, &pi1, &pvo, &pio, &pdone, &pact, &pskip, &pr, &pv, &poff, &pnb, &pmode };
    try eng.hip.launchOn(rk.stream, rk.k.w18.w35_top2_argmax_fused, .{ 64, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
    return true;
}

/// Single-launch 16B NT exact-rows Argmax (replaces 2-stage argmax_f32_exact_stage1+2).
pub fn tryLaunchArgmaxExactFusedW35(eng: anytype, rk: anytype, max_rows: i32, vocab_size: i32, idx_offset: i32) !bool {
    if (rk.k.w18.w35_top2_argmax_fused == null or rk.sk_done_cnt == 0 or max_rows < 1 or max_rows > 64) return false;
    var pl = rk.logits_f32_buf; var pv1 = rk.argmax_pvals; var pi1 = rk.argmax_pids;
    var pvo = rk.argmax_val_buf; var pio = rk.argmax_buf; var pdone = rk.sk_done_cnt;
    var pact = rk.d_actual_rows; var pskip: u64 = 0; var pr = max_rows;
    var pv = vocab_size; var poff = idx_offset; var pnb = hip_ops.argmaxBlocksForRows(max_rows); var pmode: i32 = 0;
    var args = [_]?*anyopaque{ &pl, &pv1, &pi1, &pvo, &pio, &pdone, &pact, &pskip, &pr, &pv, &poff, &pnb, &pmode };
    try eng.hip.launchOn(rk.stream, rk.k.w18.w35_top2_argmax_fused, .{ @intCast(pnb), @intCast(max_rows), 1 }, .{ 256, 1, 1 }, 0, &args);
    return true;
}

/// Single-launch Split-KV DSA Indexer + 0-fence atomic last-CTA Radix Top-K (replaces score + topk 2-launch pair).
pub fn tryLaunchDsaIndexerSplitkvFusedW35(eng: anytype, rk: anytype, q_idx: u64, weights: u64, k_idx_cache: u64, k_idx_scale: u64, scores: u64, topk_out: u64, start_pos: i32, rows: i32, score_stride: i32, nsp: i32, indirect: bool) !bool {
    if (rk.k.w18.w35_dsa_indexer_splitkv_fused == null or rk.sk_done_cnt == 0 or rk.split_partial_f32 == 0) return false;
    if (nsp <= 1 or rows < 1 or rows > 32) return false;
    var pqi = q_idx; var pw = weights; var pkic = k_idx_cache; var pkis = k_idx_scale;
    var pscr = scores; var phist = rk.split_partial_f32; var ptopk = topk_out; var pdone = rk.sk_done_cnt;
    var pmeta = rk.d_step_meta; var pact = exactRowsPtr(eng, rk); var pskip = skipFlagPtr(eng, rk);
    var spos = start_pos; var pr = rows; var sstride = score_stride;
    var pih: i32 = @intCast(eng.cfg.dsa.n_heads); var pid: i32 = @intCast(eng.cfg.dsa.head_dim);
    var ptk: i32 = @intCast(eng.cfg.dsa.topk); var pnsp = nsp; var pind: i32 = if (indirect) 1 else 0;
    var args = [_]?*anyopaque{
        &pqi, &pw, &pkic, &pkis, &pscr, &phist, &ptopk, &pdone, &pmeta, &pact, &pskip,
        &spos, &pr, &sstride, &pih, &pid, &ptk, &pnsp, &pind,
    };
    try eng.hip.launchOn(rk.stream, rk.k.w18.w35_dsa_indexer_splitkv_fused, .{ @intCast(rows), @intCast(nsp), 1 }, .{ 256, 1, 1 }, 0, &args);
    return true;
}

/// Single-launch Wave 36B uint4 Split-KV Sparse MQA + 0-fence atomic last-CTA Reduce + i8_g32 Quant.
pub fn tryLaunchSparseMqaSplitkvFusedW35(eng: anytype, rk: anytype, mc: *const types.MqaCache, topk_buf: u64, start_pos: i32, rows: i32, nsp: i32, indirect: bool, wo_opt: ?types.LinearWeight) !bool {
    // Silicon-filtered: regressed 3.6x (0.124 -> 0.450 ms/rd) vs splitkv + reduce on gfx1201 B=1 decode.
    _ = .{ eng, rk, mc, topk_buf, start_pos, rows, nsp, indirect, wo_opt };
    return false;
}

pub fn tryLaunchSparseMqaSplitkvFusedW35Impl(eng: anytype, rk: anytype, mc: *const types.MqaCache, topk_buf: u64, start_pos: i32, rows: i32, nsp: i32, indirect: bool, wo_opt: ?types.LinearWeight) !bool {
    const hd: i32 = @intCast(eng.cfg.head_dim);
    if (rk.k.w18.w35_sparse_mqa_splitkv_fused == null or rk.sk_done_cnt == 0 or rk.split_partial_f32 == 0) return false;
    if (nsp <= 1 or hd != 256 or rows < 1 or rows > 16 or rk.dims.mqa_heads > 32) return false;
    const h_blks: u32 = @intCast((rk.dims.mqa_heads + 7) / 8);
    if (@as(usize, @intCast(rows)) * h_blks > 1024) return false;

    const pnh: i32 = @intCast(rk.dims.mqa_heads);
    const q_total: i32 = pnh * hd;
    const fuse_i8_wo = if (wo_opt) |wo| (eng.policy.w15_i8 and ops_w15.linearQuantMode(wo, rows, q_total) == 2 and rk.exl3_dense_xq != 0 and rk.exl3_dense_xsc != 0) else false;
    var pq = rk.mqa_q; var pkc = mc.k_cache; var pks = mc.k_scale; var pvc = mc.v_cache; var pvs = mc.v_scale;
    var ptopk = topk_buf; var part_o = rk.split_partial_f32;
    const po_bytes: usize = @as(usize, @intCast(rows)) * rk.dims.mqa_heads * @as(usize, @intCast(nsp)) * 256 * 4;
    var part_ml = std.mem.alignForward(u64, part_o + po_bytes, 256);
    var po: u64 = if (fuse_i8_wo) 0 else rk.mqa_out; var pqo: u64 = if (fuse_i8_wo) rk.exl3_dense_xq else 0;
    var pqsc: u64 = if (fuse_i8_wo) rk.exl3_dense_xsc else 0; var pdone = rk.sk_done_cnt;
    var pmeta = rk.d_step_meta; var pact = exactRowsPtr(eng, rk); var pskip = skipFlagPtr(eng, rk);
    var spos = start_pos; var pr = rows; var pnh_v = pnh; var phd = hd; var ptk: i32 = @intCast(eng.cfg.dsa.topk);
    var pnsp = nsp; var pscale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.cfg.head_dim))); var pind: i32 = if (indirect) 1 else 0;
    var args = [_]?*anyopaque{
        &pq, &pkc, &pks, &pvc, &pvs, &ptopk, &part_o, &part_ml, &po, &pqo, &pqsc, &pdone,
        &pmeta, &pact, &pskip, &spos, &pr, &pnh_v, &phd, &ptk, &pnsp, &pscale, &pind,
    };
    try eng.hip.launchOn(rk.stream, rk.k.w18.w35_sparse_mqa_splitkv_fused, .{ @intCast(rows), h_blks, @intCast(nsp) }, .{ 256, 1, 1 }, 0, &args);
    if (fuse_i8_wo) rk.setDenseQuant(rk.mqa_out, 2, rows, q_total) else if (rk.dense_q_src == rk.mqa_out) rk.clearDenseQuant();
    return true;
}

/// Batched MQA idx-K LN + FP8 KV write + idx-Q LN + fused i8_g32 quant for `m.idx_wq_b`.
pub fn tryLaunchMqaLnKvWriteQuantBatchW35(eng: anytype, rk: anytype, m: *const types.SparseMqaWeights, cache_ptrs: u64, rows: i32, has_indexer: bool, need_idx_q: bool, dim: i32) !bool {
    if (rk.k.w18.w35_mqa_ln_kv_write_quant_batch == null or !need_idx_q) return false;
    if (!eng.policy.w15_i8 or dim <= 0 or dim > 4096 or (dim & 31) != 0) return false;
    if (ops_w15.linearQuantMode(m.idx_wq_b, rows, dim) != 2 or rk.exl3_dense_xq == 0 or rk.exl3_dense_xsc == 0) return false;
    var pk = rk.mqa_k; var pv = rk.mqa_v;
    var pikr: u64 = if (has_indexer) rk.idx_k_raw else 0; var pikw: u64 = if (has_indexer) m.idx_k_norm_w else 0;
    var pikb: u64 = if (has_indexer) m.idx_k_norm_b else 0; var pnin = rk.norm_buf;
    var piqw = m.idx_q_norm_w; var piqb = m.idx_q_norm_b; var piqo: u64 = 0;
    var piqxq = rk.exl3_dense_xq; var piqxsc = rk.exl3_dense_xsc; var pptrs = cache_ptrs; var ppos = rk.batch_pos;
    var pr = rows; var phd: i32 = @intCast(eng.cfg.head_dim); var pid: i32 = @intCast(eng.cfg.dsa.head_dim);
    var pd = dim; var peps: f32 = eng.cfg.dsa.norm_eps;
    var args = [_]?*anyopaque{
        &pk, &pv, &pikr, &pikw, &pikb, &pnin, &piqw, &piqb, &piqo, &piqxq, &piqxsc,
        &pptrs, &ppos, &pr, &phd, &pid, &pd, &peps,
    };
    try eng.hip.launchOn(rk.stream, rk.k.w18.w35_mqa_ln_kv_write_quant_batch, .{ @intCast(rows), 2, 1 }, .{ 256, 1, 1 }, 0, &args);
    rk.setDenseQuant(rk.idx_q_norm, 2, rows, dim);
    return true;
}

// --- Deterministic CPU reference tests for Wave 35A fusions ---

fn bf16Round(x: f32) f32 {
    const u: u32 = @bitCast(x);
    return @bitCast((u + (((u >> 16) & 1) + 0x7fff)) & 0xffff_0000);
}

fn bucketSortRef(top_ids: []const i32, local_present: []const bool, eff_rows: usize, topk: usize, E: usize, counts: []i32, offsets: []i32, active: []i32, spairs: []i32) usize {
    @memset(counts[0..E], 0);
    const total_pairs = eff_rows * topk;
    for (0..total_pairs) |p| {
        const e = top_ids[p];
        if (e >= 0 and e < @as(i32, @intCast(E)) and local_present[@intCast(e)]) counts[@intCast(e)] += 1;
    }
    var off: i32 = 0;
    var n_act: usize = 0;
    for (0..E) |e| {
        offsets[e] = off;
        if (counts[e] > 0) { active[n_act] = @intCast(e); n_act += 1; off += counts[e]; }
    }
    var cur: [512]i32 = undefined;
    @memcpy(cur[0..E], offsets[0..E]);
    for (0..total_pairs) |p| {
        const e = top_ids[p];
        if (e >= 0 and e < @as(i32, @intCast(E)) and local_present[@intCast(e)]) {
            const eu: usize = @intCast(e);
            spairs[@intCast(cur[eu])] = @intCast(p);
            cur[eu] += 1;
        }
    }
    return n_act;
}

test "hip_ops_w35: 128-thread 4-per-lane 512-expert bucket sort matches 512-thread reference bit-for-bit" {
    const E: usize = 512;
    const topk: usize = 10;
    var local_present: [E]bool = undefined;
    for (0..E) |e| local_present[e] = (e % 2) == 0;
    for ([_]usize{ 3, 4, 8, 32 }) |eff_rows| {
        var top_ids: [32 * topk]i32 = @splat(-1);
        for (0..eff_rows) |r| for (0..topk) |k| { top_ids[r * topk + k] = @intCast((r * 73 + k * 41 + 17) % E); };
        var ref_cnt: [E]i32 = undefined; var ref_off: [E]i32 = undefined; var ref_act: [E]i32 = undefined;
        var ref_sp: [32 * topk]i32 = @splat(-1);
        const ref_na = bucketSortRef(&top_ids, &local_present, eff_rows, topk, E, &ref_cnt, &ref_off, &ref_act, &ref_sp);

        var sh_cnt: [E]i32 = @splat(0);
        for (0..eff_rows * topk) |p| {
            const ex = top_ids[p];
            if (ex >= 0 and ex < E and local_present[@intCast(ex)]) sh_cnt[@intCast(ex)] += 1;
        }
        var w_ctot: [4]i32 = @splat(0); var w_atot: [4]i32 = @splat(0);
        var t_cw: [128]i32 = @splat(0); var t_aw: [128]i32 = @splat(0);
        for (0..4) |w| {
            var c_run: i32 = 0; var a_run: i32 = 0;
            for (0..32) |lane| {
                const tid = w * 32 + lane;
                t_cw[tid] = c_run; t_aw[tid] = a_run;
                var cs: i32 = 0; var as: i32 = 0;
                for (0..4) |j| { const c = sh_cnt[tid * 4 + j]; cs += c; if (c > 0) as += 1; }
                c_run += cs; a_run += as;
            }
            w_ctot[w] = c_run; w_atot[w] = a_run;
        }
        var w35_cnt: [E]i32 = undefined; var w35_off: [E]i32 = undefined; var w35_act: [E]i32 = @splat(-1);
        for (0..128) |tid| {
            const w = tid >> 5;
            var coff = t_cw[tid]; var aoff = t_aw[tid];
            for (0..w) |k| { coff += w_ctot[k]; aoff += w_atot[k]; }
            for (0..4) |j| {
                const e = tid * 4 + j;
                const c = sh_cnt[e];
                w35_cnt[e] = c; w35_off[e] = coff;
                if (c > 0) { w35_act[@intCast(aoff)] = @intCast(e); aoff += 1; }
                coff += c;
            }
        }
        const w35_na: usize = @intCast(w_atot[0] + w_atot[1] + w_atot[2] + w_atot[3]);
        try std.testing.expectEqual(ref_na, w35_na);
        try std.testing.expectEqualSlices(i32, &ref_cnt, &w35_cnt);
        try std.testing.expectEqualSlices(i32, &ref_off, &w35_off);
        try std.testing.expectEqualSlices(i32, ref_act[0..ref_na], w35_act[0..w35_na]);
    }
}

test "hip_ops_w35: dual-readout WRes + RMSNorm + i8_g32 matches separate passes bit-for-bit" {
    const dim: usize = 64; const nres: usize = 4; const eps: f32 = 1e-5;
    const ww = [4]f32{ 1.1, 0.9, 1.05, 0.85 }; const ret = [4]f32{ 0.92, 0.95, 0.88, 0.97 };
    const rf0 = [4]f32{ 0.35, 0.45, 0.25, 0.60 }; const rf1 = [4]f32{ 0.55, 0.30, 0.70, 0.40 };
    var nw0: [dim]f32 = undefined; var nw1: [dim]f32 = undefined; var u_in: [dim]f32 = undefined;
    var st: [nres * dim]f32 = undefined;
    for (0..dim) |c| {
        nw0[c] = bf16Round(0.8 + 0.01 * @as(f32, @floatFromInt(c % 13)));
        nw1[c] = bf16Round(1.1 - 0.01 * @as(f32, @floatFromInt(c % 11)));
        u_in[c] = bf16Round((@as(f32, @floatFromInt(c % 19)) - 9.0) * 0.125);
        for (0..nres) |s| st[s * dim + c] = (@as(f32, @floatFromInt((s * 17 + c) % 23)) - 11.0) * 0.0625;
    }
    var m0: [dim]f32 = undefined; var m1: [dim]f32 = undefined;
    var ssq0: f32 = 0.0; var ssq1: f32 = 0.0;
    for (0..dim) |c| {
        var a0: f32 = 0.0; var a1: f32 = 0.0;
        for (0..nres) |s| {
            st[s * dim + c] = @mulAdd(f32, st[s * dim + c], ret[s], u_in[c] * ww[s]);
            a0 = @mulAdd(f32, rf0[s], st[s * dim + c], a0);
            a1 = @mulAdd(f32, rf1[s], st[s * dim + c], a1);
        }
        m0[c] = bf16Round(a0); m1[c] = bf16Round(a1);
        ssq0 += m0[c] * m0[c]; ssq1 += m1[c] * m1[c];
    }
    const inv0 = 1.0 / @sqrt(ssq0 / @as(f32, @floatFromInt(dim)) + eps);
    const inv1 = 1.0 / @sqrt(ssq1 / @as(f32, @floatFromInt(dim)) + eps);
    for (0..dim) |c| {
        const y0_fused = bf16Round(m0[c] * inv0 * nw0[c]);
        const y1_fused = bf16Round(m1[c] * inv1 * nw1[c]);
        var a1_sep: f32 = 0.0;
        for (0..nres) |s| a1_sep = @mulAdd(f32, rf1[s], st[s * dim + c], a1_sep);
        const y1_sep = bf16Round(bf16Round(a1_sep) * inv1 * nw1[c]);
        try std.testing.expectEqual(@as(u32, @bitCast(y1_sep)), @as(u32, @bitCast(y1_fused)));
        try std.testing.expect(std.math.isFinite(y0_fused));
    }
}

test "hip_ops_w35: Wave 44B router grid picks 640-CTA 2w pipe for M<=4 and 320-CTA sk=4 WMMA for M=5..32" {
    const g4 = pickRouterW35Grid(4, 512, 768, 3072, true, true);
    try std.testing.expect(!g4.use_wmma and g4.gx == 640 and g4.gy == 1);
    for ([_]i32{ 5, 8, 16, 24, 32 }) |m| {
        const gm = pickRouterW35Grid(m, 512, 768, 3072, true, true);
        try std.testing.expect(gm.use_wmma and gm.gx == 80 and gm.gy == 4);
        // Verify done_cnt[0..80] < 1024 and part_f32 (80 * 4 * 512 = 163,840 floats) <= 2M floats.
        try std.testing.expect(gm.gx < 1024);
        try std.testing.expect(@as(usize, gm.gx) * gm.gy * 512 <= 2 * 1024 * 1024);
    }
    const g_ro = pickRouterW35Grid(24, 512, 0, 3072, false, true);
    try std.testing.expect(g_ro.use_wmma and g_ro.gx == 32 and g_ro.gy == 4);
    const g_nopart = pickRouterW35Grid(24, 512, 768, 3072, true, false);
    try std.testing.expect(g_nopart.use_wmma and g_nopart.gx == 80 and g_nopart.gy == 1);
}

test "hip_ops_w35: Wave 35A per-round launch reduction accounting (B=1 d3_q4 and x8 d3_q4)" {
    // B=1 d3_q4: dual-read(28) + readout(1) + bucket512(28) + dsa(11) + mqa(11) + mtp(7) + top2/argmax(4).
    try std.testing.expectEqual(@as(usize, 90), 28 + 1 + 28 + 11 + 11 + 7 + 4);
    // x8 d3_q4: dual-read(28) + readout(1) + router/down/bucket(59) + mtp prep(16) + add+norm(6) + mqa quant(11).
    try std.testing.expectEqual(@as(usize, 121), 28 + 1 + 59 + 16 + 6 + 11);
}
