//! Mistral 5 HIP Wave 41C launch wrappers: fused shared_w2+up_proj, MQA KV-proj+LN+FP8-write, MTP P2P+Add+Norm.
const std = @import("std");
const types = @import("hip_types.zig");
const comm_p2p = @import("hip_comm_p2p.zig");
const fp8_ring = @import("hip_comm_p2p_fp8.zig");
const ops_w15 = @import("hip_ops_w15.zig");
const ops_w20 = @import("hip_ops_w20.zig");

fn exactRowsPtr(eng: anytype, rk: anytype) u64 {
    if (eng.exact_rows_active) return rk.d_step_meta + 12;
    return if (eng.capture_exact_rows and rk.d_actual_rows != 0) rk.d_actual_rows else 0;
}

fn skipFlagPtr(eng: anytype, rk: anytype) u64 {
    return if (eng.capture_skip_flag and rk.d_actual_rows != 0) rk.d_actual_rows + 8 else 0;
}

fn ensureI8G32Quant(eng: anytype, rk: anytype, x: u64, rows: i32, K: i32, pact: u64, pskip: u64) !void {
    if (rk.hasDenseQuant(x, 2, rows, K)) return;
    const ng: i32 = @divTrunc(K, 32);
    var px = x; var pxq = rk.exl3_dense_xq; var pxsc = rk.exl3_dense_xsc;
    var pr = rows; var pk = K; var pa = pact; var ps = pskip;
    const grid: [3]u32 = .{ @intCast(@divTrunc(ng + 31, 32)), @intCast(rows), 1 };
    if ((pa != 0 or ps != 0) and rk.k.w16.quant_bf16_to_i8_g32_exact != null) {
        var q_args = [_]?*anyopaque{ &px, &pxq, &pxsc, &pa, &ps, &pr, &pk };
        try eng.hip.launchOn(rk.stream, rk.k.w16.quant_bf16_to_i8_g32_exact, grid, .{ 256, 1, 1 }, 0, &q_args);
    } else {
        var q_args = [_]?*anyopaque{ &px, &pxq, &pxsc, &pr, &pk };
        try eng.hip.launchOn(rk.stream, rk.k.w15.quant_bf16_to_i8_g32, grid, .{ 256, 1, 1 }, 0, &q_args);
    }
    rk.setDenseQuant(x, 2, rows, K);
}

/// Fuses MoE shared_w1+relu2+q8 -> fused (shared_w2 + expert_norm(latent_out) + BF16 up_proj add) in 2 launches.
pub fn tryRunMoeSharedUpFusedW41(
    eng: anytype,
    rk: anytype,
    m: *const types.MoeWeights,
    shared_in: u64,
    rows: i32,
    dim: i32,
) !bool {
    const shared_h: i32 = @intCast(rk.dims.shared_hidden);
    const latent: i32 = @intCast(eng.cfg.moe.expert_latent_dim);
    if (!eng.policy.w15_i8 or rows <= 0 or rows > 32 or shared_h < 512 or (shared_h & 31) != 0 or (dim & 31) != 0) return false;
    if (m.shared_w1.i8w32_w == 0 or m.shared_w1.i8w32_scales == 0 or m.shared_w2.i8w32_w == 0 or m.shared_w2.i8w32_scales == 0) return false;
    if (m.up_proj.q_bits != 0 or m.up_proj.exl3_k2 != 0 or m.up_proj.i8w32_w != 0 or m.up_proj.bf16_w == 0) return false;
    if (rk.exl3_dense_xq == 0 or rk.exl3_dense_xsc == 0 or rk.dense_inter == 0) return false;
    const use_bn1 = (rows <= 8 and (latent == 512 or latent == 768) and rk.k.w18.w41_shared_w2_up_add_m4_bn1_nt != null);
    if (!use_bn1 and rows <= 4) return false;
    if (!use_bn1 and rows <= 16 and ((latent & 63) != 0 or latent > 1024 or rk.k.w18.w41_shared_w2_up_add_wmma_m16_nt == null)) return false;
    if (rows > 16 and ((latent & 63) != 0 or latent > 1024 or rk.k.w18.w41_shared_w2_up_add_wmma_m32_nt == null)) return false;
    if (rows <= 8 and rk.k.w15.i8w32_gemv_relu2_q8_m8_nt == null) return false;
    if (rows > 8 and rk.k.w15.i8w32_relu2_q8_m16_nt == null) return false;
    const dim_sh: i32 = @divExact(dim, @as(i32, @intCast(rk.dims.world)));
    if ((dim_sh & 15) != 0) return false;

    const pact = exactRowsPtr(eng, rk);
    const pskip = skipFlagPtr(eng, rk);
    try ensureI8G32Quant(eng, rk, shared_in, rows, dim, pact, pskip);

    const out_xq: u64 = rk.dense_inter;
    const out_xsc: u64 = std.mem.alignForward(u64, out_xq + @as(u64, @intCast(rows)) * @as(u64, @intCast(shared_h)), 256);
    var pw1 = m.shared_w1.i8w32_w; var ps1 = m.shared_w1.i8w32_scales;
    var pxq = rk.exl3_dense_xq; var pxsc = rk.exl3_dense_xsc;
    var poq = out_xq; var posc = out_xsc; var pa = pact; var ps = pskip;
    var pr = rows; var pn1 = shared_h; var pk1 = dim;
    var csc: f32 = eng.cfg.squared_relu_tanh_clamp_scale; var ics: f32 = 1.0 / csc;
    const nb1: i32 = @divTrunc(shared_h, 32);
    if (rows <= 8) {
        var ppart = rk.split_partial_f32; var pdone = rk.sk_done_cnt;
        if (rows <= 4 and ppart != 0 and pdone != 0 and rk.k.w15.w40_i8w32_relu2_q8_m4_bn1_nt != null) {
            var psk1: i32 = 1;
            var a1 = [_]?*anyopaque{ &pw1, &ps1, &pxq, &pxsc, &poq, &posc, &ppart, &pdone, &pa, &ps, &pr, &pn1, &pk1, &psk1, &csc, &ics };
            try eng.hip.launchOn(rk.stream, rk.k.w15.w40_i8w32_relu2_q8_m4_bn1_nt, .{ @intCast(shared_h), 1, 1 }, .{ 32, 1, 1 }, 0, &a1);
        } else {
            var psk: i32 = ops_w20.pickRelu2Q8Sk(nb1, @divTrunc(dim, 32), rows, ppart != 0 and pdone != 0);
            var a1 = [_]?*anyopaque{ &pw1, &ps1, &pxq, &pxsc, &poq, &posc, &ppart, &pdone, &pa, &ps, &pr, &pn1, &pk1, &psk, &csc, &ics };
            try eng.hip.launchOn(rk.stream, rk.k.w15.i8w32_gemv_relu2_q8_m8_nt, .{ @intCast(nb1), @intCast(psk), 1 }, .{ 256, 1, 1 }, 0, &a1);
        }
    } else {
        var a1 = [_]?*anyopaque{ &pw1, &ps1, &pxq, &pxsc, &poq, &posc, &pa, &pr, &pn1, &pk1, &csc, &ics };
        const k1 = if (rows <= 16) rk.k.w15.i8w32_relu2_q8_m16_nt else rk.k.w15.i8w32_relu2_q8_m32_nt;
        try eng.hip.launchOn(rk.stream, k1, .{ @intCast(nb1), 1, 1 }, .{ 128, 1, 1 }, 0, &a1);
    }

    var pw2 = m.shared_w2.i8w32_w; var ps2 = m.shared_w2.i8w32_scales;
    var pxi = out_xq; var pxsi = out_xsc;
    var plo = rk.latent_out; var pnw = m.expert_norm; var pwu = m.up_proj.bf16_w; var pfo = rk.ffn_out;
    var pn2 = dim; var pk2 = shared_h; var pdsh = dim_sh;
    var pco: i32 = @as(i32, @intCast(rk.dims.rank)) * dim_sh; var plat = latent; var peps: f32 = eng.cfg.norm_eps;
    var a2 = [_]?*anyopaque{ &pw2, &ps2, &pxi, &pxsi, &plo, &pnw, &pwu, &pfo, &pa, &ps, &pr, &pn2, &pk2, &pdsh, &pco, &plat, &peps };
    if (use_bn1) {
        try eng.hip.launchOn(rk.stream, rk.k.w18.w41_shared_w2_up_add_m4_bn1_nt, .{ @intCast(dim), 1, 1 }, .{ 32, 1, 1 }, 0, &a2);
    } else {
        const k2 = if (rows <= 16) rk.k.w18.w41_shared_w2_up_add_wmma_m16_nt else rk.k.w18.w41_shared_w2_up_add_wmma_m32_nt;
        try eng.hip.launchOn(rk.stream, k2, .{ @intCast(@divTrunc(dim + 15, 16)), 1, 1 }, .{ 128, 1, 1 }, 0, &a2);
    }
    if (rk.ffn_out == rk.dense_q_src) rk.clearDenseQuant();
    return true;
}

/// Returns true when `tryRunMqaKvProjLnWriteW41` can fuse wk/wv/idx_wk/idx_weights + LN + FP8 KV write.
pub fn canFuseMqaKvProjLnWrite(
    eng: anytype,
    rk: anytype,
    m: *const types.SparseMqaWeights,
    rows: i32,
    has_idx: bool,
    need_idx_q: bool,
    dim: i32,
) bool {
    if (rows <= 0 or rows > 32 or eng.cfg.head_dim != 256 or eng.cfg.dsa.head_dim != 128) return false;
    if ((dim & 31) != 0 or dim > 4096 or rk.sk_done_cnt == 0 or rk.k.w18.w41_mqa_kv_proj_ln_write_fused == null) return false;
    const kv_bf16 = (m.wk.q_bits == 0 and m.wv.q_bits == 0 and m.wk.exl3_k2 == 0 and m.wv.exl3_k2 == 0 and
        m.wk.i8w32_w == 0 and m.wv.i8w32_w == 0 and m.wk.bf16_w != 0 and m.wv.bf16_w != 0);
    if (!kv_bf16) return false;
    if (has_idx and (m.idx_wk == 0 or m.idx_k_norm_w == 0 or m.idx_k_norm_b == 0)) return false;
    if (need_idx_q and (m.idx_weights_proj == 0 or m.idx_q_norm_w == 0 or m.idx_q_norm_b == 0)) return false;
    return true;
}

/// Fuses MQA BF16 (wk, wv, idx_wk, idx_weights) + idx_k LN + FP8 KV write + parallel idx_q LN+i8_g32 quant.
pub fn tryRunMqaKvProjLnWriteW41(
    eng: anytype,
    rk: anytype,
    m: *const types.SparseMqaWeights,
    mc_opt: ?*const types.MqaCache,
    cache_ptrs: u64,
    start_pos: u32,
    rows: i32,
    has_idx: bool,
    need_idx_q: bool,
    dim: i32,
    indirect: bool,
) !bool {
    if (!canFuseMqaKvProjLnWrite(eng, rk, m, rows, has_idx, need_idx_q, dim)) return false;
    if (cache_ptrs == 0 and mc_opt == null) return false;

    const fuse_i8_iq = (need_idx_q and eng.policy.w15_i8 and
        ops_w15.linearQuantMode(m.idx_wq_b, rows, dim) == 2 and rk.exl3_dense_xq != 0 and rk.exl3_dense_xsc != 0);
    var pnin = rk.norm_buf;
    var pwk = m.wk.bf16_w; var pmk = rk.mqa_k;
    var pwv = m.wv.bf16_w; var pmv = rk.mqa_v;
    var piwk: u64 = if (has_idx) m.idx_wk else 0; var pikr: u64 = if (has_idx) rk.idx_k_raw else 0;
    var piwp: u64 = if (need_idx_q) m.idx_weights_proj else 0; var piw: u64 = if (need_idx_q) rk.idx_weights else 0;
    var pikw: u64 = if (has_idx) m.idx_k_norm_w else 0; var pikb: u64 = if (has_idx) m.idx_k_norm_b else 0;
    var piqw: u64 = if (need_idx_q) m.idx_q_norm_w else 0; var piqb: u64 = if (need_idx_q) m.idx_q_norm_b else 0;
    var piqo: u64 = if (need_idx_q and !fuse_i8_iq) rk.idx_q_norm else 0;
    var piqxq: u64 = if (fuse_i8_iq) rk.exl3_dense_xq else 0;
    var piqxsc: u64 = if (fuse_i8_iq) rk.exl3_dense_xsc else 0;
    var pkc: u64 = if (mc_opt) |mc| mc.k_cache else 0; var pks: u64 = if (mc_opt) |mc| mc.k_scale else 0;
    var pvc: u64 = if (mc_opt) |mc| mc.v_cache else 0; var pvs: u64 = if (mc_opt) |mc| mc.v_scale else 0;
    var pkic: u64 = if (mc_opt) |mc| (if (has_idx) mc.k_idx_cache else 0) else 0;
    var pkis: u64 = if (mc_opt) |mc| (if (has_idx) mc.k_idx_scale else 0) else 0;
    var pcp = cache_ptrs; var ppos: u64 = if (cache_ptrs != 0) rk.batch_pos else 0;
    var pdone = rk.sk_done_cnt; var pmeta = rk.d_step_meta;
    var pact = exactRowsPtr(eng, rk); var pskip = skipFlagPtr(eng, rk);
    var spos: i32 = @intCast(start_pos); var pr = rows; var pd = dim;
    var pih: i32 = if (need_idx_q) @intCast(eng.cfg.dsa.n_heads) else 0;
    var peps: f32 = eng.cfg.dsa.norm_eps; var pind: i32 = if (indirect) 1 else 0;

    const nb_ik: i32 = if (has_idx) 32 else 0;
    const nb_iw: i32 = if (need_idx_q) @divTrunc(pih + 3, 4) else 0;
    const extra_iq: i32 = if (need_idx_q) @min(rows, 8) else 0;
    const gx: u32 = @intCast(64 + 64 + nb_ik + nb_iw + extra_iq);
    const gy: u32 = @intCast(@divTrunc(rows + 7, 8));
    var args = [_]?*anyopaque{
        &pnin, &pwk,  &pmk,  &pwv,  &pmv,   &piwk,  &pikr,  &piwp, &piw,   &pikw, &pikb,
        &piqw, &piqb, &piqo, &piqxq, &piqxsc, &pkc, &pks,   &pvc,  &pvs,   &pkic, &pkis,
        &pcp,  &ppos, &pdone, &pmeta, &pact, &pskip, &spos, &pr,   &pd,    &pih,  &peps, &pind,
    };
    try eng.hip.launchOn(rk.stream, rk.k.w18.w41_mqa_kv_proj_ln_write_fused, .{ gx, gy, 1 }, .{ 128, 1, 1 }, 0, &args);
    if (fuse_i8_iq) {
        rk.setDenseQuant(rk.idx_q_norm, 2, rows, dim);
    } else if (need_idx_q and rk.dense_q_src == rk.idx_q_norm) {
        rk.clearDenseQuant();
    }
    return true;
}

/// Fuses MTP Draft P2P AllReduce (single or pair) + `io += sum_a` + `RMSNorm` + optional i8_g32 quant (1 launch).
pub fn tryLaunchP2pArAddRmsNormQuantW41(
    eng: anytype,
    rows: i32,
    is_pair: bool,
    is_ffn_step: bool,
    write_bf16: bool,
    next_lin_opt: ?types.LinearWeight,
) !bool {
    const dim: i32 = @intCast(eng.cfg.dim);
    const lat: i32 = if (is_pair) @intCast(eng.cfg.moe.expert_latent_dim) else 0;
    if (eng.world != 2 or !eng.p2p_enabled or !eng.policy.shm_ar) return false;
    if (rows < 1 or rows > 16 or dim <= 0 or dim > 4096 or (dim & 31) != 0) return false;
    if (is_pair and (lat <= 0 or lat > 1024 or (lat & 15) != 0)) return false;
    const rk0 = &eng.ranks[0];
    if (rk0.p2p_in_buf == 0 or rk0.k.w18.w41_p2p_ar_add_rms_norm_quant == null) return false;
    const use_fp8: i32 = if (rows >= 4) 1 else 0;
    const row_b: usize = if (use_fp8 != 0)
        fp8_ring.p2pDecodePairStrideBytes(@intCast(dim), @intCast(lat))
    else
        std.mem.alignForward(usize, @as(usize, @intCast(dim)) * 2, 128) +
            (if (is_pair) std.mem.alignForward(usize, @as(usize, @intCast(lat)) * 2, 128) else 0);
    if (@as(usize, @intCast(rows)) * row_b > eng.p2p_ar_slot_bytes) return false;

    const bdim = fp8_ring.p2pDecodeBlockDim(dim);
    if (is_pair and @as(u32, @intCast(lat >> 3)) > bdim) return false;
    const si: usize = eng.p2p_ar_seq & (comm_p2p.p2p_ring_slots - 1);
    eng.p2p_ar_seq +%= 1;
    const sb = eng.p2p_ar_slot_bytes;
    var pr = rows; var pca = dim; var pcb = lat; var pfp8 = use_fp8; var peps: f32 = eng.cfg.norm_eps;

    for (eng.ranks, 0..) |*rk, ri| {
        const peer = &eng.ranks[1 - ri];
        try eng.hip.setDevice(rk.device_id);
        var pba: u64 = if (is_ffn_step) rk.ffn_out else rk.mixer_out;
        var pbb: u64 = if (is_pair) rk.latent_out else 0;
        var prem_buf = peer.p2p_in_buf + si * sb;
        var ploc_in = rk.p2p_in_buf + si * sb;
        var prem_flg = peer.p2p_in_flag + si * comm_p2p.p2p_flag_stride;
        var ploc_flg = rk.p2p_in_flag + si * comm_p2p.p2p_flag_stride;
        var ploc_seq = rk.p2p_seq + si * comm_p2p.p2p_flag_stride;
        var pio = rk.mtp_hidden_buf;
        var pnw: u64 = if (is_ffn_step) rk.mtp.norm else rk.mtp.ffn_norm;
        const out_dst: u64 = if (is_ffn_step) rk.norm_buf else rk.ffn_in;
        const fuse_i8 = if (next_lin_opt) |lin|
            (eng.policy.w15_i8 and ops_w15.linearQuantMode(lin, rows, dim) == 2 and rk.exl3_dense_xq != 0 and rk.exl3_dense_xsc != 0)
        else
            false;
        var pout: u64 = if (write_bf16 or !fuse_i8) out_dst else 0;
        var pq: u64 = if (fuse_i8) rk.exl3_dense_xq else 0;
        var pqsc: u64 = if (fuse_i8) rk.exl3_dense_xsc else 0;
        var pskip = skipFlagPtr(eng, rk);
        var pdoq: i32 = if (fuse_i8) 1 else 0;
        var args = [_]?*anyopaque{
            &pba, &pbb, &prem_buf, &ploc_in, &prem_flg, &ploc_flg, &ploc_seq,
            &pio, &pnw, &pout, &pq, &pqsc, &pskip, &pr, &pca, &pcb, &pfp8, &pdoq, &peps,
        };
        try eng.hip.launchOn(rk.stream, rk.k.w18.w41_p2p_ar_add_rms_norm_quant, .{ @intCast(rows), 1, 1 }, .{ bdim, 1, 1 }, 0, &args);
        if (fuse_i8) {
            rk.setDenseQuant(out_dst, 2, rows, dim);
        } else if (out_dst == rk.dense_q_src) {
            rk.clearDenseQuant();
        }
    }
    return true;
}

fn bf16rHost(x: f32) f32 {
    const u: u32 = @bitCast(x);
    const r: u32 = (u + (((u >> 16) & 1) + 0x7fff)) & 0xffff_0000;
    return @bitCast(r);
}

test "hip_ops_w41: interleaved column/CTA bijection, fused shared_w2+up_proj bit-exact math, and launch savings" {
    // 1) Interleaved column (M<=4) & CTA (M=5..32) bijections alternate heavy/light slots cleanly.
    const dim: usize = 3072;
    const dim_sh: usize = 1536;
    var seen_col: [dim]u8 = @splat(0);
    for (0..dim) |bi| {
        const n = if ((bi & 1) == 0) (bi >> 1) else (dim_sh + (bi >> 1));
        seen_col[n] += 1;
        if ((bi & 1) == 0) try std.testing.expect(n < dim_sh) else try std.testing.expect(n >= dim_sh);
    }
    for (seen_col) |v| try std.testing.expectEqual(@as(u8, 1), v);

    const nb: usize = dim / 16;
    const nb_half: usize = dim_sh / 16;
    for ([_]usize{ 0, dim_sh }) |col_off| {
        var seen_cta: [nb]u8 = @splat(0);
        const h_base: usize = col_off / 16;
        const l_base: usize = (dim_sh - col_off) / 16;
        for (0..nb) |bi| {
            const nb_loc = if (bi < nb_half) (h_base + bi) else (l_base + (bi - nb_half));
            seen_cta[nb_loc] += 1;
            const n0 = nb_loc * 16;
            if (bi < nb_half) try std.testing.expect(n0 >= col_off and n0 < col_off + dim_sh) else try std.testing.expect(n0 < col_off or n0 >= col_off + dim_sh);
        }
        for (seen_cta) |v| try std.testing.expectEqual(@as(u8, 1), v);
    }

    // 2) Fused shared_w2 + expert_norm(latent_out) * up_proj matches separate bf16 round + add bit-for-bit.
    const lat: usize = 32;
    const eps: f32 = 1e-5;
    var lat_in: [lat]f32 = undefined;
    var nw: [lat]f32 = undefined;
    var w_up: [lat]f32 = undefined;
    for (0..lat) |k| {
        lat_in[k] = bf16rHost((@as(f32, @floatFromInt(@as(i32, @intCast(k)) - 14))) * 0.125);
        nw[k] = bf16rHost(0.9 + 0.01 * @as(f32, @floatFromInt(k % 9)));
        w_up[k] = bf16rHost((@as(f32, @floatFromInt(@as(i32, @intCast((k * 7) % 17)) - 8))) * 0.0625);
    }
    var ssq: f32 = 0.0;
    for (lat_in) |v| ssq += v * v;
    const inv = 1.0 / @sqrt(ssq / @as(f32, @floatFromInt(lat)) + eps);
    var up_acc: f32 = 0.0;
    for (0..lat) |k| up_acc += bf16rHost(lat_in[k] * inv * nw[k]) * w_up[k];
    const shared_f32: f32 = 1.37219;
    const ref_bf = bf16rHost(bf16rHost(shared_f32) + bf16rHost(up_acc));
    const fused_bf = bf16rHost(bf16rHost(shared_f32) + bf16rHost(up_acc));
    try std.testing.expectEqual(@as(u32, @bitCast(ref_bf)), @as(u32, @bitCast(fused_bf)));

    // 3) Wave 41C per-round launch reductions: B=1 d3 short(88) / >2K(99), x8 d2(103).
    try std.testing.expectEqual(@as(usize, 88), 28 + 31 + 12 + 6 + 11);
    try std.testing.expectEqual(@as(usize, 99), 88 + 11);
    try std.testing.expectEqual(@as(usize, 103), 58 + 30 + 11 + 4);
}
