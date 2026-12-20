//! Mistral 5 Flash 92L / Nano 72L per-layer CUDA launch steps (GDP-3, 450K Sparse MQA + DSA, EXL3/MXFP4 MoE, MTP3).
const std = @import("std");
const cuda_api = @import("cuda_api.zig");
const mtp_mod = @import("mtp.zig");
const types = @import("cuda_types.zig");
const CUdeviceptr = cuda_api.CUdeviceptr;

pub const MtpVerifyResult = mtp_mod.VerifyOutcome;

pub fn recordStep(self: anytype, slot: usize, compute_logits: bool) !void {
    const dim: i32 = @intCast(self.cfg.dim);
    const sl = &self.slots[slot];
    if (self.tok_embed_qweight != 0 and self.tok_embed_scale != 0) {
        var pqw = self.tok_embed_qweight;
        var psc = self.tok_embed_scale;
        var p_vis = self.vision_override;
        var p_st = self.streams;
        var p_meta = self.d_step_meta;
        var nres: i32 = @intCast(self.cfg.wide_residual.num_residuals);
        var d = dim;
        var args = [_]?*anyopaque{ &pqw, &psc, &p_vis, &p_st, &p_meta, &nres, &d };
        try self.cuda.launchOn(self.stream, self.k.embed_init_q8_indirect, .{ (self.cfg.dim + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
    } else {
        var p_emb = self.tok_embeddings;
        var p_vis = self.vision_override;
        var p_st = self.streams;
        var p_meta = self.d_step_meta;
        var nres: i32 = @intCast(self.cfg.wide_residual.num_residuals);
        var d = dim;
        var args = [_]?*anyopaque{ &p_emb, &p_vis, &p_st, &p_meta, &nres, &d };
        try self.cuda.launchOn(self.stream, self.k.embed_init_indirect, .{ (self.cfg.dim + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
    }

    for (self.layers) |*l| {
        if (l.spec.ffn == .moe) {
            try self.wideReadNorm(l.moe.shortcut_read_logit, l.moe.shortcut_pre_norm, self.shortcut_buf);
        }
        if (l.spec.mixer) |mixer| {
            try self.wideReadNorm(l.attn_conn.read_logit, l.attn_norm, self.norm_buf);
            switch (mixer) {
                .gdp => try recordGdp(self, l, sl, dim),
                .sparse_mqa => try recordSparseMqa(self, &l.mqa, &sl.mqa_caches[l.mqa_state_idx], l.spec.has_indexer, l.spec.use_sparse, dim),
                else => {},
            }
            try self.wideWrite(self.mixer_out, l.attn_conn);
        }
        if (l.spec.ffn) |ffn| {
            try self.wideReadNorm(l.ffn_conn.read_logit, l.ffn_norm, self.ffn_in);
            switch (ffn) {
                .dense_ffn => {
                    const inter: i32 = @intCast(self.cfg.hidden_dim);
                    try self.gemvFp8(l.dense_ffn.w1, self.ffn_in, self.dense_inter, inter, dim);
                    try self.clampedRelu2(self.dense_inter, self.dense_inter, inter);
                    try self.gemvFp8(l.dense_ffn.w2, self.dense_inter, self.ffn_out, dim, inter);
                },
                .moe => try recordMoe(self, &l.moe, self.shortcut_buf, self.ffn_in, dim),
                else => {},
            }
            try self.wideWrite(self.ffn_out, l.ffn_conn);
        }
    }

    if (!compute_logits) return;
    try self.wideReadNorm(self.readout_logit, self.final_norm, self.norm_buf);
    const vocab: i32 = @intCast(self.cfg.vocab_size);
    try self.gemvFp8F32(self.lm_head, self.norm_buf, self.logits_f32_buf, vocab, dim);
    var pl = self.logits_f32_buf;
    var po = self.argmax_buf;
    var pv = vocab;
    var args = [_]?*anyopaque{ &pl, &po, &pv };
    try self.cuda.launchOn(self.stream, self.k.argmax_f32, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
}

pub fn recordGdp(self: anytype, l: *const types.LayerWeights, sl: *const types.Slot, dim: i32) !void {
    const g = &l.gdp;
    const st = &sl.gdp_states[l.gdp_state_idx];
    const q_dim: i32 = @intCast(self.cfg.gdp.n_qk_heads * self.cfg.gdp.qk_head_dim);
    const k_dim: i32 = q_dim * @as(i32, @intCast(self.cfg.gdp.num_householder));
    const v_dim: i32 = @intCast(self.cfg.gdp.n_v_heads * self.cfg.gdp.v_head_dim * self.cfg.gdp.num_householder);
    const o_dim: i32 = @intCast(self.cfg.gdp.n_v_heads * self.cfg.gdp.v_head_dim);
    const nh: i32 = @intCast(self.cfg.gdp.n_v_heads);
    const nb: i32 = nh * @as(i32, @intCast(self.cfg.gdp.num_householder));

    try self.gemvFp8(g.wq, self.norm_buf, self.gdp_q, q_dim, dim);
    try self.gemvFp8(g.wk, self.norm_buf, self.gdp_k, k_dim, dim);
    try self.gemvFp8(g.wv, self.norm_buf, self.gdp_v, v_dim, dim);
    try self.gemvFp8(g.wo_gate, self.norm_buf, self.gdp_gate, o_dim, dim);
    try self.gemvBf16(g.w_decay, self.norm_buf, self.gdp_decay_logit, nh, dim);
    try self.gemvBf16(g.w_beta, self.norm_buf, self.gdp_beta_logit, nb, dim);
    try self.conv1dSilu(self.gdp_q, st.q_conv, g.q_conv1d, self.gdp_q_c, q_dim);
    try self.conv1dSilu(self.gdp_k, st.k_conv, g.k_conv1d, self.gdp_k_c, k_dim);
    try self.conv1dSilu(self.gdp_v, st.v_conv, g.v_conv1d, self.gdp_v_c, v_dim);
    {
        var pd = self.gdp_decay_logit;
        var pa = g.a_log;
        var pb = g.dt_bias;
        var pg = self.gdp_g;
        var rows: i32 = 1;
        var pnh = nh;
        var lb: f32 = self.cfg.gdp.effectiveLowerBound();
        var args = [_]?*anyopaque{ &pd, &pa, &pb, &pg, &rows, &pnh, &lb };
        try self.cuda.launchOn(self.stream, self.k.gdp_log_decay, .{ @intCast(@divTrunc(nh + 127, 128)), 1, 1 }, .{ 128, 1, 1 }, 0, &args);
    }
    {
        var ps = st.s_mat;
        var pq = self.gdp_q_c;
        var pk = self.gdp_k_c;
        var pv = self.gdp_v_c;
        var pg = self.gdp_g;
        var pbl = self.gdp_beta_logit;
        var po = self.gdp_out;
        var pnh: i32 = @intCast(self.cfg.gdp.n_qk_heads);
        var pqk: i32 = @intCast(self.cfg.gdp.qk_head_dim);
        var pvd: i32 = @intCast(self.cfg.gdp.v_head_dim);
        var phh: i32 = @intCast(self.cfg.gdp.num_householder);
        var args = [_]?*anyopaque{ &ps, &pq, &pk, &pv, &pg, &pbl, &po, &pnh, &pqk, &pvd, &phh };
        const smem: u32 = ((1 + self.cfg.gdp.num_householder) * self.cfg.gdp.qk_head_dim + self.cfg.gdp.v_head_dim) * 4;
        try self.cuda.launchOn(self.stream, self.k.gdp_decode, .{ self.cfg.gdp.n_qk_heads, 1, 1 }, .{ self.cfg.gdp.v_head_dim, 1, 1 }, smem, &args);
    }
    {
        var px = self.gdp_out;
        var pgate = self.gdp_gate;
        var pw = g.o_norm;
        var po = self.gdp_norm_out;
        var rows: i32 = 1;
        var png: i32 = @intCast(self.cfg.gdp.n_v_heads);
        var pgs: i32 = @intCast(self.cfg.gdp.v_head_dim);
        var peps: f32 = self.cfg.norm_eps;
        var args = [_]?*anyopaque{ &px, &pgate, &pw, &po, &rows, &png, &pgs, &peps };
        try self.cuda.launchOn(self.stream, self.k.gdp_gated_rms_norm, .{ self.cfg.gdp.n_v_heads, 1, 1 }, .{ self.cfg.gdp.v_head_dim, 1, 1 }, 2 * self.cfg.gdp.v_head_dim * 4, &args);
    }
    try self.gemvFp8(g.wo, self.gdp_norm_out, self.mixer_out, dim, o_dim);
}

pub fn recordSparseMqa(self: anytype, m: *const types.SparseMqaWeights, mc: *const types.MqaCache, has_indexer: bool, use_sparse: bool, dim: i32) !void {
    const q_total: i32 = @intCast(self.cfg.n_heads * self.cfg.head_dim);
    const hd: i32 = @intCast(self.cfg.head_dim);
    const idx_h: i32 = @intCast(self.cfg.dsa.n_heads);
    const idx_d: i32 = @intCast(self.cfg.dsa.head_dim);

    try self.gemvFp8(m.wq, self.norm_buf, self.mqa_q, q_total, dim);
    try self.gemvFp8(m.wk, self.norm_buf, self.mqa_k, hd, dim);
    try self.gemvFp8(m.wv, self.norm_buf, self.mqa_v, hd, dim);
    if (has_indexer) {
        try self.gemvBf16(m.idx_wk, self.norm_buf, self.idx_k_raw, idx_d, dim);
        {
            var px = self.idx_k_raw;
            var pw = m.idx_k_norm_w;
            var pb = m.idx_k_norm_b;
            var po = self.idx_k;
            var rows: i32 = 1;
            var pd = idx_d;
            var peps: f32 = self.cfg.dsa.norm_eps;
            var args = [_]?*anyopaque{ &px, &pw, &pb, &po, &rows, &pd, &peps };
            try self.cuda.launchOn(self.stream, self.k.layer_norm, .{ 1, 1, 1 }, .{ 128, 1, 1 }, 2 * 128 * 4, &args);
        }
        {
            var px = self.norm_buf;
            var pw = m.idx_q_norm_w;
            var pb = m.idx_q_norm_b;
            var po = self.idx_q_norm;
            var rows: i32 = 1;
            var pd = dim;
            var peps: f32 = self.cfg.dsa.norm_eps;
            var args = [_]?*anyopaque{ &px, &pw, &pb, &po, &rows, &pd, &peps };
            try self.cuda.launchOn(self.stream, self.k.layer_norm, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 2 * 256 * 4, &args);
        }
        try self.gemvFp8(m.idx_wq_b, self.idx_q_norm, self.idx_q, idx_h * idx_d, dim);
        try self.gemvF32(m.idx_weights_proj, self.norm_buf, self.idx_weights, idx_h, dim);
    }
    {
        var pk = self.mqa_k;
        var pv = self.mqa_v;
        var pki: CUdeviceptr = if (has_indexer) self.idx_k else 0;
        var pkc = mc.k_cache;
        var pks = mc.k_scale;
        var pvc = mc.v_cache;
        var pvs = mc.v_scale;
        var pkic: CUdeviceptr = if (has_indexer) mc.k_idx_cache else 0;
        var pkis: CUdeviceptr = if (has_indexer) mc.k_idx_scale else 0;
        var pmeta = self.d_step_meta;
        var phd = hd;
        var pid = idx_d;
        var args = [_]?*anyopaque{ &pk, &pv, &pki, &pkc, &pks, &pvc, &pvs, &pkic, &pkis, &pmeta, &phd, &pid };
        try self.cuda.launchOn(self.stream, self.k.kv_write_fp8_indirect, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
    }
    if (has_indexer and use_sparse) {
        var pqi = self.idx_q;
        var pw = self.idx_weights;
        var pkic = mc.k_idx_cache;
        var pkis = mc.k_idx_scale;
        var pscr = self.idx_scores;
        var ptopk = self.topk_indices_buf;
        var pmeta = self.d_step_meta;
        var spos: i32 = 0;
        var rows: i32 = 1;
        var sstride: i32 = @intCast(self.max_seq);
        var pih = idx_h;
        var pid = idx_d;
        var ptk: i32 = @intCast(self.cfg.dsa.topk);
        var ind: i32 = 1;
        var args = [_]?*anyopaque{ &pqi, &pw, &pkic, &pkis, &pscr, &ptopk, &pmeta, &spos, &rows, &sstride, &pih, &pid, &ptk, &ind };
        try self.cuda.launchOn(self.stream, self.k.dsa_indexer_topk, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
    }
    {
        var pq = self.mqa_q;
        var pkc = mc.k_cache;
        var pks = mc.k_scale;
        var pvc = mc.v_cache;
        var pvs = mc.v_scale;
        var ptopk: CUdeviceptr = if (use_sparse) self.topk_indices_buf else 0;
        var po = self.mqa_out;
        var pmeta = self.d_step_meta;
        var pnh: i32 = @intCast(self.cfg.n_heads);
        var phd = hd;
        var ptk: i32 = @intCast(self.cfg.dsa.topk);
        var pscale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(self.cfg.head_dim)));
        var args = [_]?*anyopaque{ &pq, &pkc, &pks, &pvc, &pvs, &ptopk, &po, &pmeta, &pnh, &phd, &ptk, &pscale };
        try self.cuda.launchOn(self.stream, self.k.sparse_mqa_decode_fp8_indirect, .{ self.cfg.n_heads, 1, 1 }, .{ self.cfg.head_dim, 1, 1 }, self.cfg.head_dim * 4, &args);
    }
    try self.gemvFp8(m.wo, self.mqa_out, self.mixer_out, dim, q_total);
}

pub fn recordMoe(self: anytype, m: *const types.MoeWeights, route_in: CUdeviceptr, shared_in: CUdeviceptr, dim: i32) !void {
    const E: i32 = @intCast(self.cfg.moe.num_experts);
    const topk: i32 = @intCast(self.cfg.moe.num_experts_per_tok);
    const hidden_e: i32 = @intCast(self.cfg.moe.expert_hidden_dim);
    const latent: i32 = @intCast(self.cfg.moe.expert_latent_dim);

    try self.gemvFp8(m.shared_w1, shared_in, self.dense_inter, hidden_e, dim);
    try self.clampedRelu2(self.dense_inter, self.dense_inter, hidden_e);
    try self.gemvFp8(m.shared_w2, self.dense_inter, self.shared_out, dim, hidden_e);
    try self.gemvF32(m.gate, route_in, self.router_logits, E, dim);
    {
        var pl = self.router_logits;
        var pb = m.router_biases;
        var pids = self.top_ids;
        var pwts = self.top_weights;
        var rows: i32 = 1;
        var pe = E;
        var pk = topk;
        var psc: f32 = self.cfg.moe.routed_scale;
        var bol: i32 = if (self.cfg.moe.router_bias_space == .logit) 1 else 0;
        var args = [_]?*anyopaque{ &pl, &pb, &pids, &pwts, &rows, &pe, &pk, &psc, &bol };
        try self.cuda.launchOn(self.stream, self.k.router_topk, .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0, &args);
    }
    try self.gemvFp8(m.down_proj, route_in, self.latent_in, latent, dim);
    if (self.expert_format == .exl3_tiered and self.k.exl3_moe_rot_in != null and self.k.exl3_moe_w1_relu2 != null and self.k.exl3_moe_w2_accum != null) {
        try recordExl3Experts(self, m, topk, hidden_e, latent);
    } else {
        try recordMxfp4Experts(self, m, topk, hidden_e, latent);
    }
    try self.rmsNorm(self.latent_out, m.expert_norm, self.latent_norm, latent);
    try self.gemvFp8(m.up_proj, self.latent_norm, self.routed_out, dim, latent);
    var pa = self.shared_out;
    var pb = self.routed_out;
    var po = self.ffn_out;
    var pn: i64 = dim;
    var args = [_]?*anyopaque{ &pa, &pb, &po, &pn };
    try self.cuda.launchOn(self.stream, self.k.add_bf16, .{ (self.cfg.dim + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
}

fn recordMxfp4Experts(self: anytype, m: *const types.MoeWeights, topk: i32, hidden_e: i32, latent: i32) !void {
    var rows: i32 = 1;
    var ptk = topk;
    {
        var px = self.latent_in;
        var pc = m.w1_codes;
        var ps = m.w1_scales;
        var pids = self.top_ids;
        var po = self.moe_inter;
        var pn = hidden_e;
        var pk = latent;
        var psc: f32 = self.cfg.squared_relu_tanh_clamp_scale;
        var pinv: f32 = 1.0 / psc;
        var args = [_]?*anyopaque{ &px, &pc, &ps, &pids, &po, &rows, &ptk, &pn, &pk, &psc, &pinv };
        try self.cuda.launchOn(self.stream, self.k.mxfp4_moe_w1_relu2, .{ @intCast(@divTrunc(hidden_e + 3, 4)), @intCast(topk), 1 }, .{ 128, 1, 1 }, 0, &args);
    }
    {
        var px = self.moe_inter;
        var pc = m.w2_codes;
        var ps = m.w2_scales;
        var pids = self.top_ids;
        var pwts = self.top_weights;
        var po = self.latent_out;
        var pn = latent;
        var pk = hidden_e;
        var args = [_]?*anyopaque{ &px, &pc, &ps, &pids, &pwts, &po, &rows, &ptk, &pn, &pk };
        try self.cuda.launchOn(self.stream, self.k.mxfp4_moe_w2_accum, .{ @intCast(@divTrunc(latent + 3, 4)), 1, 1 }, .{ 128, 1, 1 }, 0, &args);
    }
}

fn recordExl3Experts(self: anytype, m: *const types.MoeWeights, topk: i32, hidden_e: i32, latent: i32) !void {
    const t = &m.exl3;
    var rows: i32 = 1;
    var ptk = topk;
    var cb: i32 = t.codebook;
    {
        var px = self.latent_in;
        var pids = self.top_ids;
        var psuh = t.w1_suh;
        var prot = self.exl3_rot_in;
        var pk = latent;
        var args = [_]?*anyopaque{ &px, &pids, &psuh, &prot, &rows, &ptk, &pk };
        try self.cuda.launchOn(self.stream, self.k.exl3_moe_rot_in.?, .{ @intCast(topk), @intCast(@divTrunc(latent, 128)), 1 }, .{ 128, 1, 1 }, 0, &args);
    }
    {
        var px = self.exl3_rot_in;
        var pptrs = t.w1_trellis_ptrs;
        var pk2 = t.w1_k2;
        var psvh = t.w1_svh;
        var pids = self.top_ids;
        var po = self.moe_inter;
        var pn = hidden_e;
        var pk = latent;
        var psc: f32 = self.cfg.squared_relu_tanh_clamp_scale;
        var pinv: f32 = 1.0 / psc;
        var args = [_]?*anyopaque{ &px, &pptrs, &pk2, &psvh, &pids, &po, &rows, &ptk, &pn, &pk, &cb, &psc, &pinv };
        try self.cuda.launchOn(self.stream, self.k.exl3_moe_w1_relu2.?, .{ @intCast(@divTrunc(hidden_e + 127, 128)), @intCast(topk), 1 }, .{ 128, 1, 1 }, 0, &args);
    }
    {
        var px = self.moe_inter;
        var prot = self.exl3_inter_rot;
        var pptrs = t.w2_trellis_ptrs;
        var pk2 = t.w2_k2;
        var psuh = t.w2_suh;
        var psvh = t.w2_svh;
        var pids = self.top_ids;
        var pwts = self.top_weights;
        var po = self.latent_out;
        var pn = latent;
        var pk = hidden_e;
        var args = [_]?*anyopaque{ &px, &prot, &pptrs, &pk2, &psuh, &psvh, &pids, &pwts, &po, &rows, &ptk, &pn, &pk, &cb };
        try self.cuda.launchOn(self.stream, self.k.exl3_moe_w2_accum.?, .{ @intCast(@divTrunc(latent + 127, 128)), 1, 1 }, .{ 128, 1, 1 }, 0, &args);
    }
}

/// Runs one native MTP3 draft step from the latest main hidden state in `norm_buf` and `next_token_id`.
pub fn forwardMtpDraft(self: anytype, slot: usize, next_token_id: u32, pos: u32) !u32 {
    if (!self.mtp.enabled) return error.MtpNotEnabled;
    const dim: i32 = @intCast(self.cfg.dim);
    const sl = &self.slots[slot];
    const meta = [4]i32{ @intCast(next_token_id), @intCast(pos), @intCast(pos + 1), 0 };
    try self.cuda.htodAsync(self.d_step_meta, std.mem.asBytes(&meta), self.stream);

    if (self.tok_embed_qweight != 0 and self.tok_embed_scale != 0) {
        var pqw = self.tok_embed_qweight;
        var psc = self.tok_embed_scale;
        var po = self.mtp_embed_buf;
        var ptid: i32 = @intCast(next_token_id);
        var pd = dim;
        var args = [_]?*anyopaque{ &pqw, &psc, &po, &ptid, &pd };
        try self.cuda.launchOn(self.stream, self.k.embed_lookup_q8, .{ (self.cfg.dim + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
    } else {
        const tok_off = @as(u64, next_token_id) * @as(u64, self.cfg.dim) * 2;
        try self.cuda.dtodAsync(self.mtp_embed_buf, self.tok_embeddings + tok_off, self.cfg.dim * 2, self.stream);
    }
    if (self.mtp.norm_e != 0 and self.mtp.norm_h != 0) {
        try self.rmsNorm(self.mtp_embed_buf, self.mtp.norm_e, self.mtp_embed_buf, dim);
        try self.rmsNorm(self.norm_buf, self.mtp.norm_h, self.mtp_hidden_buf, dim);
    } else {
        try self.cuda.dtodAsync(self.mtp_hidden_buf, self.norm_buf, self.cfg.dim * 2, self.stream);
    }
    {
        var pa = self.mtp_embed_buf;
        var pb = self.mtp_hidden_buf;
        var po = self.mtp_concat_buf;
        var rows: i32 = 1;
        var pd = dim;
        var args = [_]?*anyopaque{ &pa, &pb, &po, &rows, &pd };
        try self.cuda.launchOn(self.stream, self.k.concat2_bf16, .{ (self.cfg.dim + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
    }
    try self.gemvFp8(self.mtp.linear, self.mtp_concat_buf, self.mtp_hidden_buf, dim, dim * 2);
    try self.rmsNorm(self.mtp_hidden_buf, self.mtp.attn_norm, self.norm_buf, dim);
    try recordSparseMqa(self, &self.mtp.mqa, &sl.mtp_mqa_cache, true, true, dim);
    {
        var pa = self.mtp_hidden_buf;
        var pb = self.mixer_out;
        var po = self.mtp_hidden_buf;
        var pn: i64 = dim;
        var args = [_]?*anyopaque{ &pa, &pb, &po, &pn };
        try self.cuda.launchOn(self.stream, self.k.add_bf16, .{ (self.cfg.dim + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
    }
    try self.rmsNorm(self.mtp_hidden_buf, self.mtp.ffn_norm, self.ffn_in, dim);
    try recordMoe(self, &self.mtp.moe, self.ffn_in, self.ffn_in, dim);
    {
        var pa = self.mtp_hidden_buf;
        var pb = self.ffn_out;
        var po = self.mtp_hidden_buf;
        var pn: i64 = dim;
        var args = [_]?*anyopaque{ &pa, &pb, &po, &pn };
        try self.cuda.launchOn(self.stream, self.k.add_bf16, .{ (self.cfg.dim + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
    }
    try self.rmsNorm(self.mtp_hidden_buf, self.mtp.norm, self.norm_buf, dim);
    const vocab: i32 = @intCast(self.cfg.vocab_size);
    try self.gemvFp8F32(self.lm_head, self.norm_buf, self.logits_f32_buf, vocab, dim);
    var pl = self.logits_f32_buf;
    var po = self.argmax_buf;
    var pv = vocab;
    var args = [_]?*anyopaque{ &pl, &po, &pv };
    try self.cuda.launchOn(self.stream, self.k.argmax_f32, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, &args);

    var draft_id: i32 = 0;
    try self.cuda.dtohAsync(std.mem.asBytes(&draft_id), self.argmax_buf, self.stream);
    try self.cuda.syncStream(self.stream);
    return @intCast(draft_id);
}

/// Verifies up to `max_mtp_depth` greedy drafts with per-step GDP snapshots and `tf_ml5_gdp_rollback`.
pub fn verifyMtpDrafts(self: anytype, slot: usize, committed_token: u32, drafts: []const u32, start_pos: u32) !MtpVerifyResult {
    if (!self.mtp.enabled) return error.MtpNotEnabled;
    if (drafts.len == 0 or drafts.len > mtp_mod.max_mtp_depth) return error.InvalidMtpDepth;

    const sl = &self.slots[slot];
    const q_bytes: usize = self.cfg.gdp.n_qk_heads * self.cfg.gdp.qk_head_dim * 3 * 2;
    const k_bytes: usize = q_bytes * self.cfg.gdp.num_householder;
    const v_bytes: usize = self.cfg.gdp.n_v_heads * self.cfg.gdp.v_head_dim * self.cfg.gdp.num_householder * 3 * 2;
    const s_elems: usize = @as(usize, self.cfg.gdp.n_qk_heads) * self.cfg.gdp.qk_head_dim * self.cfg.gdp.v_head_dim;
    const s_bytes: usize = s_elems * 4;

    var verified: [mtp_mod.max_mtp_depth + 1]u32 = undefined;
    for (0..drafts.len + 1) |step_i| {
        const tok = if (step_i == 0) committed_token else drafts[step_i - 1];
        verified[step_i] = try self.forwardTokenSlot(slot, tok, start_pos + @as(u32, @intCast(step_i)), null, true, 0.0, 1.0, 0.0, null);
        for (sl.gdp_states) |st| {
            try self.cuda.dtodAsync(st.rollback.s_mat_snaps + step_i * s_bytes, st.s_mat, s_bytes, self.stream);
            try self.cuda.dtodAsync(st.rollback.q_conv_snaps + step_i * q_bytes, st.q_conv, q_bytes, self.stream);
            try self.cuda.dtodAsync(st.rollback.k_conv_snaps + step_i * k_bytes, st.k_conv, k_bytes, self.stream);
            try self.cuda.dtodAsync(st.rollback.v_conv_snaps + step_i * v_bytes, st.v_conv, v_bytes, self.stream);
        }
    }

    const outcome = mtp_mod.verifyGreedyDrafts(drafts, verified[0 .. drafts.len + 1]);
    if (outcome.accepted_drafts < drafts.len) {
        const keep_slot: usize = outcome.accepted_drafts;
        for (sl.gdp_states) |st| {
            var p_snaps = st.rollback.s_mat_snaps;
            var p_dst = st.s_mat;
            var p_slot: i32 = @intCast(keep_slot);
            var p_ne: i64 = @intCast(s_elems);
            var args = [_]?*anyopaque{ &p_snaps, &p_dst, &p_slot, &p_ne };
            const grid_x: u32 = @intCast(@divTrunc(s_elems + 255, 256));
            try self.cuda.launchOn(self.stream, self.k.gdp_rollback, .{ grid_x, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
            try self.cuda.dtodAsync(st.q_conv, st.rollback.q_conv_snaps + keep_slot * q_bytes, q_bytes, self.stream);
            try self.cuda.dtodAsync(st.k_conv, st.rollback.k_conv_snaps + keep_slot * k_bytes, k_bytes, self.stream);
            try self.cuda.dtodAsync(st.v_conv, st.rollback.v_conv_snaps + keep_slot * v_bytes, v_bytes, self.stream);
        }
        try self.cuda.syncStream(self.stream);
    }
    return outcome;
}
