//! Mistral 5 HIP TP1/TP2 + EP2 safetensors shard loader, EXL3 128-block slicer, and runtime buffer allocator.
const std = @import("std");
const config_mod = @import("config.zig");
const weights_mod = @import("weights.zig");
const mtp_mod = @import("mtp.zig");
const tp_plan = @import("tp_plan.zig");
const kv_nvme = @import("kv_nvme.zig");
const types = @import("hip_types.zig");
const hip_mtp = @import("hip_mtp.zig");
const kv_tiered = @import("hip_kv_tiered.zig");
const cuda_loader = @import("cuda_loader.zig");
const ops_w15 = @import("hip_ops_w15.zig");
const ops_w16 = @import("hip_ops_w16.zig");
const ops_w18 = @import("hip_ops_w18.zig");

pub fn allocExpertStorage(eng: anytype) !void {
    const cfg = &eng.cfg;
    const E: usize = cfg.moe.num_experts;
    const hidden_e: usize = cfg.moe.expert_hidden_dim;
    const latent: usize = cfg.moe.expert_latent_dim;
    for (eng.ranks) |*rk| {
        try eng.hip.setDevice(rk.device_id);
        for (rk.layers) |*l| if (l.spec.ffn == .moe) try allocMoeWeights(eng, rk, &l.moe, E, hidden_e, latent);
        if (rk.mtp.enabled and cfg.mtp != null and cfg.mtp.?.is_moe) {
            if (ops_w16.shouldUseMtpMoeQ2(eng)) try ops_w16.allocMtpQ2MoeStorage(eng, rk, &rk.mtp.moe, E, hidden_e, latent)
            else try allocMoeWeights(eng, rk, &rk.mtp.moe, E, hidden_e, latent);
        }
    }
}

fn allocMoeWeights(eng: anytype, rk: anytype, moe: *types.MoeWeights, E: usize, hidden_e: usize, latent: usize) !void {
    if (eng.expert_format == .exl3_tiered) {
        moe.exl3.host_w1_ptrs = try allocZero(u64, eng.a, E); moe.exl3.host_w1_k2 = try allocZero(i32, eng.a, E);
        moe.exl3.host_w2_ptrs = try allocZero(u64, eng.a, E); moe.exl3.host_w2_k2 = try allocZero(i32, eng.a, E);
        moe.exl3.global_w1_k2 = try allocZero(i32, eng.a, E); moe.exl3.global_w2_k2 = try allocZero(i32, eng.a, E);
        moe.exl3.w1_trellis_ptrs = try rk.trackAlloc(&eng.hip, E * 8); moe.exl3.w1_k2 = try rk.trackAlloc(&eng.hip, E * 4);
        moe.exl3.w1_suh = try rk.trackAlloc(&eng.hip, E * latent * 2); moe.exl3.w1_svh = try rk.trackAlloc(&eng.hip, E * hidden_e * 2);
        moe.exl3.w2_trellis_ptrs = try rk.trackAlloc(&eng.hip, E * 8); moe.exl3.w2_k2 = try rk.trackAlloc(&eng.hip, E * 4);
        moe.exl3.w2_suh = try rk.trackAlloc(&eng.hip, E * hidden_e * 2); moe.exl3.w2_svh = try rk.trackAlloc(&eng.hip, E * latent * 2);
        return;
    }
    try ops_w15.allocMxfp4ExpertStorage(eng, rk, moe, E, hidden_e, latent);
}

pub fn finalizeExl3Tables(eng: anytype) !void {
    if (eng.expert_format != .exl3_tiered) return;
    for (eng.ranks) |*rk| {
        try eng.hip.setDevice(rk.device_id);
        for (rk.layers) |*l| if (l.spec.ffn == .moe) try validateAndUploadExl3Table(eng, &l.moe);
        if (rk.mtp.enabled and eng.cfg.mtp != null and eng.cfg.mtp.?.is_moe) try validateAndUploadExl3Table(eng, &rk.mtp.moe);
    }
}

fn allocZero(comptime T: type, a: std.mem.Allocator, n: usize) ![]T {
    const s = try a.alloc(T, n);
    @memset(s, 0);
    return s;
}

fn validateAndUploadExl3Table(eng: anytype, moe: *types.MoeWeights) !void {
    const t = &moe.exl3;
    try cuda_loader.validatePrunedExperts(t.global_w1_k2, t.global_w2_k2, moe.host_router_biases);
    t.w1_uniform_k2 = uniformNonZeroK2(t.host_w1_k2);
    t.w2_uniform_k2 = uniformNonZeroK2(t.host_w2_k2);
    try eng.hip.htod(t.w1_trellis_ptrs, std.mem.sliceAsBytes(t.host_w1_ptrs));
    try eng.hip.htod(t.w1_k2, std.mem.sliceAsBytes(t.host_w1_k2));
    try eng.hip.htod(t.w2_trellis_ptrs, std.mem.sliceAsBytes(t.host_w2_ptrs));
    try eng.hip.htod(t.w2_k2, std.mem.sliceAsBytes(t.host_w2_k2));
}

fn uniformNonZeroK2(k2s: []const i32) i32 {
    var u: i32 = 0;
    for (k2s) |v| {
        if (v == 0) continue;
        if (u == 0) u = v else if (u != v) return 0;
    }
    return u;
}

fn allMoeUniformMul24(rk: anytype) bool {
    for (rk.layers) |l| {
        if (l.spec.ffn == .moe) {
            const t = &l.moe.exl3;
            if (!t.w1_mul24 or !t.w2_mul24 or t.w1_uniform_k2 != 6 or t.w2_uniform_k2 != 7) return false;
        }
    }
    return true;
}

pub fn allocRuntimeBuffers(eng: anytype) !void {
    const cfg = &eng.cfg;
    const dim: usize = cfg.dim;
    const E: usize = cfg.moe.num_experts;
    const hidden_e: usize = cfg.moe.expert_hidden_dim;
    const latent: usize = cfg.moe.expert_latent_dim;
    const snap_slots: usize = if (eng.mtp_enabled) mtp_mod.max_mtp_depth + 1 else 0;
    const is_tiered = (eng.policy.kv_mode != .device);
    const hot_tokens: u32 = if (is_tiered)
        @min(eng.max_seq, @as(u32, @intCast(@max(eng.policy.kv_hot_blocks, 1) * kv_nvme.block_tokens)))
    else
        eng.max_seq;
    eng.kv_hot_tokens = hot_tokens;

    for (eng.ranks) |*rk| {
        try eng.hip.setDevice(rk.device_id);
        const gdp_h: usize = rk.dims.gdp_heads;
        const mqa_h: usize = rk.dims.mqa_heads;
        const q_dim: usize = gdp_h * cfg.gdp.qk_head_dim;
        const k_dim: usize = q_dim * cfg.gdp.num_householder;
        const v_dim: usize = gdp_h * cfg.gdp.v_head_dim * cfg.gdp.num_householder;
        const o_dim: usize = gdp_h * cfg.gdp.v_head_dim;
        const s_bytes: usize = gdp_h * cfg.gdp.qk_head_dim * cfg.gdp.v_head_dim * 4;

        const m_max: usize = eng.prefill_chunk_cap;
        const max_pairs = m_max * @as(usize, cfg.moe.num_experts_per_tok);
        const wy_b: usize = (m_max / 16) * gdp_h * 36864 * 2 + (m_max / 16) * gdp_h * 64 + 8192;
        const phase_b: usize = @max(@max(max_pairs * hidden_e * 2, wy_b), @max(kv_tiered.minPhaseArenaBytes(eng), m_max * dim * 4));
        const kv_plan = ops_w18.planTieredSlotVram(.{
            .max_seq = eng.max_seq, .num_slots = rk.slots.len, .is_tiered = is_tiered, .hot_tokens = hot_tokens,
            .n_mqa_main = cfg.countKind(.sparse_mqa), .mtp_enabled = rk.mtp.enabled, .head_dim = cfg.head_dim,
            .idx_dim = cfg.dsa.head_dim, .topk = cfg.dsa.topk, .used_vram_bytes = rk.total_vram_bytes,
            .fixed_runtime_bytes = ops_w18.estimateFixedRuntimeBytes(eng, rk, snap_slots, s_bytes, phase_b),
        });
        for (rk.slots, 0..) |*sl, si| {
            const s_idx: u32 = kv_plan.slot_idx_tokens[si]; const s_hot: u32 = kv_plan.slot_hot_tokens[si];
            sl.slot_max_seq = eng.max_seq; sl.slot_idx_vram_tokens = s_idx; sl.slot_hot_tokens = s_hot;
            const sl_snaps: usize = ops_w18.slotSnapCount(eng.policy, si, snap_slots);
            sl.mtp_max_depth = @intCast(if (sl_snaps > 0) sl_snaps - 1 else 0);
            sl.gdp_ring_stride = @intCast(if (sl_snaps > 0 and si < 16) sl_snaps + 1 else 0);
            for (sl.gdp_states) |*st| {
                st.q_conv = try rk.trackAlloc(&eng.hip, q_dim * 3 * 2);
                st.k_conv = try rk.trackAlloc(&eng.hip, k_dim * 3 * 2);
                st.v_conv = try rk.trackAlloc(&eng.hip, v_dim * 3 * 2);
                if (sl_snaps > 0 and si < 16) {
                    st.s_mat = try rk.trackAlloc(&eng.hip, (sl_snaps + 1) * s_bytes);
                    st.s_mat_snaps = st.s_mat + s_bytes;
                    st.q_conv_snaps = try rk.trackAlloc(&eng.hip, sl_snaps * q_dim * 3 * 2);
                    st.k_conv_snaps = try rk.trackAlloc(&eng.hip, sl_snaps * k_dim * 3 * 2);
                    st.v_conv_snaps = try rk.trackAlloc(&eng.hip, sl_snaps * v_dim * 3 * 2);
                } else st.s_mat = try rk.trackAlloc(&eng.hip, s_bytes);
            }
            for (sl.mqa_caches) |*mc| {
                try allocMqaCache(&eng.hip, rk, mc, s_idx, s_hot, cfg.head_dim, cfg.dsa.head_dim, cfg.dsa.topk, is_tiered);
            }
            if (rk.mtp.enabled and si < 16) {
                try allocMqaCache(&eng.hip, rk, &sl.mtp_mqa_cache, s_idx, s_hot, cfg.head_dim, cfg.dsa.head_dim, cfg.dsa.topk, is_tiered);
                sl.mtp_last_norm = try rk.trackAlloc(&eng.hip, dim * 2);
            }
        }

        const is_exl3 = (eng.expert_format == .exl3_tiered);
        const b_max: usize = @max(mtp_mod.max_mtp_depth + 1, 64);
        const fast_exl3 = (is_exl3 and eng.policy.exl3_int8 and allMoeUniformMul24(rk));
        rk.d_step_meta = try rk.trackAlloc(&eng.hip, 64);
        rk.d_gdp_cur_slot = try rk.trackAlloc(&eng.hip, @max(rk.slots.len, 16) * 4);
        try eng.hip.zero(rk.d_gdp_cur_slot, @max(rk.slots.len, 16) * 4);
        const d_chain_out = try rk.trackAlloc(&eng.hip, 192);
        rk.d_draft_ids = d_chain_out; rk.d_draft_conf = d_chain_out + 64; rk.d_actual_rows = d_chain_out + 128;
        try eng.hip.zero(rk.d_actual_rows, 64);
        rk.d_draft_mvals = try rk.trackAlloc(&eng.hip, mtp_mod.max_mtp_depth * 128 * 4);
        rk.d_draft_mids = try rk.trackAlloc(&eng.hip, mtp_mod.max_mtp_depth * 128 * 4);
        rk.vision_override = try rk.trackAlloc(&eng.hip, dim * 2);
        rk.prefill_token_ids = try rk.trackAlloc(&eng.hip, m_max * 4);
        try eng.hip.zero(rk.prefill_token_ids, 64);
        rk.prefill_vis_map = try rk.trackAlloc(&eng.hip, m_max * 4);
        rk.prefill_vis_embeds = try rk.trackAlloc(&eng.hip, m_max * dim * 2);
        rk.streams = try rk.trackAlloc(&eng.hip, m_max * cfg.wide_residual.num_residuals * dim * 4);
        rk.norm_buf = try rk.trackAlloc(&eng.hip, m_max * dim * 2);
        rk.shortcut_buf = try rk.trackAlloc(&eng.hip, m_max * dim * 2);
        rk.mixer_out = try rk.trackAlloc(&eng.hip, m_max * dim * 2);
        rk.ffn_in = try rk.trackAlloc(&eng.hip, m_max * dim * 2);
        rk.ffn_out = try rk.trackAlloc(&eng.hip, m_max * dim * 2);
        rk.routed_out = try rk.trackAlloc(&eng.hip, m_max * dim * 2);
        rk.dense_inter = try rk.trackAlloc(&eng.hip, m_max * @max(@as(usize, rk.dims.dense_hidden), @as(usize, rk.dims.shared_hidden)) * 2);
        rk.gdp_q = try rk.trackAlloc(&eng.hip, m_max * q_dim * 2);
        rk.gdp_k = try rk.trackAlloc(&eng.hip, m_max * k_dim * 2);
        rk.gdp_v = try rk.trackAlloc(&eng.hip, m_max * v_dim * 2);
        rk.gdp_q_c = try rk.trackAlloc(&eng.hip, m_max * q_dim * 2);
        rk.gdp_k_c = try rk.trackAlloc(&eng.hip, m_max * k_dim * 2);
        rk.gdp_v_c = try rk.trackAlloc(&eng.hip, m_max * v_dim * 2);
        rk.gdp_gate = try rk.trackAlloc(&eng.hip, m_max * o_dim * 2);
        rk.gdp_decay_logit = try rk.trackAlloc(&eng.hip, m_max * gdp_h * 2);
        rk.gdp_beta_logit = try rk.trackAlloc(&eng.hip, m_max * gdp_h * cfg.gdp.num_householder * 2);
        rk.gdp_g = try rk.trackAlloc(&eng.hip, m_max * gdp_h * 4);
        rk.gdp_out = try rk.trackAlloc(&eng.hip, m_max * o_dim * 2);
        rk.gdp_norm_out = try rk.trackAlloc(&eng.hip, m_max * o_dim * 2);
        rk.mqa_q = try rk.trackAlloc(&eng.hip, m_max * mqa_h * cfg.head_dim * 2);
        rk.mqa_k = try rk.trackAlloc(&eng.hip, m_max * @as(usize, cfg.head_dim) * 2);
        rk.mqa_v = try rk.trackAlloc(&eng.hip, m_max * @as(usize, cfg.head_dim) * 2);
        rk.mqa_out = try rk.trackAlloc(&eng.hip, m_max * mqa_h * cfg.head_dim * 2);
        rk.idx_q_norm = try rk.trackAlloc(&eng.hip, m_max * dim * 2);
        rk.idx_q = try rk.trackAlloc(&eng.hip, m_max * @as(usize, cfg.dsa.n_heads) * cfg.dsa.head_dim * 2);
        rk.idx_weights = try rk.trackAlloc(&eng.hip, m_max * @as(usize, cfg.dsa.n_heads) * 4);
        rk.idx_k_raw = try rk.trackAlloc(&eng.hip, m_max * @as(usize, cfg.dsa.head_dim) * 2);
        rk.idx_k = try rk.trackAlloc(&eng.hip, m_max * @as(usize, cfg.dsa.head_dim) * 2);
        rk.topk_indices_buf = try rk.trackAlloc(&eng.hip, m_max * @as(usize, cfg.dsa.topk) * 4);
        rk.router_logits = try rk.trackAlloc(&eng.hip, m_max * E * 4);
        rk.top_ids = try rk.trackAlloc(&eng.hip, m_max * 16 * 4);
        rk.top_weights = try rk.trackAlloc(&eng.hip, m_max * 16 * 4);
        rk.latent_in = try rk.trackAlloc(&eng.hip, m_max * latent * 2);
        const max_dense_k: usize = @max(@max(@as(usize, rk.dims.dense_hidden), dim * 2), o_dim);
        if (is_exl3) {
            const xh_rows: usize = if (eng.policy.exl3_int8) 32 else m_max;
            rk.exl3_dense_xh = try rk.trackAlloc(&eng.hip, xh_rows * max_dense_k * 2);
            const mxh_base = try rk.trackAlloc(&eng.hip, 4 * 32 * dim * 2);
            for (0..4) |mi| rk.exl3_multi_xh[mi] = mxh_base + mi * 32 * dim * 2;
        }
        rk.exl3_w_scratch_bytes = @max(@max(@as(usize, k_dim) * dim, @as(usize, rk.dims.dense_hidden) * dim), @max(2 * dim * dim, @max(mqa_h * cfg.head_dim * dim, @as(usize, rk.dims.shared_hidden) * dim))) + 65536;
        rk.exl3_w_scratch = try rk.trackAlloc(&eng.hip, rk.exl3_w_scratch_bytes);
        rk.exl3_dense_xq = try rk.trackAlloc(&eng.hip, m_max * max_dense_k);
        rk.exl3_dense_xsc = try rk.trackAlloc(&eng.hip, m_max * @max(@as(usize, 1), max_dense_k / 32) * 4);
        rk.exl3_dense_xsum = try rk.trackAlloc(&eng.hip, m_max * 4);
        const small_pairs = @as(usize, 32) * @as(usize, cfg.moe.num_experts_per_tok);
        if (is_exl3) {
            const rot_pairs = if (fast_exl3) small_pairs else max_pairs;
            rk.exl3_rot_in = try rk.trackAlloc(&eng.hip, rot_pairs * latent * 2);
            rk.exl3_inter_rot = try rk.trackAlloc(&eng.hip, rot_pairs * hidden_e * 2);
        }
        rk.moe_inter = try rk.trackAlloc(&eng.hip, phase_b);
        rk.phase_arena_bytes = phase_b;
        rk.wy_scratch = rk.moe_inter;
        rk.idx_scores = rk.moe_inter;
        rk.mtp_concat_buf = rk.moe_inter;
        rk.comm_scratch = rk.moe_inter;
        if (is_exl3) {
            rk.moe_xq = try rk.trackAlloc(&eng.hip, max_pairs * @max(latent, hidden_e));
            const moe_blks = @max(@as(usize, 1), hidden_e / 128);
            rk.moe_xsc = try rk.trackAlloc(&eng.hip, max_pairs * moe_blks * 4);
            rk.moe_xsum = try rk.trackAlloc(&eng.hip, max_pairs * moe_blks * 4);
        } else {
            rk.moe_xq = try rk.trackAlloc(&eng.hip, m_max * latent);
            rk.moe_xsc = try rk.trackAlloc(&eng.hip, m_max * @max(@as(usize, 1), latent / 32) * 4);
        }
        rk.moe_ecounts = try rk.trackAlloc(&eng.hip, E * 4); rk.moe_eoffsets = try rk.trackAlloc(&eng.hip, E * 4);
        rk.moe_spairs = try rk.trackAlloc(&eng.hip, max_pairs * 4); rk.moe_active = try rk.trackAlloc(&eng.hip, @max(E, 4096) * 4);
        rk.moe_nactive = try rk.trackAlloc(&eng.hip, 16);
        rk.latent_out = try rk.trackAlloc(&eng.hip, m_max * latent * 2);
        rk.latent_norm = try rk.trackAlloc(&eng.hip, m_max * latent * 2);
        rk.mtp_embed_buf = try rk.trackAlloc(&eng.hip, dim * 2); rk.mtp_hidden_buf = try rk.trackAlloc(&eng.hip, b_max * dim * 2);
        rk.mtp_norm_snaps = try rk.trackAlloc(&eng.hip, @max(b_max, 4 * (mtp_mod.max_mtp_depth + 1)) * dim * 2);
        rk.split_partial_f32 = try rk.trackAlloc(&eng.hip, @max(2 * 1024 * 1024, max_pairs * latent) * 4);
        rk.logits_f32_buf = try rk.trackAlloc(&eng.hip, b_max * @as(usize, rk.dims.vocab_shard) * 4);
        rk.argmax_pvals = try rk.trackAlloc(&eng.hip, b_max * 64 * 4); rk.argmax_pids = try rk.trackAlloc(&eng.hip, b_max * 64 * 4);
        const am_base = try rk.trackAlloc(&eng.hip, b_max * 8);
        rk.argmax_val_buf = am_base; rk.argmax_buf = am_base + b_max * 4;
        const tk_base = try rk.trackAlloc(&eng.hip, b_max * 64 * 8);
        rk.topk_vals_buf = tk_base; rk.topk_ids_buf = tk_base + b_max * 64 * 4;
        rk.topk_pvals = try rk.trackAlloc(&eng.hip, b_max * 64 * 64 * 4); rk.topk_pids = try rk.trackAlloc(&eng.hip, b_max * 64 * 64 * 4);
        const n_gdp_l = cfg.countKind(.gdp);
        const n_mqa_l = cfg.countKind(.sparse_mqa);
        rk.batch_ptrs = try rk.trackAlloc(&eng.hip, (6 + n_gdp_l * 4 + n_mqa_l * 6) * b_max * 8);
        rk.batch_gdp_ptrs = rk.batch_ptrs + b_max * 6 * 8;
        rk.batch_mqa_ptrs = rk.batch_gdp_ptrs + n_gdp_l * b_max * 4 * 8;
        rk.batch_pos = try rk.trackAlloc(&eng.hip, b_max * 4);
        rk.batch_mtp_aux = try rk.trackAlloc(&eng.hip, 128 * 1024);
        rk.batch_draft.d_draft_ids = try rk.trackAlloc(&eng.hip, b_max * 4);
        rk.batch_draft.d_verify_ids = try rk.trackAlloc(&eng.hip, b_max * 4);
        rk.batch_draft.d_slot_meta = try rk.trackAlloc(&eng.hip, 16 * 8 * 4);
        const dm_base = try rk.trackAlloc(&eng.hip, b_max * 128 * 8);
        rk.batch_draft.d_mvals = dm_base; rk.batch_draft.d_mids = dm_base + b_max * 128 * 4;
        rk.batch_meta_host = try eng.hip.hostAllocCoherent(640 * 1024);
        rk.sk_done_cnt = try rk.trackAlloc(&eng.hip, 1024 * 4);
        try eng.hip.zero(rk.sk_done_cnt, 1024 * 4);
        const fp8_pair_bytes = m_max * (dim + latent) + m_max * 8 + 512;
        rk.fp8_ar_send = try rk.trackAlloc(&eng.hip, fp8_pair_bytes);
        rk.fp8_ar_recv = try rk.trackAlloc(&eng.hip, fp8_pair_bytes);
    }

    if (is_tiered) try kv_tiered.initTieredRuntime(eng);
}

fn allocMqaCache(h: *const @import("hip_api.zig").Hip, rk: anytype, mc: *types.MqaCache, max_seq: u32, hot_tokens: u32, head_dim: u32, idx_dim: u32, topk: u32, is_tiered: bool) !void {
    mc.k_idx_cache = try rk.trackAlloc(h, @as(usize, max_seq) * idx_dim);
    mc.k_idx_scale = try rk.trackAlloc(h, @as(usize, max_seq) * 4);
    mc.k_cache = try rk.trackAlloc(h, @as(usize, hot_tokens) * head_dim);
    mc.k_scale = try rk.trackAlloc(h, @as(usize, hot_tokens) * 4);
    mc.v_cache = try rk.trackAlloc(h, @as(usize, hot_tokens) * head_dim);
    mc.v_scale = try rk.trackAlloc(h, @as(usize, hot_tokens) * 4);
    if (is_tiered) {
        mc.stage_k = try rk.trackAlloc(h, @as(usize, kv_nvme.block_tokens) * head_dim);
        mc.stage_ks = try rk.trackAlloc(h, @as(usize, kv_nvme.block_tokens) * 4);
        mc.stage_v = try rk.trackAlloc(h, @as(usize, kv_nvme.block_tokens) * head_dim);
        mc.stage_vs = try rk.trackAlloc(h, @as(usize, kv_nvme.block_tokens) * 4);
        mc.compact_k = try rk.trackAlloc(h, @as(usize, topk) * head_dim);
        mc.compact_ks = try rk.trackAlloc(h, @as(usize, topk) * 4);
        mc.compact_v = try rk.trackAlloc(h, @as(usize, topk) * head_dim);
        mc.compact_vs = try rk.trackAlloc(h, @as(usize, topk) * 4);
    }
}

pub fn loadShards(eng: anytype, io: std.Io, dir: []const u8) !void {
    const idx_text = try weights_mod.Index.loadIndexText(io, eng.a, dir);
    defer eng.a.free(idx_text);

    const parsed = try std.json.parseFromSlice(std.json.Value, eng.a, idx_text, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.BadSafetensors;
    const wm_val = parsed.value.object.get("weight_map") orelse return error.BadSafetensors;
    if (wm_val != .object) return error.BadSafetensors;

    var shard_set: std.StringHashMapUnmanaged(void) = .empty;
    defer shard_set.deinit(eng.a);
    var it = wm_val.object.iterator();
    while (it.next()) |e| {
        if (e.value_ptr.* == .string) try shard_set.put(eng.a, e.value_ptr.string, {});
    }

    var stage: []u8 = &.{};
    defer if (stage.len > 0) eng.a.free(stage);
    var gpu_stage: [tp_plan.max_ranks]u64 = @splat(0);
    var gpu_stage_cap: [tp_plan.max_ranks]usize = @splat(0);
    defer for (eng.ranks, 0..) |rk, ri| {
        if (gpu_stage[ri] != 0) {
            eng.hip.setDevice(rk.device_id) catch {};
            eng.hip.free(gpu_stage[ri]);
        }
    };

    var sit = shard_set.keyIterator();
    while (sit.next()) |shard_name_ptr| {
        const spath = try std.fs.path.join(eng.a, &.{ dir, shard_name_ptr.* });
        defer eng.a.free(spath);

        const file = try std.Io.Dir.cwd().openFile(io, spath, .{});
        defer file.close(io);

        var hdr_len_bytes: [8]u8 = undefined;
        if (try file.readPositionalAll(io, &hdr_len_bytes, 0) != 8) return error.BadSafetensors;
        const hdr_len: usize = @intCast(std.mem.readInt(u64, &hdr_len_bytes, .little));
        const hdr_buf = try eng.a.alloc(u8, hdr_len);
        defer eng.a.free(hdr_buf);
        if (try file.readPositionalAll(io, hdr_buf, 8) != hdr_len) return error.BadSafetensors;

        const data_base: u64 = 8 + hdr_len;
        const hdr_parsed = try std.json.parseFromSlice(std.json.Value, eng.a, hdr_buf, .{});
        defer hdr_parsed.deinit();
        if (hdr_parsed.value != .object) return error.BadSafetensors;

        var hit = hdr_parsed.value.object.iterator();
        while (hit.next()) |entry| {
            const name = entry.key_ptr.*;
            if (std.mem.eql(u8, name, "__metadata__")) continue;
            if (eng.resolveTarget(&eng.ranks[0], name) == null) continue;
            if (entry.value_ptr.* != .object) return error.BadSafetensors;
            const obj = entry.value_ptr.object;
            const offs_v = obj.get("data_offsets") orelse return error.BadSafetensors;
            if (offs_v != .array or offs_v.array.items.len < 2) return error.BadSafetensors;
            const raw0 = offs_v.array.items[0].integer;
            const raw1 = offs_v.array.items[1].integer;
            if (raw0 < 0 or raw1 < raw0) return error.BadSafetensors;
            const off0: u64 = @intCast(raw0);
            const nbytes: usize = @intCast(raw1 - raw0);

            if (stage.len < nbytes) {
                if (stage.len > 0) eng.a.free(stage);
                stage = try eng.a.alloc(u8, nbytes);
            }
            if (try file.readPositionalAll(io, stage[0..nbytes], data_base + off0) != nbytes) {
                return error.ShortRead;
            }
            for (eng.ranks, 0..) |*rk, ri| {
                const dest = eng.resolveTarget(rk, name) orelse continue;
                try eng.hip.setDevice(rk.device_id);
                try uploadTensorToRank(eng, rk, dest, obj, stage[0..nbytes], &gpu_stage[ri], &gpu_stage_cap[ri]);
            }
        }
    }
    try finalizeExl3Tables(eng);
    for (eng.ranks) |*rk| rk.mtp_q2_stage.deinit(eng.a);
}

fn uploadTensorToRank(eng: anytype, rk: anytype, dest: types.Target, obj: std.json.ObjectMap, raw: []const u8, gpu_stage: *u64, gpu_stage_cap: *usize) !void {
    const world = rk.dims.world;
    const rank = rk.dims.rank;
    switch (dest) {
        .alloc_into => |slot_ptr| {
            const gpu = try rk.trackAlloc(&eng.hip, raw.len);
            try eng.hip.htod(gpu, raw);
            slot_ptr.* = gpu;
        },
        .alloc_slice_rows => |slot_ptr| {
            const dims = try readShape2D(obj);
            const eb = raw.len / (dims[0] * dims[1]);
            const sl = try tp_plan.sliceMatrix2D(eng.a, raw, dims[0], dims[1], eb, .column_split, rank, world);
            defer eng.a.free(sl);
            const gpu = try rk.trackAlloc(&eng.hip, sl.len);
            try eng.hip.htod(gpu, sl);
            slot_ptr.* = gpu;
        },
        .alloc_slice_1d => |slot_ptr| {
            const len = try readShape1D(obj);
            const eb = raw.len / len;
            const sl = try tp_plan.sliceVector1D(eng.a, raw, len, eb, rank, world);
            defer eng.a.free(sl);
            const gpu = try rk.trackAlloc(&eng.hip, sl.len);
            try eng.hip.htod(gpu, sl);
            slot_ptr.* = gpu;
        },
        .alloc_bf16_linear => |lt| {
            const dims = try readShape2D(obj);
            const sl = try tp_plan.sliceMatrix2D(eng.a, raw, dims[0], dims[1], 2, lt.shard, rank, world);
            defer eng.a.free(sl);
            const n_sh: i32 = @intCast(if (lt.shard == .column_split) dims[0] / world else dims[0]);
            const k_sh: i32 = @intCast(if (lt.shard == .row_split) dims[1] / world else dims[1]);
            if (ops_w16.shouldUseMtpDenseQ2(eng, rk, lt.lin) and (k_sh & 31) == 0) {
                if (gpu_stage_cap.* < sl.len) {
                    if (gpu_stage.* != 0) eng.hip.free(gpu_stage.*);
                    gpu_stage.* = try eng.hip.alloc(sl.len);
                    gpu_stage_cap.* = sl.len;
                }
                try eng.hip.htod(gpu_stage.*, sl);
                try ops_w16.quantizeBf16LinearToQ2G32(eng, rk, lt.lin, gpu_stage.*, n_sh, k_sh);
            } else {
                const gpu = try rk.trackAlloc(&eng.hip, sl.len);
                try eng.hip.htod(gpu, sl);
                lt.lin.bf16_w = gpu;
            }
        },
        .router_biases => |moe| {
            const dtype = if (obj.get("dtype")) |dv| (if (dv == .string) dv.string else "F32") else "F32";
            try copyRouterBiasesToHost(eng.a, moe, raw, dtype);
            const f32_bytes = std.mem.sliceAsBytes(moe.host_router_biases);
            const gpu = try rk.trackAlloc(&eng.hip, f32_bytes.len);
            try eng.hip.htod(gpu, f32_bytes);
            moe.router_biases = gpu;
        },
        .quant_fp8 => |lt| {
            const dims = try readShape2D(obj);
            const sl = try tp_plan.sliceMatrix2D(eng.a, raw, dims[0], dims[1], 2, lt.shard, rank, world);
            defer eng.a.free(sl);
            const n_sh: i32 = @intCast(if (lt.shard == .column_split) dims[0] / world else dims[0]);
            const k_sh: i32 = @intCast(if (lt.shard == .row_split) dims[1] / world else dims[1]);
            if (gpu_stage_cap.* < sl.len) {
                if (gpu_stage.* != 0) eng.hip.free(gpu_stage.*);
                gpu_stage.* = try eng.hip.alloc(sl.len);
                gpu_stage_cap.* = sl.len;
            }
            try eng.hip.htod(gpu_stage.*, sl);
            const mtp_q2 = ops_w16.shouldUseMtpDenseQ2(eng, rk, lt.lin) and (k_sh & 31) == 0;
            if (mtp_q2) try ops_w16.quantizeBf16LinearToQ2G32(eng, rk, lt.lin, gpu_stage.*, n_sh, k_sh);
            if (!mtp_q2 or ops_w16.mtpDenseNeedsPrefillWeight(rk, lt.lin)) {
                lt.lin.w = try rk.trackAlloc(&eng.hip, @as(usize, @intCast(n_sh)) * @as(usize, @intCast(k_sh)));
                lt.lin.scale = try rk.trackAlloc(&eng.hip, @as(usize, @intCast(n_sh)) * 4);
                var p_src = gpu_stage.*; var p_dst = lt.lin.w; var p_sc = lt.lin.scale; var pn = n_sh; var pk = k_sh;
                var args = [_]?*anyopaque{ &p_src, &p_dst, &p_sc, &pn, &pk };
                try eng.hip.launch(rk.k.quantize_bf16_to_fp8, .{ @intCast(n_sh), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
                try eng.hip.syncDevice();
            }
        },
        .i8w32_linear => |lt| {
            const dims = try readShape2D(obj);
            const eb: usize = if (lt.is_scale) 2 else 1;
            const sl = try tp_plan.sliceMatrix2D(eng.a, raw, dims[0], dims[1], eb, lt.shard, rank, world);
            defer eng.a.free(sl);
            const n_sh: usize = if (lt.shard == .column_split) dims[0] / world else dims[0];
            const k_sh: usize = if (lt.shard == .row_split) dims[1] / world else dims[1];
            const mtp_q2 = ops_w16.shouldUseMtpDenseQ2(eng, rk, lt.lin);
            if (mtp_q2) try ops_w16.stageI8W32MtpDenseToQ2G32(eng, rk, lt.lin, sl, n_sh, k_sh, lt.is_scale);
            if (!mtp_q2 or ops_w16.mtpDenseNeedsPrefillWeight(rk, lt.lin)) {
                const gpu = try rk.trackAlloc(&eng.hip, sl.len);
                try eng.hip.htod(gpu, sl);
                if (lt.is_scale) lt.lin.i8w32_scales = gpu else lt.lin.i8w32_w = gpu;
            }
            if (lt.lin == &rk.lm_head) try hip_mtp.uploadDraftLmHead(eng, rk, raw, dims[1], lt.is_scale);
        },
        .exl3_linear => |ex| {
            switch (ex.kind) {
                .mul1 => {
                    ex.lin.exl3_mul24 = try parseMul1IsMul24(raw);
                },
                .trellis => {
                    const sh = try readShape3D(obj);
                    if (sh[2] == 0 or (sh[2] % 8) != 0) return error.BadSafetensors;
                    const k2_val = sh[2] / 8;
                    if (k2_val < 2 or k2_val > 16) return error.UnsupportedExl3K2;
                    const tile_bytes = sh[2] * 2;
                    const sl = try tp_plan.sliceExl3Trellis(eng.a, raw, sh[0], sh[1], tile_bytes, ex.shard, rank, world);
                    defer eng.a.free(sl);
                    const gpu = try rk.trackAlloc(&eng.hip, sl.len);
                    try eng.hip.htod(gpu, sl);
                    ex.lin.exl3_trellis = gpu;
                    ex.lin.exl3_k2 = @intCast(k2_val);
                    ex.lin.exl3_n_tiles = @intCast(if (ex.shard == .column_split) sh[1] / world else sh[1]);
                },
                .suh => {
                    const len = try readShape1D(obj);
                    const sl = if (ex.shard == .row_split)
                        try tp_plan.sliceVector1D(eng.a, raw, len, 2, rank, world)
                    else
                        try eng.a.dupe(u8, raw);
                    defer eng.a.free(sl);
                    const gpu = try rk.trackAlloc(&eng.hip, sl.len);
                    try eng.hip.htod(gpu, sl);
                    ex.lin.exl3_suh = gpu;
                },
                .svh => {
                    const len = try readShape1D(obj);
                    const sl = if (ex.shard == .column_split)
                        try tp_plan.sliceVector1D(eng.a, raw, len, 2, rank, world)
                    else
                        try eng.a.dupe(u8, raw);
                    defer eng.a.free(sl);
                    const gpu = try rk.trackAlloc(&eng.hip, sl.len);
                    try eng.hip.htod(gpu, sl);
                    ex.lin.exl3_svh = gpu;
                },
            }
        },
        .exl3_expert => |ex| {
            const hidden_e: usize = eng.cfg.moe.expert_hidden_dim;
            const latent: usize = eng.cfg.moe.expert_latent_dim;
            const t = &ex.moe.exl3;
            const owned = rk.dims.ownsExpert(ex.expert);
            switch (ex.kind) {
                .mul1 => {
                    const is_m24 = try parseMul1IsMul24(raw);
                    if (ex.is_w2) t.w2_mul24 = is_m24 else t.w1_mul24 = is_m24;
                },
                .trellis => {
                    const n_rows = if (ex.is_w2) latent else hidden_e;
                    const k_cols = if (ex.is_w2) hidden_e else latent;
                    const k2 = try weights_mod.inferExl3K2(n_rows, k_cols, raw.len);
                    if (ex.is_w2) t.global_w2_k2[ex.expert] = k2 else t.global_w1_k2[ex.expert] = k2;
                    if (!owned) return;
                    const gpu = try rk.trackAlloc(&eng.hip, raw.len);
                    try eng.hip.htod(gpu, raw);
                    if (ex.is_w2) {
                        t.host_w2_ptrs[ex.expert] = gpu;
                        t.host_w2_k2[ex.expert] = k2;
                    } else {
                        t.host_w1_ptrs[ex.expert] = gpu;
                        t.host_w1_k2[ex.expert] = k2;
                    }
                },
                .suh => {
                    if (!owned) return;
                    const stride = if (ex.is_w2) hidden_e * 2 else latent * 2;
                    const base = if (ex.is_w2) t.w2_suh else t.w1_suh;
                    try eng.hip.htod(base + ex.expert * stride, raw);
                },
                .svh => {
                    if (!owned) return;
                    const stride = if (ex.is_w2) latent * 2 else hidden_e * 2;
                    const base = if (ex.is_w2) t.w2_svh else t.w1_svh;
                    try eng.hip.htod(base + ex.expert * stride, raw);
                },
            }
        },
        .mxfp4_expert => |ex| {
            if (ex.moe.q2_enabled) try ops_w16.uploadMtpQ2MoeExpert(eng, rk, ex, raw, gpu_stage, gpu_stage_cap)
            else try ops_w15.uploadMxfp4Expert(eng, rk, ex, raw);
        },
    }
}

fn parseMul1IsMul24(raw: []const u8) !bool {
    if (raw.len != 4) return error.BadSafetensors;
    const v = std.mem.readInt(u32, raw[0..4], .little);
    if (v == 0x00DCD12D) return true;
    if (v == 0x83DCD12D) return false;
    return error.UnsupportedExl3Mul1;
}

fn readShape1D(obj: std.json.ObjectMap) !usize {
    const sv = obj.get("shape") orelse return error.BadSafetensors;
    if (sv != .array or sv.array.items.len < 1 or sv.array.items[0] != .integer or sv.array.items[0].integer <= 0) return error.BadSafetensors;
    return @intCast(sv.array.items[0].integer);
}

fn readShape2D(obj: std.json.ObjectMap) ![2]usize {
    const sv = obj.get("shape") orelse return error.BadSafetensors;
    if (sv != .array or sv.array.items.len < 2) return error.BadSafetensors;
    const s0 = sv.array.items[0]; const s1 = sv.array.items[1];
    if (s0 != .integer or s1 != .integer or s0.integer <= 0 or s1.integer <= 0) return error.BadSafetensors;
    return .{ @intCast(s0.integer), @intCast(s1.integer) };
}

fn readShape3D(obj: std.json.ObjectMap) ![3]usize {
    const sv = obj.get("shape") orelse return error.BadSafetensors;
    if (sv != .array or sv.array.items.len != 3) return error.BadSafetensors;
    var out: [3]usize = undefined;
    for (0..3) |i| {
        const it = sv.array.items[i];
        if (it != .integer or it.integer <= 0) return error.BadSafetensors;
        out[i] = @intCast(it.integer);
    }
    return out;
}

fn copyRouterBiasesToHost(a: std.mem.Allocator, moe: *types.MoeWeights, raw: []const u8, dtype: []const u8) !void {
    if (moe.host_router_biases.len > 0) a.free(moe.host_router_biases);
    const is_f32 = std.mem.eql(u8, dtype, "F32");
    if (!is_f32 and !std.mem.eql(u8, dtype, "BF16")) return error.BadSafetensors;
    const elem: usize = if (is_f32) 4 else 2;
    if (raw.len % elem != 0) return error.BadSafetensors;
    const out = try a.alloc(f32, raw.len / elem);
    for (0..out.len) |i| out[i] = if (is_f32) @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little)) else @bitCast(@as(u32, std.mem.readInt(u16, raw[i * 2 ..][0..2], .little)) << 16);
    moe.host_router_biases = out;
}
