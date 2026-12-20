//! Mistral 5 HIP Wave 18A: 768 TOPS EXL3->FP8 WMMA dense/MoE wrappers & 1M context tiered VRAM planner.
const std = @import("std");
const types = @import("hip_types.zig");
const kv_nvme = @import("kv_nvme.zig");

/// Native 768 TOPS gfx1201 FP8 WMMA for EXL3 MUL24 K2=12 dense prefill (rows>=33) and verify (rows=2..32).
pub fn gemvExl3DenseFp8W18(
    eng: anytype,
    rk: anytype,
    lin: types.LinearWeight,
    x: u64,
    y: u64,
    rows: i32,
    N: i32,
    K: i32,
    y_dtype: i32,
) !bool {
    if (!eng.policy.exl3_int8 or !eng.policy.exl3_fp8) return false;
    if (!lin.exl3_mul24 or lin.exl3_k2 != 12 or rows < 9 or K < 128 or (K & 127) != 0 or (N & 127) != 0) return false;
    if (rk.exl3_dense_xq == 0 or rk.exl3_dense_xsc == 0) return false;
    const nb = @divTrunc(N, 128);
    if (rows <= 32 and nb > 1024) return false;

    const tw: i64 = 48;
    const n_tiles: i64 = if (lin.exl3_n_tiles > 0) lin.exl3_n_tiles else @divTrunc(@as(i64, N), 16);
    var stride_k: i64 = n_tiles * tw;
    var stride_nb: i64 = 8 * tw;
    var pact: u64 = if (rows <= 32 and eng.capture_exact_rows and rk.d_actual_rows != 0) rk.d_actual_rows else 0;

    var px = x;
    var psuh = lin.exl3_suh;
    var pxq = rk.exl3_dense_xq;
    var pxsc = rk.exl3_dense_xsc;
    var pr = rows;
    var pk = K;
    var r_args = [_]?*anyopaque{ &px, &psuh, &pxq, &pxsc, &pact, &pr, &pk };
    if (rows <= 128) {
        try eng.hip.launchOn(rk.stream, rk.k.w18.exl3_rot_quant_fp8, .{ @intCast(rows), 1, 1 }, .{ 32, 1, 1 }, 0, &r_args);
    } else {
        try eng.hip.launchOn(rk.stream, rk.k.w18.exl3_rot_quant_fp8, .{ @intCast(@divTrunc(rows + 7, 8)), 1, 1 }, .{ 256, 1, 1 }, 0, &r_args);
    }

    var pt = lin.exl3_trellis;
    var psvh = lin.exl3_svh;
    var py = y;
    var pyd = y_dtype;
    var pn = N;
    if (rows <= 32) {
        const sk = pickSmallSk(rows, nb, K);
        var ppart = rk.split_partial_f32;
        var pdone = rk.sk_done_cnt;
        var psk = sk;
        var l_args = [_]?*anyopaque{
            &pxq, &pxsc, &pt, &stride_k, &stride_nb, &psvh, &py, &ppart, &pdone, &pact, &pyd, &pr, &pn, &pk, &psk,
        };
        try eng.hip.launchOn(rk.stream, rk.k.w18.exl3_dense_fp8_wmma_r32_k12_sk, .{ @intCast(nb), @intCast(sk), 1 }, .{ 256, 1, 1 }, 0, &l_args);
        return true;
    }

    if (rows >= 256 and rk.exl3_w_scratch != 0 and @as(usize, @intCast(N)) * @as(usize, @intCast(K)) <= rk.exl3_w_scratch_bytes) {
        var pw = rk.exl3_w_scratch;
        var d_args = [_]?*anyopaque{ &pt, &stride_k, &stride_nb, &pw, &pn, &pk };
        try eng.hip.launchOn(rk.stream, rk.k.w18.exl3_mul24_dequant_k12_fp8, .{ @intCast(nb), @intCast(@divTrunc(K, 16)), 1 }, .{ 256, 1, 1 }, 0, &d_args);
        var g_args = [_]?*anyopaque{ &pxq, &pxsc, &pw, &psvh, &py, &pyd, &pr, &pn, &pk };
        try eng.hip.launchOn(rk.stream, rk.k.w18.fp8_wmma_gemm_k12_epi, .{ @intCast(nb), @intCast(@divTrunc(rows + 127, 128)), 1 }, .{ 256, 1, 1 }, 0, &g_args);
        return true;
    }

    var w_args = [_]?*anyopaque{ &pxq, &pxsc, &pt, &stride_k, &stride_nb, &psvh, &py, &pyd, &pr, &pn, &pk };
    try eng.hip.launchOn(rk.stream, rk.k.w18.exl3_dense_fp8_wmma_k12, .{ @intCast(nb), @intCast(@divTrunc(rows + 127, 128)), 1 }, .{ 256, 1, 1 }, 0, &w_args);
    return true;
}

/// Native 768 TOPS gfx1201 FP8 WMMA for EXL3 routed MoE prefill (rows>=33, BM=128/64, BN=128, BK=64).
pub fn runExl3MoePrefillFp8W18(
    eng: anytype,
    rk: anytype,
    t: *const types.Exl3ExpertTable,
    rows: i32,
    topk: i32,
    hidden_e: i32,
    latent: i32,
    num_experts: i32,
) !bool {
    if (!eng.policy.exl3_int8 or !eng.policy.exl3_fp8) return false;
    if (rows < 33 or !t.w1_mul24 or !t.w2_mul24 or t.w1_uniform_k2 != 6 or t.w2_uniform_k2 != 7) return false;
    if ((hidden_e & 127) != 0 or (latent & 127) != 0 or hidden_e > 2048 or latent > 2048) return false;

    const pairs: i32 = rows * topk;
    const pairs_u: usize = @intCast(pairs);
    const he_u: usize = @intCast(hidden_e);
    const w2_xfp8: u64 = rk.moe_inter;
    const w2_xsc: u64 = std.mem.alignForward(u64, w2_xfp8 + pairs_u * he_u, 256);
    const tile_desc_64: u64 = rk.moe_active + 512 * 4;
    const tile_desc_128: u64 = rk.moe_active + 2560 * 4;
    const gy_w1: u32 = @intCast(@min(@divTrunc(pairs, 128) + 256, 1536));
    const gy_w2: u32 = @intCast(@min(@divTrunc(pairs, 64) + 256, 1536));
    {
        var pids = rk.top_ids; var pptrs = t.w1_trellis_ptrs; var pcnt = rk.moe_ecounts; var poff = rk.moe_eoffsets;
        var psp = rk.moe_spairs; var pact = rk.moe_active; var pnact = rk.moe_nactive; var ptot = pairs; var pe = num_experts;
        var args = [_]?*anyopaque{ &pids, &pptrs, &pcnt, &poff, &psp, &pact, &pnact, &ptot, &pe };
        try eng.hip.launchOn(rk.stream, if (num_experts <= 512) rk.k.w14.moe_bucket_sort_512 else rk.k.moe_bucket_sort, .{ 1, 1, 1 }, .{ 512, 1, 1 }, 0, &args);
        var ptd = tile_desc_64; var pmax: i32 = 2048;
        var targs = [_]?*anyopaque{ &pact, &pcnt, &pnact, &ptd, &pmax };
        try eng.hip.launchOn(rk.stream, rk.k.w14.moe_build_tiles_64, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, &targs);
    }
    {
        var px = rk.latent_in; var pids = rk.top_ids; var psp = rk.moe_spairs; var pnact = rk.moe_nactive;
        var psuh = t.w1_suh; var pxq = rk.moe_xq; var pxsc = rk.moe_xsc;
        var pr = rows; var ptk = topk; var pk = latent;
        var args = [_]?*anyopaque{ &px, &pids, &psp, &pnact, &psuh, &pxq, &pxsc, &pr, &ptk, &pk };
        try eng.hip.launchOn(rk.stream, rk.k.w18.moe_rot_quant_fp8, .{ @intCast(pairs), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
    }
    {
        var pxq = rk.moe_xq; var pxsc = rk.moe_xsc; var pptrs = t.w1_trellis_ptrs; var psvh = t.w1_svh;
        var psuh2 = t.w2_suh; var ptd = tile_desc_128; var pnact = rk.moe_nactive; var poff = rk.moe_eoffsets;
        var pcnt = rk.moe_ecounts; var poq = w2_xfp8; var posc = w2_xsc; var pn = hidden_e; var pk = latent;
        var psc: f32 = eng.cfg.squared_relu_tanh_clamp_scale; var pinv: f32 = 1.0 / psc;
        var args = [_]?*anyopaque{ &pxq, &pxsc, &pptrs, &psvh, &psuh2, &ptd, &pnact, &poff, &pcnt, &poq, &posc, &pn, &pk, &psc, &pinv };
        try eng.hip.launchOn(rk.stream, rk.k.w18.exl3_moe_w1_fp8_fused_k6, .{ @intCast(@divTrunc(hidden_e, 128)), gy_w1, 1 }, .{ 256, 1, 1 }, 0, &args);
    }
    {
        var pxq = w2_xfp8; var pxsc = w2_xsc; var pptrs = t.w2_trellis_ptrs; var psvh = t.w2_svh;
        var ptd = tile_desc_64; var pnact = rk.moe_nactive; var poff = rk.moe_eoffsets; var pcnt = rk.moe_ecounts;
        var psp = rk.moe_spairs; var pwts = rk.top_weights; var ppart = rk.split_partial_f32;
        var pn = latent; var pk = hidden_e;
        var args = [_]?*anyopaque{ &pxq, &pxsc, &pptrs, &psvh, &ptd, &pnact, &poff, &pcnt, &psp, &pwts, &ppart, &pn, &pk };
        try eng.hip.launchOn(rk.stream, rk.k.w18.exl3_moe_w2_fp8_blk_k7, .{ @intCast(@divTrunc(latent, 128)), gy_w2, 1 }, .{ 256, 1, 1 }, 0, &args);
    }
    try launchMaskedReduce(eng, rk, t.w2_trellis_ptrs, rows, topk, 1, latent, num_experts);
    return true;
}

/// Native 768 TOPS gfx1201 FP8 WMMA for EXL3 small-M (rows=2..32) verify routed MoE.
pub fn runExl3MoeSmallFp8W18(
    eng: anytype,
    rk: anytype,
    t: *const types.Exl3ExpertTable,
    rows: i32,
    topk: i32,
    hidden_e: i32,
    latent: i32,
    num_experts: i32,
) !bool {
    if (!eng.policy.exl3_int8 or !eng.policy.exl3_fp8) return false;
    if (rows < 9 or rows > 32 or !t.w1_mul24 or !t.w2_mul24 or t.w1_uniform_k2 != 6 or t.w2_uniform_k2 != 7) return false;
    if ((hidden_e & 127) != 0 or (latent & 127) != 0 or hidden_e > 2048 or latent > 2048) return false;

    const pairs: i32 = rows * topk;
    const pairs_u: usize = @intCast(pairs);
    const he_u: usize = @intCast(hidden_e);
    const max_act: u32 = @intCast(@min(pairs, @min(num_experts, 256)));
    const w2_xfp8: u64 = rk.moe_inter;
    const w2_xsc: u64 = std.mem.alignForward(u64, w2_xfp8 + pairs_u * he_u, 256);
    {
        var pids = rk.top_ids; var pptrs1 = t.w1_trellis_ptrs; var pcnt = rk.moe_ecounts; var poff = rk.moe_eoffsets;
        var psp = rk.moe_spairs; var pact = rk.moe_active; var pnact = rk.moe_nactive; var ptot = pairs; var pe = num_experts;
        var b_args = [_]?*anyopaque{ &pids, &pptrs1, &pcnt, &poff, &psp, &pact, &pnact, &ptot, &pe };
        try eng.hip.launchOn(rk.stream, if (num_experts <= 512) rk.k.w14.moe_bucket_sort_512 else rk.k.moe_bucket_sort, .{ 1, 1, 1 }, .{ 512, 1, 1 }, 0, &b_args);
    }
    {
        var px = rk.latent_in; var pids = rk.top_ids; var psp = rk.moe_spairs; var pnact = rk.moe_nactive;
        var psuh = t.w1_suh; var pxq = rk.moe_xq; var pxsc = rk.moe_xsc;
        var pr = rows; var ptk = topk; var pk = latent;
        var args = [_]?*anyopaque{ &px, &pids, &psp, &pnact, &psuh, &pxq, &pxsc, &pr, &ptk, &pk };
        try eng.hip.launchOn(rk.stream, rk.k.w18.moe_rot_quant_fp8, .{ @intCast(pairs), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
    }
    {
        var pxq = rk.moe_xq; var pxsc = rk.moe_xsc; var pptrs1 = t.w1_trellis_ptrs; var psvh1 = t.w1_svh;
        var psuh2 = t.w2_suh; var pact = rk.moe_active; var pnact = rk.moe_nactive; var poff = rk.moe_eoffsets;
        var pcnt = rk.moe_ecounts; var poq = w2_xfp8; var posc = w2_xsc; var pn = hidden_e; var pk = latent;
        var psc: f32 = eng.cfg.squared_relu_tanh_clamp_scale; var pinv: f32 = 1.0 / psc;
        var a1 = [_]?*anyopaque{ &pxq, &pxsc, &pptrs1, &psvh1, &psuh2, &pact, &pnact, &poff, &pcnt, &poq, &posc, &pn, &pk, &psc, &pinv };
        try eng.hip.launchOn(rk.stream, rk.k.w18.exl3_moe_w1_fp8_m32_k6, .{ @intCast(@divTrunc(hidden_e, 128)), max_act, 1 }, .{ 256, 1, 1 }, 0, &a1);
    }
    {
        const n_kb = @divTrunc(hidden_e, 128);
        var psk: i32 = if (rows <= 4 and n_kb >= 4) 4 else if (rows <= 8 and n_kb >= 2) 2 else 1;
        var pxq = w2_xfp8; var pxsc = w2_xsc; var pptrs2 = t.w2_trellis_ptrs; var psvh2 = t.w2_svh;
        var pwts = rk.top_weights; var pact = rk.moe_active; var pnact = rk.moe_nactive; var poff = rk.moe_eoffsets;
        var pcnt = rk.moe_ecounts; var psp = rk.moe_spairs; var ppart = rk.split_partial_f32;
        var pn = latent; var pk = hidden_e;
        var a2 = [_]?*anyopaque{ &pxq, &pxsc, &pptrs2, &psvh2, &pwts, &pact, &pnact, &poff, &pcnt, &psp, &ppart, &pn, &pk, &psk };
        try eng.hip.launchOn(rk.stream, rk.k.w18.exl3_moe_w2_fp8_m32_k7, .{ @intCast(@divTrunc(latent, 128)), max_act, @intCast(psk) }, .{ 256, 1, 1 }, 0, &a2);
        try launchMaskedReduce(eng, rk, t.w2_trellis_ptrs, rows, topk, psk, latent, num_experts);
    }
    return true;
}

fn launchMaskedReduce(eng: anytype, rk: anytype, trellis_ptrs: u64, rows: i32, topk: i32, split_k: i32, dim: i32, num_experts: i32) !void {
    var pp = rk.split_partial_f32;
    var po = rk.latent_out;
    var pids = rk.top_ids;
    var pptrs = trellis_ptrs;
    var pact: u64 = if (eng.exact_rows_active) rk.d_step_meta + 12 else if (eng.capture_exact_rows and rk.d_actual_rows != 0) rk.d_actual_rows else 0;
    var pskip: u64 = if (eng.capture_skip_flag and rk.d_actual_rows != 0) rk.d_actual_rows + 8 else 0;
    var pr = rows;
    var ptk = topk;
    var psk = split_k;
    var pd = dim;
    var pe = num_experts;
    var args = [_]?*anyopaque{ &pp, &po, &pids, &pptrs, &pact, &pskip, &pr, &ptk, &psk, &pd, &pe };
    const tot4: usize = @as(usize, @intCast(rows)) * @as(usize, @intCast(@divTrunc(dim, 4)));
    try eng.hip.launchOn(rk.stream, rk.k.w12_reduce_f32_to_bf16_masked, .{ @intCast((tot4 + 255) / 256), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
}

fn pickSmallSk(rows: i32, nb: i32, K: i32) i32 {
    const nkt = @divTrunc(K, 16);
    const want: i32 = if (nb <= 4) 8 else if (nb <= 16) 4 else if (nb <= 32) 2 else 1;
    inline for (.{ 8, 4, 2 }) |sk| {
        if (sk <= want and nkt >= sk * 4 and @as(usize, @intCast(nb * sk * rows)) * 128 <= 2 * 1024 * 1024) return sk;
    }
    return 1;
}

// --- 1,048,576 (1M) Context Tiered VRAM Slot Planner ---

pub const default_card_vram_budget_bytes: u64 = 30_500 * 1024 * 1024;

pub const SlotKvPlan = struct {
    slot_idx_tokens: [16]u32 = @splat(0),
    slot_hot_tokens: [16]u32 = @splat(0),
    total_mqa_vram_bytes: u64 = 0,
};

pub const SlotVramPlanArgs = struct {
    max_seq: u32,
    num_slots: usize,
    is_tiered: bool,
    hot_tokens: u32,
    n_mqa_main: usize,
    mtp_enabled: bool,
    head_dim: usize,
    idx_dim: usize,
    topk: usize,
    used_vram_bytes: u64,
    fixed_runtime_bytes: u64,
    card_budget_bytes: u64 = default_card_vram_budget_bytes,
};

/// Plans per-slot VRAM hot-KV/indexer windows so 1M context fits in 31.86 GiB with uniform 1M slots.
pub fn planTieredSlotVram(args: SlotVramPlanArgs) SlotKvPlan {
    var plan: SlotKvPlan = .{};
    const n_slots = @min(args.num_slots, 16);
    const few = n_slots <= 4;
    const idx_b_tok: u64 = @intCast(args.idx_dim + 4);
    const kv_b_tok: u64 = @intCast(2 * args.head_dim + 8);
    const fixed_per_layer: u64 = if (args.is_tiered)
        @as(u64, @intCast(kv_nvme.block_tokens + args.topk)) * kv_b_tok
    else
        0;

    var fixed_mqa: u64 = 0;
    var var_mqa: u64 = 0;
    const tight_512k = args.is_tiered and args.max_seq <= 512_000 and args.used_vram_bytes >= 24 * 1024 * 1024 * 1024;
    for (0..n_slots) |si| {
        const layers: u64 = @intCast(args.n_mqa_main + (if (args.mtp_enabled and si < 8) @as(usize, 1) else 0));
        const s_idx: u32 = if (tight_512k)
            (if (si == 0) @min(args.max_seq, 131_072) else if (si < 4) @min(args.max_seq, 32_768) else if (si < 8) @min(args.max_seq, 16_384) else @min(args.max_seq, 8_192))
        else if (!args.is_tiered or few or si < 4)
            args.max_seq
        else if (si < 8)
            @min(args.max_seq, 32_768)
        else
            @min(args.max_seq, 8_192);
        const s_hot_raw: u32 = if (tight_512k)
            (if (si == 0) @min(args.hot_tokens, 65_536) else if (si < 4) @min(args.hot_tokens, 32_768) else if (si < 8) @min(args.hot_tokens, 16_384) else @min(args.hot_tokens, 8_192))
        else if (!args.is_tiered or few or si < 3)
            args.hot_tokens
        else if (si == 3)
            @min(args.hot_tokens, 65_536)
        else if (si < 8)
            @min(args.hot_tokens, 32_768)
        else
            @min(args.hot_tokens, 8_192);
        const s_hot: u32 = @min(s_idx, s_hot_raw);
        plan.slot_idx_tokens[si] = s_idx;
        plan.slot_hot_tokens[si] = s_hot;
        fixed_mqa += layers * fixed_per_layer;
        var_mqa += layers * (@as(u64, s_idx) * idx_b_tok + @as(u64, s_hot) * kv_b_tok);
    }
    plan.total_mqa_vram_bytes = fixed_mqa + var_mqa;
    if (!args.is_tiered or tight_512k) return plan;
    const total_est = args.used_vram_bytes + args.fixed_runtime_bytes + plan.total_mqa_vram_bytes;
    if (total_est <= args.card_budget_bytes or var_mqa == 0) return plan;

    const non_var = args.used_vram_bytes + args.fixed_runtime_bytes + fixed_mqa;
    const avail_var: u64 = args.card_budget_bytes -| non_var;
    const blk: u32 = @intCast(kv_nvme.block_tokens);
    const min_hot: u32 = @min(args.max_seq, 4096);
    const min_idx: u32 = @min(args.max_seq, 8192);

    var recomputed_var: u64 = 0;
    for (0..n_slots) |si| {
        const layers: u64 = @intCast(args.n_mqa_main + (if (args.mtp_enabled and si < 8) @as(usize, 1) else 0));
        const scaled_idx_raw: u64 = (@as(u64, plan.slot_idx_tokens[si]) * avail_var) / var_mqa;
        const scaled_hot_raw: u64 = (@as(u64, plan.slot_hot_tokens[si]) * avail_var) / var_mqa;
        const q_idx: u32 = @max(min_idx, @as(u32, @intCast(@min(scaled_idx_raw, args.max_seq))) & ~(blk - 1));
        const q_hot: u32 = @min(q_idx, @max(min_hot, @as(u32, @intCast(@min(scaled_hot_raw, args.max_seq))) & ~(blk - 1)));
        plan.slot_idx_tokens[si] = q_idx;
        plan.slot_hot_tokens[si] = q_hot;
        recomputed_var += layers * (@as(u64, q_idx) * idx_b_tok + @as(u64, q_hot) * kv_b_tok);
    }
    // Second pass for extreme slot counts (e.g. 16 slots at 1M): trim secondary slots so card stays within budget.
    var si_rev: usize = n_slots;
    while (recomputed_var > avail_var and si_rev > 1) {
        si_rev -= 1;
        const layers: u64 = @intCast(args.n_mqa_main + (if (args.mtp_enabled and si_rev < 8) @as(usize, 1) else 0));
        const old_b = layers * (@as(u64, plan.slot_idx_tokens[si_rev]) * idx_b_tok + @as(u64, plan.slot_hot_tokens[si_rev]) * kv_b_tok);
        const cap_t: u32 = @min(args.max_seq, 2048);
        plan.slot_idx_tokens[si_rev] = @min(plan.slot_idx_tokens[si_rev], cap_t);
        plan.slot_hot_tokens[si_rev] = @min(plan.slot_hot_tokens[si_rev], cap_t);
        const new_b = layers * (@as(u64, plan.slot_idx_tokens[si_rev]) * idx_b_tok + @as(u64, plan.slot_hot_tokens[si_rev]) * kv_b_tok);
        recomputed_var = recomputed_var - old_b + new_b;
    }
    plan.total_mqa_vram_bytes = fixed_mqa + recomputed_var;
    return plan;
}

/// GDP rollback snapshot count for slot `si`: slots 0..1 get `snap_slots`, 2..7 get batch depth+1 (min 4), 8..15 get 4.
pub fn slotSnapCount(pol: types.HipPolicy, si: usize, snap_slots: usize) usize {
    if (snap_slots == 0 or si >= 16) return 0;
    if (si < 2) return snap_slots;
    if (si < 8) {
        const bd: usize = @min(@as(usize, if (pol.mtp_batch_depth > 0) pol.mtp_batch_depth else pol.mtp_depth), 7);
        return @min(snap_slots, @max(@as(usize, 4), bd + 1));
    }
    return @min(snap_slots, 4);
}

/// Estimates non-MQA runtime VRAM per rank (GDP states/snaps + phase_arena + fixed runtime buffers).
pub fn estimateFixedRuntimeBytes(eng: anytype, rk: anytype, snap_slots: usize, s_bytes: usize, phase_b: usize) u64 {
    const n_gdp: usize = eng.cfg.countKind(.gdp);
    var gdp_tot: u64 = 0;
    for (0..rk.slots.len) |si| {
        const sl_snaps: usize = slotSnapCount(eng.policy, si, snap_slots);
        const mult: usize = 1 + sl_snaps;
        gdp_tot += @as(u64, n_gdp * mult) * @as(u64, s_bytes);
    }
    // Conservative fixed scratch/activation/logits/comm reserve (~700 MiB).
    const base_scratch: u64 = 700 * 1024 * 1024;
    return gdp_tot + @as(u64, phase_b) + base_scratch;
}

// --- Unit tests for EXL3 FP8 scaling math & 1,048,576 (1M) context VRAM/indexing bounds ---

fn clampFp8E4M3(v: f32) f32 {
    return @min(@max(v, -448.0), 448.0);
}

test "w18 EXL3 MUL24 signed weight range [-128,127] fits OCP FP8 E4M3 with zero clipping & zero bias" {
    const k_mul24_scale: f32 = 4.0 * 887.0 / 131072.0;
    for (0..256) |u| {
        const q_signed: f32 = @as(f32, @floatFromInt(u)) - 128.0;
        try std.testing.expect(q_signed >= -128.0 and q_signed <= 127.0);
        try std.testing.expectEqual(q_signed, clampFp8E4M3(q_signed));
        const w_true = q_signed * k_mul24_scale;
        try std.testing.expect(@abs(w_true) <= 3.5);
    }
    // Verify 0-bank-conflict BK=64 swizzle maps all 16 rows in a tile to distinct 8-byte bank pairs.
    for (0..8) |chunk| {
        var seen_bank_pair: [16]bool = @splat(false);
        for (0..16) |row| {
            const p = chunk ^ ((row >> 1) & 7);
            const bank_pair = ((row * 8 + p) * 2) % 32 / 2;
            try std.testing.expect(!seen_bank_pair[bank_pair]);
            seen_bank_pair[bank_pair] = true;
        }
    }
}

test "w18 1,048,576 (1M) context fits cleanly inside 31.86 GiB/card on NemoChonk-Nano-IQ8R-MXFP4" {
    const nano_weights: u64 = 26_340 * 1024 * 1024; // 26.34 GiB/card -> 5.52 GiB free
    const card_max: u64 = 31_860 * 1024 * 1024;
    const phase_1m: u64 = 480 * 1024 * 1024;
    const s_gdp_slot: u64 = 184 * 1024 * 1024;

    // 1 slot @ 1M: full 1,048,576 k_idx fits directly in VRAM!
    const p1 = planTieredSlotVram(.{
        .max_seq = 1_048_576, .num_slots = 1, .is_tiered = true, .hot_tokens = 131_072,
        .n_mqa_main = 8, .mtp_enabled = true, .head_dim = 256, .idx_dim = 128, .topk = 2048,
        .used_vram_bytes = nano_weights, .fixed_runtime_bytes = s_gdp_slot + phase_1m + 650 * 1024 * 1024,
    });
    try std.testing.expectEqual(@as(u32, 1_048_576), p1.slot_idx_tokens[0]);
    try std.testing.expect(nano_weights + s_gdp_slot + phase_1m + 650 * 1024 * 1024 + p1.total_mqa_vram_bytes < card_max);

    // 4 slots @ 1M: auto-scaled hot/idx windows fit well inside 31.86 GiB while all 4 slots support 1M logical seq.
    const fixed_4 = 4 * s_gdp_slot + phase_1m + 650 * 1024 * 1024;
    const p4 = planTieredSlotVram(.{
        .max_seq = 1_048_576, .num_slots = 4, .is_tiered = true, .hot_tokens = 131_072,
        .n_mqa_main = 8, .mtp_enabled = true, .head_dim = 256, .idx_dim = 128, .topk = 2048,
        .used_vram_bytes = nano_weights, .fixed_runtime_bytes = fixed_4,
    });
    try std.testing.expect(nano_weights + fixed_4 + p4.total_mqa_vram_bytes <= default_card_vram_budget_bytes);
    try std.testing.expect(nano_weights + fixed_4 + p4.total_mqa_vram_bytes + 1_300 * 1024 * 1024 <= card_max);
    for (0..4) |si| {
        try std.testing.expect(p4.slot_idx_tokens[si] >= 8192);
        try std.testing.expect(p4.slot_hot_tokens[si] >= 4096);
        try std.testing.expect(p4.slot_hot_tokens[si] <= p4.slot_idx_tokens[si]);
        try std.testing.expectEqual(@as(u32, 0), p4.slot_hot_tokens[si] % @as(u32, @intCast(kv_nvme.block_tokens)));
    }

    // 16 slots @ 1M: still strictly inside budget!
    const fixed_16 = 8 * s_gdp_slot + 8 * 21 * 1024 * 1024 + phase_1m + 650 * 1024 * 1024;
    const p16 = planTieredSlotVram(.{
        .max_seq = 1_048_576, .num_slots = 16, .is_tiered = true, .hot_tokens = 131_072,
        .n_mqa_main = 8, .mtp_enabled = true, .head_dim = 256, .idx_dim = 128, .topk = 2048,
        .used_vram_bytes = nano_weights, .fixed_runtime_bytes = fixed_16,
    });
    try std.testing.expect(nano_weights + fixed_16 + p16.total_mqa_vram_bytes <= default_card_vram_budget_bytes);

    // 512K default with ample VRAM remains completely untouched.
    const p512 = planTieredSlotVram(.{
        .max_seq = 512_000, .num_slots = 4, .is_tiered = true, .hot_tokens = 131_072,
        .n_mqa_main = 8, .mtp_enabled = true, .head_dim = 256, .idx_dim = 128, .topk = 2048,
        .used_vram_bytes = 18_000 * 1024 * 1024, .fixed_runtime_bytes = fixed_4,
    });
    for (0..4) |si| try std.testing.expectEqual(@as(u32, 512_000), p512.slot_idx_tokens[si]);
}

test "w37a slotSnapCount allocates deep B=8 d5..d7 snapshots without extra VRAM at d=3" {
    const p3: types.HipPolicy = .{ .mtp_depth = 3 };
    try std.testing.expectEqual(@as(usize, 8), slotSnapCount(p3, 0, 8));
    try std.testing.expectEqual(@as(usize, 8), slotSnapCount(p3, 1, 8));
    for (2..16) |si| try std.testing.expectEqual(@as(usize, 4), slotSnapCount(p3, si, 8));

    const p7: types.HipPolicy = .{ .mtp_depth = 7 };
    for (0..8) |si| try std.testing.expectEqual(@as(usize, 8), slotSnapCount(p7, si, 8));
    for (8..16) |si| try std.testing.expectEqual(@as(usize, 4), slotSnapCount(p7, si, 8));

    const p_dec: types.HipPolicy = .{ .mtp_depth = 7, .mtp_batch_depth = 5 };
    try std.testing.expectEqual(@as(usize, 8), slotSnapCount(p_dec, 0, 8));
    for (2..8) |si| try std.testing.expectEqual(@as(usize, 6), slotSnapCount(p_dec, si, 8));
    for (8..16) |si| try std.testing.expectEqual(@as(usize, 4), slotSnapCount(p_dec, si, 8));
    try std.testing.expectEqual(@as(usize, 0), slotSnapCount(p_dec, 16, 8));
}
