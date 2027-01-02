// Per-block exact BF16 + native OCP MXFP4 CUDA layer dispatch for NemoChonk (GDP, DSA, DenseFFN, MoE).
const std = @import("std");
const cuda = @import("cuda");
const config = @import("../config.zig");
const weights = @import("weights.zig");
const kernels = @import("kernels.zig");
const exl3_k = @import("kernels_exl3.zig");
const seq_ops = @import("kernels_seq.zig");
const State = @import("state.zig").State;
const round = @import("round.zig");
const Scratch = round.Scratch;
const tp_mod = @import("tp.zig");

const Config = config.Config;
const Kernels = kernels.Kernels;
const Stream = cuda.Stream;
const Ref = kernels.Ref;

pub const Ctx = struct {
    c: *const Config,
    m: *const weights.Model,
    k: *const Kernels,
    st: *const State,
    sc: *const Scratch,
    tp: tp_mod.TpGroup = .{},
    adaptive_topk: bool = false, // TENSORFOLD_NEMOCHONK_ADAPTIVE_TOPK: L8 folding on non-boundary blocks
    defer_moe_reduce: bool = false,
};

pub fn runGdp(x: Ctx, s: Stream, gdp_idx: u32, g: *const weights.Gdp) !void {
    const c = x.c;
    const k = x.k;
    const sc = x.sc;
    const H = c.hidden;
    const h_loc = x.m.localGdpHeads();
    const out_loc = x.m.localGdpOutDim();
    const stride = x.m.localGdpQkvgDbDim();

    switch (g.qkvg_fused) {
        .exl3 => |ew| {
            try exl3_k.Ops.dense(k, s, sc.ref("x_mixer"), ew, sc.ref("qkvg"), sc.exl3Refs(), sc.rows, H, stride);
            try k.denseMat(s, sc.ref("x_mixer"), g.db_bf16.?, sc.ref("qkvg").at(@as(usize, x.m.localGdpQkvgDim()) * 2), sc.ref("lbf11_tmp_a"), false, .{
                .K = H,
                .N = x.m.localGdpDecayBetaDim(),
                .rows = sc.rows,
                .x_stride = H,
                .y_stride = stride,
            });
        },
        else => try k.denseMat(s, sc.ref("x_mixer"), g.qkvg_fused, sc.ref("qkvg"), sc.ref("lbf11_tmp_a"), false, .{
            .K = H,
            .N = stride,
            .rows = sc.rows,
            .x_stride = H,
            .y_stride = stride,
        }),
    }

    const gw = kernels.GdpWeights{
        .conv_q = g.conv_q.ptr,
        .conv_k = g.conv_k.ptr,
        .conv_v = g.conv_v.ptr,
        .A_log = g.A_log.ptr,
        .dt_bias = g.dt_bias.ptr,
        .o_norm = g.o_norm.ptr,
    };
    const gst = x.st.gdpState(gdp_idx, sc.ref("gdp_chunk_scr").ptr);
    const ga = kernels.GdpArgs{ .log_rows = x.st.limits.log_rows, .eps = c.norm_eps, .h_num = h_loc };

    if (sc.gdp_chunk_ok and !sc.force_seq_gdp) {
        const ca = round.gdpChunkArgs(sc.rows, sc.gdp_chunk_slot, c.norm_eps, h_loc).args;
        try k.gdpChunkMma(s, sc.ref("qkvg"), sc.ref("gdp_chunk_scr"), sc.ref("gdp_u"), g.o_norm, sc.ref("gdp_y"), gst, gw, ca);
    } else if (sc.gdp_commit_nokept) {
        try k.gdpDec4Commit(s, sc.ref("qkvg"), sc.ref("gdp_u"), g.o_norm, sc.ref("gdp_y"), sc.ref("gseg"), gst, gw, ga);
    } else if (sc.rows <= 16) {
        try k.gdpDec(s, sc.ref("qkvg"), sc.ref("gdp_y"), sc.ref("gseg"), sc.nseg, gst, gw, ga);
    } else {
        try k.gdpRound(s, sc.ref("qkvg"), sc.ref("gdp_gb"), sc.ref("gdp_u"), g.o_norm, sc.ref("gdp_y"), sc.ref("gseg"), sc.nseg, sc.rows, gst, gw, ga);
    }

    switch (g.wo) {
        .exl3 => |ew| try exl3_k.Ops.dense(k, s, sc.ref("gdp_y"), ew, sc.ref("m_out"), sc.exl3Refs(), sc.rows, out_loc, H),
        else => try k.denseMat(s, sc.ref("gdp_y"), g.wo, sc.ref("m_out"), sc.ref("lbf11_tmp_a"), false, .{
            .K = out_loc,
            .N = H,
            .rows = sc.rows,
            .x_stride = out_loc,
            .y_stride = H,
        }),
    }
    try x.tp.allReduceBf16(k, s, sc.ref("m_out"), sc.ref("tp_recv"), sc.tp_recv_bytes, sc.rows * H);
}

pub fn runDsa(
    x: Ctx,
    s: Stream,
    d: *const weights.Dsa,
    kv_cache: cuda.DeviceBuffer,
    ix_cache: cuda.DeviceBuffer,
    mrows: Ref,
    rows: u32,
    max_pos: u32,
    use_sparse: bool,
) !void {
    const c = x.c;
    const k = x.k;
    const sc = x.sc;
    const H = c.hidden;
    const has_ix = (d.indexer != null);
    const n_heads_loc = x.m.localAttnHeads();
    const qkv_dim = x.m.localDsaQkvDim();
    const stride = if (has_ix) x.m.localDsaQkvIxDim() else qkv_dim;
    const q_dim = x.m.localDsaQDim();

    switch (d.qkv_fused) {
        .exl3 => |ew| {
            try exl3_k.Ops.dense(k, s, sc.ref("x_mixer"), ew, sc.ref("dsa_qkv"), sc.exl3Refs(), rows, H, stride);
            if (d.ix_wk_bf16) |ixw| {
                try k.denseMat(s, sc.ref("x_mixer"), ixw, sc.ref("dsa_qkv").at(@as(usize, qkv_dim) * 2), sc.ref("lbf11_tmp_a"), false, .{
                    .K = H,
                    .N = c.ix_dim,
                    .rows = rows,
                    .x_stride = H,
                    .y_stride = stride,
                });
            }
        },
        else => try k.denseMat(s, sc.ref("x_mixer"), d.qkv_fused, sc.ref("dsa_qkv"), sc.ref("lbf11_tmp_a"), false, .{
            .K = H,
            .N = stride,
            .rows = rows,
            .x_stride = H,
            .y_stride = stride,
        }),
    }

    const active_len = if (sc.graph_mode and sc.graph_sparse_len > 0) sc.graph_sparse_len else (max_pos + 1);
    const sparse_active = use_sparse and (if (sc.graph_mode) (sc.graph_sparse_len > c.dsa_topk) else (active_len > c.dsa_topk));
    const use_prefill_mma = (!sc.graph_mode and rows >= 17 and !sc.force_seq_gdp);
    // Fixed splits=16 for rows<=16 (row-invariant across batch/graph/max_pos); splits=1 if rows>32.
    const splits: u32 = if (use_prefill_mma or rows > 32) 1 else 16;

    const dsa_args = kernels.DsaArgs{
        .rows = rows,
        .slot_keys = x.st.limits.max_ctx,
        .topk = c.dsa_topk,
        .use_sparse = @intFromBool(sparse_active),
        .splits = splits,
        .qkv_stride = stride,
        .has_ix = @intFromBool(has_ix),
        .n_heads = n_heads_loc,
    };

    const ln_w = if (d.indexer) |*ix| ix.k_norm_w else sc.ref("dsa_qkv");
    const ln_b = if (d.indexer) |*ix| ix.k_norm_b else sc.ref("dsa_qkv");
    try k.dsaKvIxWrite(s, sc.ref("dsa_qkv"), Ref.fromBuf(kv_cache), ln_w, ln_b, Ref.fromBuf(ix_cache), mrows, dsa_args);

    if (d.indexer) |*ix| if (sparse_active) {
        try k.layerNorm(s, sc.ref("x_mixer"), ix.q_input_norm_w, ix.q_input_norm_b, sc.ref("ix_qn"), rows, .{
            .D = H,
            .x_stride = H,
            .y_stride = H,
            .eps = c.ix_norm_eps,
        });
        try k.denseMat(s, sc.ref("ix_qn"), ix.wq_b, sc.ref("ix_q"), sc.ref("lbf11_tmp_a"), false, .{
            .K = H,
            .N = c.ix_heads * c.ix_dim,
            .rows = rows,
            .x_stride = H,
            .y_stride = c.ix_heads * c.ix_dim,
        });
        try k.denseMat(s, sc.ref("x_mixer"), ix.weights_proj, sc.ref("ix_w"), sc.ref("lbf11_tmp_a"), false, .{
            .K = H,
            .N = c.ix_heads,
            .rows = rows,
            .x_stride = H,
            .y_stride = c.ix_heads,
        });
        const refs = seq_ops.IxRefs{
            .q_ix = sc.ref("ix_q"),
            .w_ix = sc.ref("ix_w"),
            .ix_cache = Ref.fromBuf(ix_cache),
            .mrows = mrows,
            .scores = sc.ref("ix_scores"),
            .topk_idx = sc.ref("topk_idx"),
            .topk_scr = sc.ref("ix_topk_scr"),
        };
        const mma = (sc.nseg == 1 and rows >= 17 and !sc.graph_mode);
        try seq_ops.Ops.dsaIxSelect(k, s, refs, active_len, rows, sc.ix_rows_max, mma, dsa_args);
    };

    if (use_prefill_mma) {
        try k.dsaMqaPrefillMma(s, sc.ref("dsa_qkv"), Ref.fromBuf(kv_cache), mrows, sc.ref("topk_idx"), sc.ref("dsa_y"), dsa_args);
    } else if (splits == 1) {
        try k.dsaMqaDirect(s, sc.ref("dsa_qkv"), Ref.fromBuf(kv_cache), mrows, sc.ref("topk_idx"), sc.ref("dsa_y"), dsa_args);
    } else {
        try k.dsaMqaAttend(s, sc.ref("dsa_qkv"), Ref.fromBuf(kv_cache), mrows, sc.ref("topk_idx"), sc.ref("dsa_partial"), dsa_args);
        try k.dsaMqaMerge(s, sc.ref("dsa_partial"), sc.ref("dsa_y"), dsa_args);
    }

    switch (d.wo) {
        .exl3 => |ew| try exl3_k.Ops.dense(k, s, sc.ref("dsa_y"), ew, sc.ref("m_out"), sc.exl3Refs(), rows, q_dim, H),
        else => try k.denseMat(s, sc.ref("dsa_y"), d.wo, sc.ref("m_out"), sc.ref("lbf11_tmp_a"), false, .{
            .K = q_dim,
            .N = H,
            .rows = rows,
            .x_stride = q_dim,
            .y_stride = H,
        }),
    }
    try x.tp.allReduceBf16(k, s, sc.ref("m_out"), sc.ref("tp_recv"), sc.tp_recv_bytes, rows * H);
}

pub fn runDenseFfn(x: Ctx, s: Stream, df: *const weights.DenseFfn, rows: u32) !void {
    const c = x.c;
    const k = x.k;
    const sc = x.sc;
    if (df.w1 == .exl3 or df.w2 == .exl3) {
        if (df.w1 != .exl3 or df.w2 != .exl3) return error.MixedExl3FfnPair;
        try exl3_k.Ops.denseFfn(k, s, sc.ref("x_ffn"), df.w1.exl3, df.w2.exl3, sc.ref("f_out"), sc.exl3Refs(), sc.ref("dense_act"), rows, c.clamp_scale);
        try x.tp.allReduceBf16(k, s, sc.ref("f_out"), sc.ref("tp_recv"), sc.tp_recv_bytes, rows * c.hidden);
        return;
    }
    const di_loc = x.m.localDenseInter();
    try k.denseMat(s, sc.ref("x_ffn"), df.w1, sc.ref("dense_act"), sc.ref("lbf11_tmp_a"), false, .{
        .K = c.hidden,
        .N = di_loc,
        .rows = rows,
        .x_stride = c.hidden,
        .y_stride = di_loc,
        .clamp_scale = c.clamp_scale,
    });
    try k.denseMat(s, sc.ref("dense_act"), df.w2, sc.ref("f_out"), sc.ref("lbf11_tmp_a"), false, .{
        .K = di_loc,
        .N = c.hidden,
        .rows = rows,
        .x_stride = di_loc,
        .y_stride = c.hidden,
    });
    try x.tp.allReduceBf16(k, s, sc.ref("f_out"), sc.ref("tp_recv"), sc.tp_recv_bytes, rows * c.hidden);
}

/// Finish EXL3 routed experts after EP reduction of FP32 `lat_sum`: RMSNorm -> BF16 `lat_norm` -> `up_proj`.
pub fn runMoeRoutedExl3Finish(x: Ctx, s: Stream, m: *const weights.Moe, rows: u32) !void {
    const c = x.c;
    const k = x.k;
    const sc = x.sc;
    const H = c.hidden;
    const L = c.latent;
    const ef = k.exl3Funcs() orelse return error.Exl3KernelsNotLoaded;
    try exl3_k.Ops.rmsNormF32ToBf16(ef, s, sc.ref("lat_sum"), m.expert_norm, sc.ref("lat_norm"), rows, L, 0, L, c.norm_eps);
    try k.denseMat(s, sc.ref("lat_norm"), m.up_proj, sc.ref("f_out"), sc.ref("lbf11_tmp_b"), false, .{
        .K = L,
        .N = H,
        .rows = rows,
        .x_stride = L,
        .y_stride = H,
    });
}

/// Local EP-sharded EXL3 routed experts into FP32 `lat_sum[rows, L]` without collective reduction.
pub fn runMoeRoutedExl3Local(x: Ctx, s: Stream, m: *const weights.Moe, rows: u32, bi: ?u32) !void {
    var local = x;
    local.defer_moe_reduce = true;
    try runMoeRouted(local, s, m, rows, bi);
}

/// Compute the local TP shard of the shared expert into `s_out[rows, H]` without collective reduction.
pub fn runMoeSharedLocal(x: Ctx, s: Stream, m: *const weights.Moe, rows: u32) !void {
    var local = x;
    local.defer_moe_reduce = true;
    try runMoeShared(local, s, m, rows);
}

pub fn runMoeRouted(x: Ctx, s: Stream, m: *const weights.Moe, rows: u32, bi: ?u32) !void {
    const c = x.c;
    const k = x.k;
    const sc = x.sc;
    const H = c.hidden;
    const L = c.latent;
    const I = c.moe_inter;

    try k.gateDown(s, sc.ref("x_shortcut"), m.gate_down_fused, sc.ref("rlogits"), sc.ref("lat_in"), sc.ref("lbf11_tmp_b"), .{
        .K = H,
        .N_gate = c.experts,
        .N_down = L,
        .rows = rows,
    });

    try k.routeTopk(s, sc.ref("rlogits"), m.router_biases, sc.ref("tids"), sc.ref("tw"), rows, .{
        .experts = c.experts,
        .topk = c.topk,
        .routed_scale = c.routed_scale,
    });

    // L8 adaptive top-k (TENSORFOLD_NEMOCHONK_ADAPTIVE_TOPK): the boundary blocks keep every expert.
    if (bi) |li| if (x.adaptive_topk and adaptiveLayer(li, c.num_blocks)) {
        try k.routeTopkAdaptive(s, sc.ref("tids"), sc.ref("tw"), rows, .{ .topk = @intCast(c.topk), .min_keep = adaptive_min_keep, .cover = adaptive_cover });
    };

    if (m.exl3_moe) |*em| {
        try exl3_k.Ops.routedMoeLocal(k, s, sc.ref("lat_in"), sc.ref("tids"), sc.ref("tw"), em, sc.exl3MoeRefs(), rows, L, c.experts, c.topk, c.clamp_scale);
        if (x.defer_moe_reduce) return;
        try x.tp.allReduceF32(k, s, sc.ref("lat_sum"), sc.ref("tp_recv"), sc.tp_recv_bytes, rows * L);
        try runMoeRoutedExl3Finish(x, s, m, rows);
        return;
    } else if (rows == 1) {
        const up_args = kernels.XpArgs{ .K = L, .N = I, .topk = c.topk, .rows = 1, .clamp_scale = c.clamp_scale };
        const dn_args = kernels.XpArgs{ .K = I, .N = L, .topk = c.topk, .rows = 1, .clamp_scale = 0.0 };
        const tbl = Ref.fromBuf(m.table.?);
        try k.xpW1R1(s, sc.ref("lat_in"), tbl, sc.ref("tids"), sc.ref("xp_act"), up_args);
        try k.xpW2R1(s, sc.ref("xp_act"), tbl, sc.ref("tids"), sc.ref("xp_out"), dn_args);
        try k.xpCombineNormR1(s, sc.ref("xp_out"), sc.ref("tw"), m.expert_norm, sc.ref("lat_norm"), dn_args);
    } else {
        const pairs = rows * c.topk;
        const up_args = kernels.XpArgs{ .K = L, .N = I, .topk = c.topk, .rows = rows, .clamp_scale = c.clamp_scale };
        const dn_args = kernels.XpArgs{ .K = I, .N = L, .topk = c.topk, .rows = rows, .clamp_scale = 0.0 };
        const tbl = Ref.fromBuf(m.table.?);

        if (sc.force_rp4_moe or rows <= 16) {
            try k.routePlan(s, sc.ref("tids"), sc.ref("slots"), sc.ref("nslots"), sc.ref("pairs"), sc.ref("where"), sc.ref("xp_tiles"), .{
                .pairs = pairs,
                .experts = c.experts,
                .I = I,
                .L = L,
            });
            const max_slots = @min(c.experts, pairs);
            try k.xpW1Rp4(s, sc.ref("lat_in"), tbl, sc.ref("slots"), sc.ref("nslots"), sc.ref("pairs"), sc.ref("xp_act"), max_slots, up_args, false);
            try k.xpW2Rp4(s, sc.ref("xp_act"), tbl, sc.ref("slots"), sc.ref("nslots"), sc.ref("pairs"), sc.ref("xp_out"), max_slots, dn_args, false);
        } else {
            const stride_bytes = @as(usize, sc.tiles_stride) * 16;
            try k.routePlanBuckets(s, sc.ref("tids"), sc.ref("slots"), sc.ref("nslots"), sc.ref("pairs"), sc.ref("where"), sc.ref("xp_tiles"), .{
                .pairs = pairs,
                .experts = c.experts,
                .I = I,
                .L = L,
                .b_stride = sc.tiles_stride,
                .verify_mode = 0,
            });
            // Gather contiguous X_sorted into xp_out (0 extra VRAM; overwritten by W2 after W1 reads it).
            try k.xpGatherX(s, sc.ref("lat_in"), sc.ref("pairs"), sc.ref("xp_out"), up_args);
            const max_t = bucketMaxTiles(c.experts, pairs, sc.tiles_stride);
            inline for (0..3) |b| {
                const tb = sc.ref("xp_tiles").at(b * stride_bytes);
                try k.xpW1MmaBucket(s, b, sc.ref("xp_out"), tbl, tb, sc.ref("nslots"), null, sc.ref("xp_act"), max_t[b], up_args);
            }
            inline for (0..3) |b| {
                const tb = sc.ref("xp_tiles").at(b * stride_bytes);
                try k.xpW2MmaBucket(s, b, sc.ref("xp_act"), tbl, tb, sc.ref("nslots"), sc.ref("xp_out"), max_t[b], dn_args);
            }
        }

        try k.xpCombineNorm(s, sc.ref("xp_out"), sc.ref("where"), sc.ref("tw"), m.expert_norm, sc.ref("lat_norm"), dn_args);
    }

    try k.denseMat(s, sc.ref("lat_norm"), m.up_proj, sc.ref("f_out"), sc.ref("lbf11_tmp_b"), false, .{
        .K = L,
        .N = H,
        .rows = rows,
        .x_stride = L,
        .y_stride = H,
    });
}

/// Launch bound (grid.y) per bucket of the MXFP4 prefill expert tiles that nc_route_plan_buckets allocates.
pub fn bucketMaxTiles(experts: u32, pairs: u32, tiles_stride: u32) [3]u32 {
    // Bucket 2 holds ceil(n / 64) tiles per expert with n >= 33 pairs; ceil(n / 64) <= 2n / 65 for every such n.
    const b2: u32 = @intCast(@as(u64, pairs) * 2 / 65);
    return .{ @min(experts, pairs), @min(experts, pairs / 17), @min(tiles_stride, b2) };
}

/// 0x666c6f's L8 bounds: at least this many picks, then the fewest covering this share; edge blocks route full.
pub const adaptive_min_keep: u32 = 6;
pub const adaptive_cover: f32 = 0.9;

pub fn adaptiveLayer(bi: u32, num_blocks: u32) bool {
    return bi >= 2 and bi + 1 < num_blocks;
}

pub fn runMoeShared(x: Ctx, s: Stream, m: *const weights.Moe, rows: u32) !void {
    const c = x.c;
    const k = x.k;
    const sc = x.sc;
    const H = c.hidden;
    if (m.shared_w1 == .exl3 or m.shared_w2 == .exl3) {
        if (m.shared_w1 != .exl3 or m.shared_w2 != .exl3) return error.MixedExl3FfnPair;
        try exl3_k.Ops.denseFfn(k, s, sc.ref("x_ffn"), m.shared_w1.exl3, m.shared_w2.exl3, sc.ref("s_out"), sc.exl3Refs(), sc.ref("sh_act"), rows, c.clamp_scale);
        if (!x.defer_moe_reduce) {
            try x.tp.allReduceBf16(k, s, sc.ref("s_out"), sc.ref("tp_recv"), sc.tp_recv_bytes, rows * H);
        }
        return;
    }
    const I_loc = x.m.localSharedInter();
    try k.denseMat(s, sc.ref("x_ffn"), m.shared_w1, sc.ref("sh_act"), sc.ref("lbf11_tmp_a"), false, .{
        .K = H,
        .N = I_loc,
        .rows = rows,
        .x_stride = H,
        .y_stride = I_loc,
        .clamp_scale = c.clamp_scale,
    });
    try k.denseMat(s, sc.ref("sh_act"), m.shared_w2, sc.ref("s_out"), sc.ref("lbf11_tmp_a"), false, .{
        .K = I_loc,
        .N = H,
        .rows = rows,
        .x_stride = I_loc,
        .y_stride = H,
    });
    if (!x.defer_moe_reduce) {
        try x.tp.allReduceBf16(k, s, sc.ref("s_out"), sc.ref("tp_recv"), sc.tp_recv_bytes, rows * H);
    }
}

pub fn runMoe(x: Ctx, s: Stream, m: *const weights.Moe, rows: u32, bi: ?u32) !void {
    if (m.exl3_moe != null and x.tp.active()) {
        // Fuse shared-expert BF16 TP sum + routed-expert FP32 EP sum into one collective op.
        var local = x;
        local.defer_moe_reduce = true;
        try runMoeRouted(local, s, m, rows, bi);
        try runMoeShared(local, s, m, rows);
        try x.tp.allReducePairedBf16F32(
            x.k,
            s,
            x.sc.ref("s_out"),
            rows * x.c.hidden,
            x.sc.ref("lat_sum"),
            rows * x.c.latent,
            x.sc.ref("tp_send"),
            x.sc.tp_send_bytes,
            x.sc.ref("tp_recv"),
            x.sc.tp_recv_bytes,
        );
        try runMoeRoutedExl3Finish(x, s, m, rows);
        return;
    }
    try runMoeRouted(x, s, m, rows, bi);
    try runMoeShared(x, s, m, rows);
}
