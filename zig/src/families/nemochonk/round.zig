//! Per-round scratch buffers for NemoChonk forward, Chunkwise NAX GDP, Grouped NAX MoE, & fused 3-token MTP.
const std = @import("std");
const mtl = @import("metal");
const Config = @import("config.zig").Config;
const kernels = @import("kernels.zig");
const State = @import("state.zig").State;

pub const Segment = struct {
    slot: u32,
    rows: u32,
    commit: bool,
};

fn align256(n: u64) u64 {
    return (n + 255) & ~@as(u64, 255);
}

pub fn gdpChunkArgs(rows: u32, slot: u32, eps: f32, h_num: u32, decay_lb: f32) struct { args: kernels.GdpChunkArgs, total_bytes: u64 } {
    const nc: u64 = (rows + 20) / 21;
    const h: u64 = h_num;
    const dk: u64 = 128;
    const dv: u64 = 64;
    var off: u64 = 0;
    const off_q = off;
    off = align256(off + h * (nc * 32) * dk * 2);
    const off_k = off;
    off = align256(off + h * (nc * 64) * dk * 2);
    const off_v = off;
    off = align256(off + h * (nc * 64) * dv * 2);
    const off_w = off;
    off = align256(off + h * (nc * 64) * dk * 2);
    const off_u = off;
    off = align256(off + h * (nc * 64) * dv * 2);
    const off_kdt = off;
    off = align256(off + h * nc * dk * 64 * 2);
    const off_m = off;
    off = align256(off + h * nc * 32 * 64 * 2);
    const off_lg = off;
    off = align256(off + h * (nc * 64) * 4);
    const off_bt = off;
    off = align256(off + h * (nc * 64) * 4);
    const off_gend = off;
    off = align256(off + h * nc * 4);
    return .{
        .args = .{
            .rows = rows,
            .nc = @intCast(nc),
            .slot = slot,
            .eps = eps,
            .h_num = h_num,
            .decay_lower_bound = decay_lb,
            .off_q = off_q,
            .off_k = off_k,
            .off_v = off_v,
            .off_w = off_w,
            .off_u = off_u,
            .off_kdt = off_kdt,
            .off_m = off_m,
            .off_lg = off_lg,
            .off_bt = off_bt,
            .off_gend = off_gend,
        },
        .total_bytes = off,
    };
}

pub const Scratch = struct {
    rows_max: u32,
    max_ctx: u32,
    ix_scores_floats: usize,
    rows: u32 = 0,
    nseg: u32 = 0,
    max_pos: u32 = 0,
    gdp_chunk_ok: bool = false,
    gdp_commit_nokept: bool = false,
    gdp_chunk_slot: u32 = 0,
    // Chunked GDP is not chunk-invariant; use the sequential recurrence.
    force_seq_gdp: bool = false,
    force_rp4_moe: bool = false,
    force_scalar_dsa: bool = false,
    is_tree: bool = false,
    tree_slot: u32 = 0,
    tree_prefix_len: u32 = 0,

    ids: mtl.Buffer, // [R] u32
    gseg: mtl.Buffer, // [R] GdpSeg
    mrows: mtl.Buffer, // [R] DsaRow

    // Wide residual 3 streams [R, 3, H] bf16 + normalized inputs + updates
    streams: mtl.Buffer,
    x_mixer: mtl.Buffer,
    x_shortcut: mtl.Buffer,
    x_ffn: mtl.Buffer,
    m_out: mtl.Buffer,
    f_out: mtl.Buffer,
    s_out: mtl.Buffer,
    h_final: mtl.Buffer,
    x_mixer_aux: mtl.Buffer,
    x_shortcut_aux: mtl.Buffer,
    x_ffn_aux: mtl.Buffer,
    h_final_aux: mtl.Buffer,

    // GDP scratch (q|k|v|g|decay|beta fused in qkvg!)
    qkvg: mtl.Buffer, // [R, 18528] bf16
    gdp_gb: mtl.Buffer, // [R, 24, 4] f32 (fallback only)
    gdp_u: mtl.Buffer, // [R, 1536] f32
    gdp_y: mtl.Buffer, // [R, 1536] bf16
    gdp_head_ss: mtl.Buffer, // [R, 24, 8] f32
    gdp_chunk_scr: mtl.Buffer, // Chunkwise NAX WY workspace

    // DSA scratch (q|k|v|ix_k fused in dsa_qkv!)
    dsa_qkv: mtl.Buffer, // [R, 4736] bf16
    dsa_y: mtl.Buffer, // [R, 4096] bf16
    ix_qn: mtl.Buffer, // [R, 3072] bf16
    ix_q: mtl.Buffer, // [R, 512] bf16
    ix_w: mtl.Buffer, // [R, 4] bf16
    ix_scores: mtl.Buffer, // [ix_rows_max, max_ctx] f32
    dsa_topk_hist: mtl.Buffer, // [R, 256] u32
    dsa_topk_state: mtl.Buffer, // [R, 5, 2] u32 (disjoint per-pass slots)
    dsa_topk_blk_cnt: mtl.Buffer, // [R, 80, 2] u32
    topk_idx: mtl.Buffer, // [R, 2048] u32
    dsa_partial: mtl.Buffer, // [min(R, 64), 16, 16, 258] f32

    // Dense FFN scratch
    dense_act: mtl.Buffer, // [R, 12288] bf16

    // MoE scratch
    rlogits: mtl.Buffer, // [R, 512] f32
    tids: mtl.Buffer, // [R * topk] u32
    tw: mtl.Buffer, // [R * topk] f32
    slots: mtl.Buffer, // [512 * 3] u32
    nslots: mtl.Buffer, // [4] u32
    pairs: mtl.Buffer, // [R * topk] u32
    where: mtl.Buffer, // [R * topk] u32
    xp_tiles: mtl.Buffer, // [(experts + P/32 + 16), 4] u32
    xp_ind: mtl.Buffer, // [16] u32 (4 indirect dispatch args)
    bucket_stride: u32,
    xp_x_sorted: mtl.Buffer, // [R * topk, 768] bf16 gathered X for P4 NAX
    xp_tiles_b: mtl.Buffer, // [7 * bucket_stride] uint4 P4 bucket tiles
    xp_ind_p4: mtl.Buffer, // [56] u32 (14 indirect dispatch args)
    lbf11_xp: mtl.Buffer,
    lbf11_unpack: mtl.Buffer,
    short_vals: mtl.Buffer, // [4 * 1024] float4
    short_ids: mtl.Buffer, // [4 * 1024] uint4
    short_lse: mtl.Buffer, // [4 * 1024] float2
    short_out_ids: mtl.Buffer, // [4] uint4 (Shared)
    short_out_probs: mtl.Buffer, // [4] float4 (Shared)
    lat_in: mtl.Buffer, // [R, 768] bf16
    xp_act: mtl.Buffer, // [R * topk, 4096] bf16
    xp_out: mtl.Buffer, // [R * topk, 768] bf16
    lat_norm: mtl.Buffer, // [R, 768] bf16
    sh_act: mtl.Buffer, // [R, 4096] bf16

    // MTP scratch
    mtp_sync_ids: mtl.Buffer, // [R] u32
    mtp_e: mtl.Buffer, // [R, H] bf16
    mtp_en: mtl.Buffer, // [R, H] bf16
    mtp_hn: mtl.Buffer, // [R, H] bf16
    mtp_cat: mtl.Buffer, // [R, 2*H] bf16
    mtp_res: mtl.Buffer, // [R, H] bf16
    mtp_h_out: mtl.Buffer, // [R, H] bf16
    mtp_h_b: mtl.Buffer, // [H] bf16
    mtp_mrows: mtl.Buffer, // [R + 8] DsaRow

    // Logits, grammar masks & greedy argmax
    logits_rows_max: u32,
    logits: mtl.Buffer, // [logits_rows_max, 262144] f32
    grammar_bits: mtl.Buffer, // [logits_rows_max, ceil(vocab/32)] u32
    argmax_part: mtl.Buffer, // [logits_rows, 128] uint2
    tokens: mtl.Buffer, // [R] u32

    // Speculative tree verification & batched MTP tree drafting buffers
    tree_parents: mtl.Buffer, // [16] i32 (Shared)
    tree_anc_mask: mtl.Buffer, // [16] u64 (Shared)
    tree_accept_ids: mtl.Buffer, // [16] u32 (Shared)
    tree_ix_mrows: mtl.Buffer, // [16] DsaRow (Shared)
    tree_t_qk: mtl.Buffer, // [16, 24, 4, 32] float4 (Private)
    tree_t_v: mtl.Buffer, // [16, 24, 3, 64] bf16 (Private)
    tree_t_gb: mtl.Buffer, // [16, 24] float4 (Private)
    mtp_tree_h: mtl.Buffer, // [16, H] bf16 (Private)
    mtp_tree_qkv: mtl.Buffer, // [16, 4736] bf16 (Private)
    mtp_tree_h_in: mtl.Buffer, // [4, H] bf16 (Private)
    mtp_tree_h_idx: mtl.Buffer, // [64] u32 (Shared)
    mtp_tree_anc: mtl.Buffer,
    mtp_tree_state: mtl.Buffer, // [16] u64 (Shared)
    mtp_draft_ids: mtl.Buffer, // [16] u32 (Shared)
    mtp_held_gpu: mtl.Buffer, // [16] u32 (Shared)
    mtp_alt_ids: mtl.Buffer, // [16, 4] u32 (Shared)
    mtp_alt_probs: mtl.Buffer, // [16, 4] f32 (Shared)
    exl3_x_rot: mtl.Buffer,
    exl3_sums: mtl.Buffer,
    exl3_deq_w: mtl.Buffer,
    exl3_xp_x_rot: mtl.Buffer,
    exl3_xp_sums: mtl.Buffer,
    exl3_buckets: mtl.Buffer,
    exl3_bpairs: mtl.Buffer,
    exl3_bcount: mtl.Buffer,
    exl3_ind: mtl.Buffer,
    fq2_x_f32: mtl.Buffer,
    fq2_x_rot: mtl.Buffer,
    fq2_partial: mtl.Buffer,
    fq2_tmp_y: mtl.Buffer,
    fq2_moe_act_rot: mtl.Buffer,
    fq2_dummy: mtl.Buffer,
    fq2e_x_fb: mtl.Buffer,
    fq2e_xs: mtl.Buffer,
    fq2e_xi: mtl.Buffer,
    fq2e_xlo: mtl.Buffer,
    fq2e_xmid: mtl.Buffer,
    fq2e_xhi: mtl.Buffer,
    fq2e_meta: mtl.Buffer,
    fq2e_partial: mtl.Buffer,
    fq2e_tmp_gu: mtl.Buffer,
    fq2e_boff: mtl.Buffer,
    fq2e_bcnt: mtl.Buffer,
    fq2e_rids: mtl.Buffer,
    fq2e_cur: mtl.Buffer,
    fq2e_y_raw: mtl.Buffer,
    fq2e_y_i64: mtl.Buffer,
    fq2e_peel_list: mtl.Buffer,
    fq2e_peel_rows: mtl.Buffer,
    fq2e_peel_meta: mtl.Buffer,
    fq2e_ind: mtl.Buffer,
    fq2e_aux: mtl.Buffer,

    pub fn init(device: mtl.Device, c: *const Config, rows_max: u32, max_ctx: u32) !Scratch {
        return initEx(device, c, rows_max, max_ctx, false);
    }

    pub fn exl3DenseBytes(c: *const Config, rows_max: u32) struct { x_rot: usize, sums: usize, deq_w: usize } {
        const R: usize = rows_max;
        const H: usize = c.hidden;
        const max_inter: usize = @max(@as(usize, c.dense_inter), @as(usize, c.moe_inter));
        const max_in: usize = @max(H, @max(max_inter, @max(@as(usize, c.gdpOutDim()), @as(usize, c.dsaOutDim()))));
        const max_out: usize = @max(H, @max(max_inter, @max(@as(usize, c.gdpQkvgDim()), @as(usize, c.dsaQkvDim()))));
        const max_deq_n: usize = @max(max_inter, @max(@as(usize, c.gdpQkvgDim()), @as(usize, c.dsaQkvDim())));
        return .{
            .x_rot = R * max_in * 2,
            .sums = @max(@as(usize, 128) * max_out * 4, R * max_inter * 2),
            .deq_w = max_deq_n * H * 2,
        };
    }

    fn allocPrefix(comptime BufferT: type, device: anytype, opts: anytype, sizes: []const usize, out: []BufferT) !void {
        var done: usize = 0;
        errdefer for (out[0..done]) |buf| buf.deinit();
        for (sizes, 0..) |sz, i| {
            out[i] = try device.buffer(@max(sz, 16), opts);
            done += 1;
        }
    }

    pub fn allocAll(comptime BufferT: type, device: anytype, c: *const Config, rows_max: u32, max_ctx: u32, has_exl3: bool, sink: anytype) !void {
        return allocAllFq2(BufferT, device, c, rows_max, max_ctx, has_exl3, false, sink);
    }

    pub fn allocAllFq2(comptime BufferT: type, device: anytype, c: *const Config, rows_max: u32, max_ctx: u32, has_exl3: bool, has_fitq2: bool, sink: anytype) !void {
        const R: usize = rows_max;
        const H: usize = c.hidden;
        const P: usize = R * c.topk;
        const b_stride: u32 = @intCast(c.experts + P / 128 + 32);
        const logits_rows: u32 = @min(rows_max, 32);
        const stride_max: usize = (@as(usize, max_ctx) + 15) & ~@as(usize, 15);
        const ix_floats: usize = @max(@as(usize, 32) * 1024 * 1024, @as(usize, 16) * stride_max);
        const partial_rows: usize = @min(R, 64);
        const chunk_bytes: usize = if (rows_max >= 32) @intCast(gdpChunkArgs(rows_max, 0, c.norm_eps, c.gdp_heads, c.gdp_decay_lower_bound).total_bytes) else 16;
        const tiles_max: usize = c.experts + P / 32 + 32;
        const shared_opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        const priv_opts = mtl.ResourceOptions.private | mtl.ResourceOptions.untracked;
        const exl3_dense = exl3DenseBytes(c, rows_max);

        const shared_specs = .{
            .{ "fq2e_ind", 512 },
            .{ "ids", R * 4 },
            .{ "gseg", R * @sizeOf(kernels.GdpSeg) },
            .{ "mrows", R * @sizeOf(kernels.DsaRow) },
            .{ "streams", R * 3 * H * 2 },
            .{ "h_final", R * H * 2 },
            .{ "mtp_sync_ids", R * 4 },
            .{ "mtp_h_out", R * H * 2 },
            .{ "mtp_mrows", (R + 8) * @sizeOf(kernels.DsaRow) },
            .{ "logits", @as(usize, logits_rows) * c.vocab * 4 },
            .{ "grammar_bits", @as(usize, logits_rows) * ((@as(usize, c.vocab) + 31) / 32) * 4 },
            .{ "argmax_part", @max(@as(usize, logits_rows), 16) * 8192 * 8 },
            .{ "short_out_ids", 256 },
            .{ "short_out_probs", 256 },
            .{ "tokens", R * 4 },
            .{ "tree_parents", 16 * 4 },
            .{ "tree_anc_mask", 16 * 8 },
            .{ "tree_accept_ids", 16 * 4 },
            .{ "tree_ix_mrows", 32 * @sizeOf(kernels.DsaRow) },
            .{ "mtp_tree_h_idx", 64 * 4 },
            .{ "mtp_tree_anc", 48 * 8 },
            .{ "mtp_tree_state", 8192 },
            .{ "mtp_draft_ids", 16 * 4 },
            .{ "mtp_held_gpu", 16 * 4 },
            .{ "mtp_alt_ids", 16 * 16 },
            .{ "mtp_alt_probs", 16 * 16 },
        };
        const priv_specs = .{
            .{ "x_mixer", R * H * 2 },
            .{ "x_shortcut", R * H * 2 },
            .{ "x_ffn", R * H * 2 },
            .{ "m_out", R * H * 2 },
            .{ "f_out", R * H * 2 },
            .{ "s_out", R * H * 2 },
            .{ "qkvg", R * c.gdpQkvgDbDim() * 2 },
            .{ "gdp_gb", R * c.gdp_heads * 4 * 4 },
            .{ "gdp_u", R * c.gdpOutDim() * 4 },
            .{ "gdp_y", R * c.gdpOutDim() * 2 },
            .{ "gdp_head_ss", R * c.gdp_heads * 8 * 4 },
            .{ "gdp_chunk_scr", chunk_bytes },
            .{ "dsa_qkv", R * c.dsaQkvIxDim() * 2 },
            .{ "dsa_y", R * c.dsaOutDim() * 2 },
            .{ "ix_qn", R * H * 2 },
            .{ "ix_q", R * c.ix_heads * c.ix_dim * 2 },
            .{ "ix_w", R * c.ix_heads * 2 },
            .{ "ix_scores", ix_floats * 4 },
            .{ "dsa_topk_hist", R * 256 * 4 },
            .{ "dsa_topk_state", R * @import("kernels_dsa.zig").topk_state_words_per_row * 4 },
            .{ "dsa_topk_blk_cnt", R * @as(usize, @import("kernels_dsa.zig").max_topk_parts) * 8 },
            .{ "topk_idx", R * c.dsa_topk * 4 },
            .{ "dsa_partial", partial_rows * c.attn_heads * 16 * (c.head_dim + 2) * 4 },
            .{ "dense_act", R * c.dense_inter * 2 },
            .{ "rlogits", R * c.experts * 4 },
            .{ "tids", P * 4 },
            .{ "tw", P * 4 },
            .{ "slots", c.experts * 3 * 4 },
            .{ "nslots", 16 },
            .{ "pairs", P * 4 },
            .{ "where", P * 4 },
            .{ "xp_tiles", tiles_max * 16 },
            .{ "xp_ind", 64 },
            .{ "xp_x_sorted", P * c.latent * 2 },
            .{ "xp_tiles_b", 9 * @as(usize, b_stride) * 16 },
            .{ "xp_ind_p4", 72 * 4 },
            .{ "lbf11_xp", 16 * @max(@as(usize, c.dense_inter), @max(H, @max(@as(usize, c.moe_inter), @as(usize, c.dsaOutDim())))) * 2 },
            .{ "lbf11_unpack", if (c.hidden >= 4096 and rows_max >= 17) @as(usize, c.gdpQkvgDbDim()) * H * 2 else 16 },
            .{ "x_mixer_aux", 16 * H * 4 },
            .{ "x_shortcut_aux", 16 * H * 4 },
            .{ "x_ffn_aux", 16 * H * 4 },
            .{ "h_final_aux", 16 * H * 4 },
            .{ "short_vals", 6 * 1024 * 24 },
            .{ "short_ids", 6 * 1024 * 24 },
            .{ "short_lse", 6 * 1024 * 8 },
            .{ "lat_in", R * c.latent * 2 },
            .{ "xp_act", P * c.moe_inter * 2 },
            .{ "xp_out", P * c.latent * 2 },
            .{ "lat_norm", R * c.latent * 2 },
            .{ "sh_act", R * c.moe_inter * 2 },
            .{ "mtp_e", R * H * 2 },
            .{ "mtp_en", R * H * 2 },
            .{ "mtp_hn", R * H * 2 },
            .{ "mtp_cat", R * 2 * H * 2 },
            .{ "mtp_res", R * H * 2 },
            .{ "mtp_h_b", H * 2 },
            .{ "tree_t_qk", 16 * @as(usize, c.gdp_heads) * 4 * 32 * 16 },
            .{ "tree_t_v", 16 * @as(usize, c.gdp_heads) * 3 * 64 * 2 },
            .{ "tree_t_gb", 16 * @as(usize, c.gdp_heads) * 16 },
            .{ "mtp_tree_h", 48 * H * 2 },
            .{ "mtp_tree_qkv", 48 * c.dsaQkvIxDim() * 2 },
            .{ "mtp_tree_h_in", 4 * H * 2 },
            .{ "exl3_x_rot", if (has_exl3) exl3_dense.x_rot else 16 },
            .{ "exl3_sums", if (has_exl3) exl3_dense.sums else 16 },
            .{ "exl3_deq_w", if (has_exl3) exl3_dense.deq_w else 16 },
            .{ "exl3_xp_x_rot", if (has_exl3) R * c.latent * 2 else 16 },
            .{ "exl3_xp_sums", if (has_exl3) @max(@as(usize, 32) * c.topk * @max(@as(usize, c.latent), @as(usize, c.moe_inter)) * 4, P * c.latent * 2) else 16 },
            .{ "exl3_buckets", if (has_exl3) (@as(usize, c.experts) + P / 8 + 64) * 16 else 16 },
            .{ "exl3_bpairs", if (has_exl3) P * 4 else 16 },
            .{ "exl3_bcount", 16 },
            .{ "exl3_ind", 64 },
            .{ "fq2_x_f32", if (has_fitq2) @as(usize, 4) * @max(@as(usize, c.hidden), @max(@as(usize, c.dense_inter), @max(@as(usize, c.moe_inter), @as(usize, c.dsaOutDim())))) * 4 else 16 },
            .{ "fq2_x_rot", if (has_fitq2) @as(usize, 4) * @max(@as(usize, c.hidden), @max(@as(usize, c.dense_inter), @max(@as(usize, c.moe_inter), @as(usize, c.dsaOutDim())))) * 4 else 16 },
            .{ "fq2_partial", if (has_fitq2) @max(@as(usize, 4) * 4 * c.vocab * 4, @as(usize, 4) * c.topk * 24 * c.latent * 4) else 16 },
            .{ "fq2_tmp_y", if (has_fitq2) @max(@as(usize, 4) * @max(@as(usize, c.dense_inter), @as(usize, c.moe_inter)) * 4, @as(usize, 4) * c.topk * c.moe_inter * 4) else 16 },
            .{ "fq2_moe_act_rot", if (has_fitq2) @as(usize, 4) * c.topk * c.moe_inter * 4 else 16 },
            .{ "fq2_dummy", 256 },
            .{ "fq2e_x_fb", if (has_fitq2) @import("layer_fitq2.zig").fq2eBuf(c, 2048) * 4 else 16 },
            .{ "fq2e_xs", if (has_fitq2) @import("layer_fitq2.zig").fq2eBuf(c, 2048) * 5 else 16 },
            .{ "fq2e_xi", if (has_fitq2) @as(usize, 4) * c.topk * @import("layer_fitq2.zig").fq2eDecK(c) * 4 else 16 },
            .{ "fq2e_xlo", if (has_fitq2) @as(usize, 4) * c.topk * @import("layer_fitq2.zig").fq2eDecK(c) * 2 else 16 },
            .{ "fq2e_xmid", if (has_fitq2) @as(usize, 4) * c.topk * @import("layer_fitq2.zig").fq2eDecK(c) * 2 else 16 },
            .{ "fq2e_xhi", if (has_fitq2) @as(usize, 4) * c.topk * @import("layer_fitq2.zig").fq2eDecK(c) * 2 else 16 },
            .{ "fq2e_meta", if (has_fitq2) @as(usize, 2048) * c.topk * 24 else 24 },
            .{ "fq2e_partial", if (has_fitq2) @max(@as(usize, 4) * 64 * c.hidden * 8, @max(@as(usize, 4) * 4 * c.vocab * 8, @as(usize, 4) * c.topk * 12 * c.moe_inter * 8)) else 16 },
            .{ "fq2e_tmp_gu", if (has_fitq2) @as(usize, 2048) * c.topk * c.moe_inter * 2 else 16 },
            .{ "fq2e_boff", if (has_fitq2) @as(usize, c.experts) * 4 else 16 },
            .{ "fq2e_bcnt", if (has_fitq2) @as(usize, c.experts) * 4 else 16 },
            .{ "fq2e_rids", if (has_fitq2) @as(usize, 4096) * c.topk * 4 else 16 },
            .{ "fq2e_cur", if (has_fitq2) @as(usize, c.experts) * 4 else 16 },
            .{ "fq2e_y_raw", if (has_fitq2) @import("layer_fitq2.zig").fq2eBuf(c, 4096) * 4 else 16 },
            .{ "fq2e_y_i64", if (has_fitq2) @import("layer_fitq2.zig").fq2eBuf(c, 4096) * 8 else 16 },
            .{ "fq2e_peel_list", if (has_fitq2) @as(usize, 16777216) * 8 else 16 },
            .{ "fq2e_peel_rows", if (has_fitq2) @as(usize, 2048) * c.topk * 4 else 16 },
            .{ "fq2e_peel_meta", if (has_fitq2) @as(usize, 2048) * c.topk * 8 else 16 },
            .{ "fq2e_aux", if (has_fitq2) @import("layer_fitq2.zig").fq2eAuxBytes(c) else 16 },
        };
        var shared_sizes: [shared_specs.len]usize = undefined;
        inline for (shared_specs, 0..) |b, i| shared_sizes[i] = b[1];
        var shared_bufs: [shared_specs.len]BufferT = undefined;
        try allocPrefix(BufferT, device, shared_opts, &shared_sizes, &shared_bufs);
        errdefer for (shared_bufs) |buf| buf.deinit();

        var priv_sizes: [priv_specs.len]usize = undefined;
        inline for (priv_specs, 0..) |b, i| priv_sizes[i] = b[1];
        var priv_bufs: [priv_specs.len]BufferT = undefined;
        try allocPrefix(BufferT, device, priv_opts, &priv_sizes, &priv_bufs);

        inline for (shared_specs, 0..) |b, i| sink.setField(b[0], shared_bufs[i]);
        inline for (priv_specs, 0..) |b, i| sink.setField(b[0], priv_bufs[i]);
    }

    pub fn initEx(device: mtl.Device, c: *const Config, rows_max: u32, max_ctx: u32, has_exl3: bool) !Scratch {
        return initExFq2(device, c, rows_max, max_ctx, has_exl3, false);
    }

    pub fn initExFq2(device: mtl.Device, c: *const Config, rows_max: u32, max_ctx: u32, has_exl3: bool, has_fitq2: bool) !Scratch {
        const R: usize = rows_max;
        const P: usize = R * c.topk;
        const b_stride: u32 = @intCast(c.experts + P / 128 + 32);
        const logits_rows: u32 = @min(rows_max, 32);
        const stride_max: usize = (@as(usize, max_ctx) + 15) & ~@as(usize, 15);
        const ix_floats: usize = @max(@as(usize, 32) * 1024 * 1024, @as(usize, 16) * stride_max);
        var s: Scratch = undefined;
        s.rows_max = rows_max;
        s.max_ctx = max_ctx;
        s.ix_scores_floats = ix_floats;
        s.logits_rows_max = logits_rows;
        s.rows = 0;
        s.nseg = 0;
        s.max_pos = 0;
        s.gdp_chunk_ok = false;
        s.gdp_commit_nokept = false;
        s.gdp_chunk_slot = 0;
        s.force_seq_gdp = has_fitq2;
        s.force_rp4_moe = false;
        s.force_scalar_dsa = false;
        s.bucket_stride = b_stride;
        s.is_tree = false;
        s.tree_slot = 0;
        s.tree_prefix_len = 0;

        const Sink = struct {
            s: *Scratch,
            pub inline fn setField(self: @This(), comptime name: []const u8, buf: mtl.Buffer) void {
                @field(self.s, name) = buf;
            }
        };
        try allocAllFq2(mtl.Buffer, device, c, rows_max, max_ctx, has_exl3, has_fitq2, Sink{ .s = &s });
        return s;
    }

    pub fn ixSubRows(s: *const Scratch, scores_stride: u32, rem_rows: u32) u32 {
        const cap: usize = s.ix_scores_floats / @max(@as(usize, scores_stride), 1);
        if (cap >= rem_rows) return rem_rows;
        const aligned: usize = if (cap >= 64) (cap & ~@as(usize, 63)) else @max(cap, 1);
        return @intCast(aligned);
    }

    pub fn ref(s: *const Scratch, comptime field: []const u8) kernels.Ref {
        return .{ .buf = @field(s, field) };
    }

    pub fn dsaTopkScratch(s: *const Scratch) kernels.DsaTopkScratch {
        return .{ .hist = s.ref("dsa_topk_hist"), .state = s.ref("dsa_topk_state"), .blk_cnt = s.ref("dsa_topk_blk_cnt") };
    }

    pub fn exl3Refs(s: *const Scratch) kernels.Exl3ScratchRefs {
        return .{
            .x_rot = s.ref("exl3_x_rot"),
            .sums = s.ref("exl3_sums"),
            .deq_w = s.ref("exl3_deq_w"),
            .xp_x_rot = s.ref("exl3_xp_x_rot"),
            .xp_x_sorted = s.ref("xp_x_sorted"),
            .xp_act_rot = s.ref("xp_act"),
            .xp_out = s.ref("xp_out"),
            .xp_sums = s.ref("exl3_xp_sums"),
            .buckets = s.ref("exl3_buckets"),
            .bpairs = s.ref("exl3_bpairs"),
            .where = s.ref("where"),
            .bcount = s.ref("exl3_bcount"),
            .ind = s.ref("exl3_ind"),
        };
    }

    pub fn buffers(s: *const Scratch, out: *std.ArrayList(mtl.Buffer), a: std.mem.Allocator) !void {
        inline for (@typeInfo(Scratch).@"struct".field_names, @typeInfo(Scratch).@"struct".field_types) |f, T| {
            if (T == mtl.Buffer) try out.append(a, @field(s, f));
        }
    }

    pub fn loadMeta(s: *Scratch, state: *const State, segs: []const Segment) !u32 {
        var rows: u32 = 0;
        for (segs) |g| rows += g.rows;
        if (rows == 0 or rows > s.rows_max) return error.InvalidRound;
        const gs = s.gseg.slice(kernels.GdpSeg, segs.len);
        const mr = s.mrows.slice(kernels.DsaRow, rows);
        var first: u32 = 0;
        var max_pos: u32 = 0;
        for (segs, 0..) |g, j| {
            const st = state.streams[g.slot];
            if (!g.commit and g.rows > state.limits.log_rows) return error.WindowTooLarge;
            if (st.pos + g.rows > state.limits.max_ctx) return error.ContextFull;
            gs[j] = .{
                .first = first,
                .rows = g.rows,
                .kept = st.kept,
                .flags = if (g.commit) kernels.seg_commit else 0,
                .slot = g.slot,
            };
            for (0..g.rows) |r| {
                const pos = st.pos + @as(u32, @intCast(r));
                mr[first + r] = .{ .slot = g.slot, .pos = pos };
                if (pos > max_pos) max_pos = pos;
            }
            first += g.rows;
        }
        s.is_tree = false;
        s.rows = rows;
        s.nseg = @intCast(segs.len);
        s.max_pos = max_pos;
        const single_commit_nokept = (segs.len == 1 and segs[0].commit and state.streams[segs[0].slot].kept == 0);
        s.gdp_chunk_ok = @import("gdp_chunk.zig").eligible(single_commit_nokept, rows);
        // One-row decode uses the same GDP normalization as noncommitted verification.
        s.gdp_commit_nokept = (single_commit_nokept and rows > 1 and rows <= 16);
        s.gdp_chunk_slot = if (segs.len > 0) segs[0].slot else 0;
        return rows;
    }

    /// Load tree metadata (parents, anc_mask, mrows) without touching ids[1..rows] (for pipelined GPU.
    pub fn loadTreeMeta(s: *Scratch, state: *const State, slot: u32, parents: []const i32) !void {
        const rows: u32 = @intCast(parents.len);
        if (rows == 0 or rows > 16) return error.InvalidRound;
        const st = state.streams[slot];
        if (st.pos + rows > state.limits.max_ctx) return error.ContextFull;
        const p_dst = s.tree_parents.slice(i32, rows);
        const a_dst = s.tree_anc_mask.slice(u64, rows);
        const mr = s.mrows.slice(kernels.DsaRow, rows);
        const ix_mr = s.tree_ix_mrows.slice(kernels.DsaRow, rows);
        const pref_last: u32 = if (st.pos > 0) st.pos - 1 else 0;
        var depth: [16]u32 = @splat(0);
        var max_d: u32 = 0;
        for (0..rows) |r| {
            const p = parents[r];
            p_dst[r] = p;
            if (p < 0) {
                a_dst[r] = @as(u64, 1) << @intCast(r);
                depth[r] = 0;
            } else {
                const pu: usize = @intCast(p);
                a_dst[r] = a_dst[pu] | (@as(u64, 1) << @intCast(r));
                depth[r] = depth[pu] + 1;
            }
            if (depth[r] > max_d) max_d = depth[r];
            mr[r] = .{ .slot = slot, .pos = st.pos + depth[r] };
            ix_mr[r] = .{ .slot = slot, .pos = pref_last };
        }
        s.is_tree = true;
        s.tree_slot = slot;
        s.tree_prefix_len = st.pos;
        s.rows = rows;
        s.nseg = 1;
        s.max_pos = st.pos + max_d;
        s.gdp_chunk_ok = false;
        s.gdp_commit_nokept = false;
        s.gdp_chunk_slot = slot;
    }

    /// Load a 1..16-node speculative tree round (parents[0] == -1, topological parents[r] < r).
    pub fn loadTree(s: *Scratch, state: *const State, slot: u32, tokens: []const u32, parents: []const i32) !void {
        if (tokens.len != parents.len) return error.InvalidRound;
        try s.loadTreeMeta(state, slot, parents);
        @memcpy(s.ids.slice(u32, tokens.len), tokens);
    }

    pub fn load(s: *Scratch, state: *const State, segs: []const Segment, tokens: []const u32) !void {
        const rows = try s.loadMeta(state, segs);
        if (rows != tokens.len) return error.InvalidRound;
        @memcpy(s.ids.slice(u32, rows), tokens);
    }

    pub fn deinit(s: *Scratch) void {
        inline for (@typeInfo(Scratch).@"struct".field_names, @typeInfo(Scratch).@"struct".field_types) |f, T| {
            if (T == mtl.Buffer) @field(s, f).deinit();
        }
    }
};
