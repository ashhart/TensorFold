// Per-round CUDA device scratch buffers + pinned host metadata staging for NemoChonk.
const std = @import("std");
const cuda = @import("cuda");
const Config = @import("../config.zig").Config;
const kernels = @import("kernels.zig");
const kt = @import("kernel_types.zig");
const head_screen = @import("head_screen.zig");
const State = @import("state.zig").State;

const Driver = cuda.Driver;
const DeviceBuffer = cuda.DeviceBuffer;
const HostBuffer = cuda.HostBuffer;

pub const Segment = struct {
    slot: u32,
    rows: u32,
    commit: bool,
};

fn align256(n: u64) u64 {
    return (n + 255) & ~@as(u64, 255);
}

pub fn gdpChunkArgs(rows: u32, slot: u32, eps: f32, h_num: u32) struct { args: kernels.GdpChunkArgs, total_bytes: u64 } {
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
    d: *const Driver,
    rows_max: u32,
    max_ctx: u32,
    ix_rows_max: u32,
    logits_rows_max: u32,
    tiles_stride: u32,
    world: u32 = 1,
    rows: u32 = 0,
    nseg: u32 = 0,
    max_pos: u32 = 0,
    gdp_chunk_ok: bool = false,
    gdp_commit_nokept: bool = false,
    gdp_chunk_slot: u32 = 0,
    force_seq_gdp: bool = false,
    force_rp4_moe: bool = false,
    draft_vocab: u32 = 32768,
    /// When capturing a CUDA graph, forces fixed split-K MQA (splits=4) & disables dynamic pos branching.
    graph_mode: bool = false,
    graph_sparse_len: u32 = 0,
    total_bytes: u64 = 0,

    // WDDM-safe slabs (<= 384 MiB each) owning all device scratch buffers.
    slabs: [8]DeviceBuffer = undefined,
    n_slabs: usize = 0,
    ids: DeviceBuffer,
    gseg: DeviceBuffer,
    mrows: DeviceBuffer,

    streams: DeviceBuffer,
    x_mixer: DeviceBuffer,
    x_shortcut: DeviceBuffer,
    x_ffn: DeviceBuffer,
    m_out: DeviceBuffer,
    f_out: DeviceBuffer,
    s_out: DeviceBuffer,
    h_final: DeviceBuffer,

    qkvg: DeviceBuffer,
    gdp_gb: DeviceBuffer,
    gdp_u: DeviceBuffer,
    gdp_y: DeviceBuffer,
    gdp_chunk_scr: DeviceBuffer,

    dsa_qkv: DeviceBuffer,
    dsa_y: DeviceBuffer,
    ix_qn: DeviceBuffer,
    ix_q: DeviceBuffer,
    ix_w: DeviceBuffer,
    ix_scores: DeviceBuffer,
    ix_topk_scr: DeviceBuffer,
    topk_idx: DeviceBuffer,
    dsa_partial: DeviceBuffer,

    dense_act: DeviceBuffer,

    rlogits: DeviceBuffer,
    tids: DeviceBuffer,
    tw: DeviceBuffer,
    slots: DeviceBuffer,
    nslots: DeviceBuffer,
    pairs: DeviceBuffer,
    where: DeviceBuffer,
    xp_tiles: DeviceBuffer,
    lat_in: DeviceBuffer,
    xp_act: DeviceBuffer,
    xp_out: DeviceBuffer,
    lat_norm: DeviceBuffer,
    sh_act: DeviceBuffer,

    mtp_sync_ids: DeviceBuffer,
    mtp_cat: DeviceBuffer,
    mtp_res: DeviceBuffer,
    mtp_h_out: DeviceBuffer,
    mtp_h_b: DeviceBuffer,
    mtp_h_pool: DeviceBuffer,
    mtp_h_in: DeviceBuffer,
    mtp_mrows: DeviceBuffer,
    draft_top4: DeviceBuffer,

    logits: DeviceBuffer,
    argmax_part: DeviceBuffer,
    tokens: DeviceBuffer,
    lbf11_tmp_a: DeviceBuffer,
    lbf11_tmp_b: DeviceBuffer,
    exl3_x_rot: DeviceBuffer,
    exl3_sums: DeviceBuffer,
    exl3_xp_x_rot: DeviceBuffer,
    exl3_xp_x_sorted: DeviceBuffer,
    exl3_xp_sums: DeviceBuffer,
    exl3_buckets: DeviceBuffer,
    exl3_bpairs: DeviceBuffer,
    exl3_bcount: DeviceBuffer,
    lat_sum: DeviceBuffer,
    tp_send: DeviceBuffer,
    tp_recv: DeviceBuffer,
    lmh_local_pairs: DeviceBuffer,
    hs_scratch: DeviceBuffer,
    hs_layout: head_screen.Layout = undefined,
    tp_send_bytes: usize = 0,
    tp_recv_bytes: usize = 0,

    s_moe: cuda.Stream = undefined,
    ev_fork: cuda.Event = undefined,
    ev_join: cuda.Event = undefined,
    concurrent_moe: bool = true,

    // Pinned host staging for ultra-fast H2D/D2H of tiny per-step metadata & tokens!
    h_ids: HostBuffer,
    h_gseg: HostBuffer,
    h_mrows: HostBuffer,
    h_mtp_sync_ids: HostBuffer,
    h_mtp_mrows: HostBuffer,
    h_tokens: HostBuffer,
    h_draft_top4: HostBuffer,
    h_h_last: HostBuffer,
    h_hs_ctrl: HostBuffer,
    h_hs_ids: HostBuffer,
    h_hs_vals: HostBuffer,

    pub fn init(d: *const Driver, c: *const Config, rows_max: u32, max_ctx: u32) !Scratch {
        return initEx(d, c, rows_max, max_ctx, 1, false);
    }

    pub fn initEx(d: *const Driver, c: *const Config, rows_max: u32, max_ctx: u32, world: u32, has_exl3: bool) !Scratch {
        const R: usize = rows_max;
        const H: usize = c.hidden;
        const P: usize = R * c.topk;
        const local_gdp_h: u32 = c.gdp_heads / world;
        const local_attn_h: u32 = c.attn_heads / world;
        const local_gdp_out: usize = @as(usize, local_gdp_h) * c.gdp_v_dim;
        const local_gdp_qkvg: usize = @as(usize, local_gdp_h) * (c.gdp_qk_dim + c.gdp_householder * (c.gdp_qk_dim + c.gdp_v_dim) + c.gdp_v_dim);
        const local_gdp_qkvg_db: usize = local_gdp_qkvg + @as(usize, local_gdp_h) * (1 + c.gdp_householder);
        const local_dsa_q: usize = @as(usize, local_attn_h) * c.head_dim;
        const local_dsa_qkv_ix: usize = local_dsa_q + 2 * @as(usize, c.kv_heads) * c.head_dim + c.ix_dim;
        const local_dense_inter: usize = c.dense_inter / world;
        const local_shared_inter: usize = c.moe_inter / world;
        const logits_rows: u32 = @min(rows_max, 16);
        const max_ix_raw: u32 = @max(@as(u32, 1), @as(u32, @intCast((32 * 1024 * 1024) / (@as(u64, max_ctx) * 4))));
        const ix_rows: u32 = @min(rows_max, if (max_ix_raw >= 64) (max_ix_raw & ~@as(u32, 63)) else max_ix_raw);
        const partial_rows: usize = @min(R, 32);
        const tree_min_bytes: usize = 15 * @as(usize, local_gdp_h) * (64 * 128 * 4 + 3 * 704 * 2) + 4096;
        const chunk_bytes: usize = @max(tree_min_bytes, if (rows_max >= 32) @as(usize, @intCast(gdpChunkArgs(rows_max, 0, 1e-5, local_gdp_h).total_bytes)) else 16);
        const tiles_stride: u32 = @intCast(c.experts + P / 16 + 32);
        const max_exl3_k: usize = @max(H, @max(c.dense_inter, @max(c.dsaOutDim(), c.moe_inter)));
        const max_exl3_n: usize = @max(c.gdpQkvgDim(), @max(c.dense_inter, @max(c.dsaQkvIxDim(), H)));
        const lbf11_a_need: usize = if (has_exl3) @max(@as(usize, c.experts + c.latent) * H * 2, 2 * H * H * 2) else @max(local_gdp_qkvg_db, 2 * H) * H * 2;
        const lbf11_b_need: usize = if (has_exl3) @as(usize, c.experts + c.latent) * H * 2 else @max(local_shared_inter, @as(usize, c.experts + c.latent)) * H * 2;
        const exl3_x_rot_b: usize = if (has_exl3) R * max_exl3_k * 2 else 16;
        const exl3_sums_rows: usize = @min(@max(R, 16) * 4, 1024);
        const exl3_sums_b: usize = if (has_exl3) exl3_sums_rows * max_exl3_n * 4 else 16;
        const exl3_xp_x_rot_b: usize = if (has_exl3) R * c.latent * 2 else 16;
        const exl3_xp_x_sorted_b: usize = if (has_exl3) P * c.latent * 2 else 16;
        const exl3_xp_sums_b: usize = if (has_exl3) @as(usize, 16) * c.topk * @max(c.latent, c.moe_inter) * 4 else 16;
        const exl3_buckets_b: usize = if (has_exl3) (@as(usize, c.experts) + P / 8 + 64) * 16 else 16;
        const exl3_bpairs_b: usize = if (has_exl3) P * 4 else 16;
        const lat_sum_b: usize = if (has_exl3) R * c.latent * 4 else 16;
        const tp_send_b: usize = if (world == 2) (4 * 1024 * 1024) else if (world > 2) @max(R * (H * 2 + c.latent * 4), 16 * 8) else 16;
        const tp_recv_b: usize = if (world > 1) @max(@as(usize, world) * tp_send_b, @as(usize, logits_rows) * c.vocab * 4) else 16;

        var s: Scratch = undefined;
        s.d = d;
        s.rows_max = rows_max;
        s.max_ctx = max_ctx;
        s.ix_rows_max = ix_rows;
        s.logits_rows_max = logits_rows;
        s.tiles_stride = tiles_stride;
        s.world = world;
        s.n_slabs = 0;
        s.rows = 0;
        s.nseg = 0;
        s.max_pos = 0;
        s.gdp_chunk_ok = false;
        s.gdp_commit_nokept = false;
        s.gdp_chunk_slot = 0;
        s.force_seq_gdp = false;
        s.force_rp4_moe = false;
        s.draft_vocab = 32768;
        s.graph_mode = false;
        s.graph_sparse_len = 0;
        s.total_bytes = 0;
        s.tp_send_bytes = tp_send_b;
        s.tp_recv_bytes = tp_recv_b;
        const hs_layout = head_screen.Layout.compute(c.vocab, logits_rows);
        s.hs_layout = hs_layout;

        const dev_specs = .{
            .{ "ids", R * 4 },
            .{ "gseg", R * @sizeOf(kernels.GdpSeg) },
            .{ "mrows", R * @sizeOf(kernels.DsaRow) },
            .{ "streams", R * 3 * H * 2 },
            .{ "x_mixer", R * H * 2 },
            .{ "x_shortcut", R * H * 2 },
            .{ "x_ffn", R * H * 2 },
            .{ "m_out", R * H * 2 },
            .{ "f_out", R * H * 2 },
            .{ "s_out", R * H * 2 },
            .{ "h_final", R * H * 2 },
            .{ "qkvg", R * local_gdp_qkvg_db * 2 },
            .{ "gdp_gb", R * local_gdp_h * 4 * 4 },
            .{ "gdp_u", R * local_gdp_out * 4 },
            .{ "gdp_y", R * local_gdp_out * 2 },
            .{ "gdp_chunk_scr", chunk_bytes },
            .{ "dsa_qkv", R * local_dsa_qkv_ix * 2 },
            .{ "dsa_y", R * local_dsa_q * 2 },
            .{ "ix_qn", R * H * 2 },
            .{ "ix_q", R * c.ix_heads * c.ix_dim * 2 },
            .{ "ix_w", R * c.ix_heads * 2 },
            .{ "ix_scores", @as(usize, ix_rows) * max_ctx * 4 },
            .{ "ix_topk_scr", @as(usize, ix_rows) * kernels.dsa_topk_par_row_bytes },
            .{ "topk_idx", R * c.dsa_topk * 4 },
            .{ "dsa_partial", partial_rows * local_attn_h * 16 * (c.head_dim + 2) * 4 },
            .{ "dense_act", R * local_dense_inter * 2 },
            .{ "rlogits", R * c.experts * 4 },
            .{ "tids", P * 4 },
            .{ "tw", P * 4 },
            .{ "slots", c.experts * 3 * 4 },
            .{ "nslots", 64 },
            .{ "pairs", P * 4 },
            .{ "where", P * 4 },
            .{ "xp_tiles", @as(usize, tiles_stride) * 3 * 16 },
            .{ "lat_in", R * c.latent * 2 },
            .{ "xp_act", P * c.moe_inter * 2 },
            .{ "xp_out", P * c.latent * 2 },
            .{ "lat_norm", R * c.latent * 2 },
            .{ "sh_act", R * local_shared_inter * 2 },
            .{ "mtp_sync_ids", R * 4 },
            .{ "mtp_cat", R * 2 * H * 2 },
            .{ "mtp_res", R * H * 2 },
            .{ "mtp_h_out", R * H * 2 },
            .{ "mtp_h_b", H * 2 },
            .{ "mtp_h_pool", 16 * H * 2 },
            .{ "mtp_h_in", 16 * H * 2 },
            .{ "mtp_mrows", (R + 8) * @sizeOf(kernels.DsaRow) },
            .{ "draft_top4", 16 * @sizeOf(kernels.DraftTop4Out) },
            .{ "logits", @as(usize, logits_rows) * c.vocab * 4 },
            .{ "argmax_part", @max(@as(usize, logits_rows) * 2048 * 8, 2048 * 8) },
            .{ "tokens", R * 4 },
            .{ "lbf11_tmp_a", lbf11_a_need },
            .{ "lbf11_tmp_b", lbf11_b_need },
            .{ "exl3_x_rot", exl3_x_rot_b },
            .{ "exl3_sums", exl3_sums_b },
            .{ "exl3_xp_x_rot", exl3_xp_x_rot_b },
            .{ "exl3_xp_x_sorted", exl3_xp_x_sorted_b },
            .{ "exl3_xp_sums", exl3_xp_sums_b },
            .{ "exl3_buckets", exl3_buckets_b },
            .{ "exl3_bpairs", exl3_bpairs_b },
            .{ "exl3_bcount", 64 },
            .{ "lat_sum", lat_sum_b },
            .{ "tp_send", tp_send_b },
            .{ "tp_recv", tp_recv_b },
            .{ "lmh_local_pairs", if (world > 1) @as(usize, logits_rows + 2) * 8 else 16 },
            .{ "hs_scratch", hs_layout.total_bytes },
        };
        @setEvalBranchQuota(20000);
        const max_slab: usize = 384 * 1024 * 1024;
        var slab_sizes: [8]usize = @splat(0);
        var buf_slab: [dev_specs.len]usize = undefined;
        var buf_off: [dev_specs.len]usize = undefined;
        var n_slabs: usize = 1;
        inline for (dev_specs, 0..) |b, bi| {
            const aligned = (@max(b[1], 16) + 255) & ~@as(usize, 255);
            if (slab_sizes[n_slabs - 1] > 0 and slab_sizes[n_slabs - 1] + aligned > max_slab) {
                n_slabs += 1;
            }
            buf_slab[bi] = n_slabs - 1;
            buf_off[bi] = slab_sizes[n_slabs - 1];
            slab_sizes[n_slabs - 1] += aligned;
        }
        errdefer for (s.slabs[0..s.n_slabs]) |*b| b.free();
        for (0..n_slabs) |si| {
            s.slabs[si] = try DeviceBuffer.alloc(d, @max(slab_sizes[si], 256));
            s.n_slabs += 1;
            s.total_bytes += s.slabs[si].len;
        }
        inline for (dev_specs, 0..) |b, bi| {
            const sz = @max(b[1], 16);
            @field(s, b[0]) = .{ .d = d, .ptr = s.slabs[buf_slab[bi]].ptr + buf_off[bi], .len = sz, .borrowed = true };
        }

        s.h_ids = try HostBuffer.alloc(d, @max(R * 4, 16));
        errdefer s.h_ids.free();
        s.h_gseg = try HostBuffer.alloc(d, @max(R * @sizeOf(kernels.GdpSeg), 16));
        errdefer s.h_gseg.free();
        s.h_mrows = try HostBuffer.alloc(d, @max(R * @sizeOf(kernels.DsaRow), 16));
        errdefer s.h_mrows.free();
        s.h_mtp_sync_ids = try HostBuffer.alloc(d, @max(R * 4, 16));
        errdefer s.h_mtp_sync_ids.free();
        s.h_mtp_mrows = try HostBuffer.alloc(d, @max((R + 8) * @sizeOf(kernels.DsaRow), 16));
        errdefer s.h_mtp_mrows.free();
        s.h_tokens = try HostBuffer.alloc(d, @max(R * 4, 16));
        errdefer s.h_tokens.free();
        s.h_draft_top4 = try HostBuffer.alloc(d, 16 * @sizeOf(kernels.DraftTop4Out));
        errdefer s.h_draft_top4.free();
        s.h_h_last = try HostBuffer.alloc(d, @max(H * 2, 16));
        errdefer s.h_h_last.free();
        s.h_hs_ctrl = try HostBuffer.alloc(d, 256);
        errdefer s.h_hs_ctrl.free();
        const hs_host_rows: usize = @max(@as(usize, logits_rows), 1);
        s.h_hs_ids = try HostBuffer.alloc(d, hs_host_rows * head_screen.sample_cap * 4);
        errdefer s.h_hs_ids.free();
        s.h_hs_vals = try HostBuffer.alloc(d, hs_host_rows * head_screen.sample_cap * 4);
        errdefer s.h_hs_vals.free();
        s.s_moe = try cuda.Stream.init(d, true);
        errdefer s.s_moe.deinit();
        s.ev_fork = try cuda.Event.init(d, false);
        errdefer s.ev_fork.deinit();
        s.ev_join = try cuda.Event.init(d, false);
        errdefer s.ev_join.deinit();

        return s;
    }

    pub fn ref(s: *const Scratch, comptime field: []const u8) kernels.Ref {
        return kernels.Ref.fromBuf(@field(s, field));
    }

    pub fn exl3Refs(s: *const Scratch) kt.Exl3ScratchRefs {
        return .{ .x_rot = s.ref("exl3_x_rot"), .sums = s.ref("exl3_sums") };
    }

    pub fn exl3MoeRefs(s: *const Scratch) kt.Exl3MoeScratchRefs {
        return .{
            .x_rot = s.ref("exl3_xp_x_rot"),
            .x_sorted = s.ref("exl3_xp_x_sorted"),
            .sums = s.ref("exl3_xp_sums"),
            .act_rot = s.ref("xp_act"),
            .xp_out = s.ref("xp_out"),
            .buckets = s.ref("exl3_buckets"),
            .bpairs = s.ref("exl3_bpairs"),
            .where = s.ref("where"),
            .bcount = s.ref("exl3_bcount"),
            .lat_sum = s.ref("lat_sum"),
        };
    }

    pub fn loadMeta(s: *Scratch, state: *const State, segs: []const Segment, stream: cuda.Stream) !u32 {
        var rows: u32 = 0;
        for (segs) |g| rows += g.rows;
        if (rows == 0 or rows > s.rows_max) return error.InvalidRound;
        const gs = s.h_gseg.slice(kernels.GdpSeg)[0..segs.len];
        const mr = s.h_mrows.slice(kernels.DsaRow)[0..rows];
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
                .keep_path = st.keep_path,
            };
            for (0..g.rows) |r| {
                const pos = st.pos + @as(u32, @intCast(r));
                mr[first + r] = .{ .slot = g.slot, .pos = pos };
                if (pos > max_pos) max_pos = pos;
            }
            first += g.rows;
        }
        try s.d.check(s.d.api.cuMemcpyHtoDAsync_v2(s.gseg.ptr, gs.ptr, segs.len * @sizeOf(kernels.GdpSeg), stream.handle), "cuMemcpyHtoDAsync");
        try s.d.check(s.d.api.cuMemcpyHtoDAsync_v2(s.mrows.ptr, mr.ptr, rows * @sizeOf(kernels.DsaRow), stream.handle), "cuMemcpyHtoDAsync");

        s.rows = rows;
        s.nseg = @intCast(segs.len);
        s.max_pos = max_pos;
        const single_commit_nokept = (segs.len == 1 and segs[0].commit and state.streams[segs[0].slot].kept == 0);
        s.gdp_chunk_ok = (single_commit_nokept and rows >= 32);
        s.gdp_commit_nokept = (single_commit_nokept and rows <= 4);
        s.gdp_chunk_slot = if (segs.len > 0) segs[0].slot else 0;
        return rows;
    }

    pub fn load(s: *Scratch, state: *const State, segs: []const Segment, tokens: []const u32, stream: cuda.Stream) !void {
        const rows = try s.loadMeta(state, segs, stream);
        if (rows != tokens.len) return error.InvalidRound;
        const dst = s.h_ids.slice(u32)[0..rows];
        @memcpy(dst, tokens);
        try s.d.check(s.d.api.cuMemcpyHtoDAsync_v2(s.ids.ptr, dst.ptr, rows * 4, stream.handle), "cuMemcpyHtoDAsync");
    }

    // Load a speculative tree window (rows <= 16, row_parents[0] == -1, row_parents[r] in [0..r-1]).
    pub fn loadTree(s: *Scratch, state: *const State, slot: u32, tokens: []const u32, row_parents: []const i32, stream: cuda.Stream) !void {
        const rows: u32 = @intCast(tokens.len);
        if (rows == 0 or rows > 16 or rows > state.limits.log_rows or rows != row_parents.len) return error.InvalidRound;
        const st = state.streams[slot];
        if (st.pos + rows > state.limits.max_ctx) return error.ContextFull;

        var needs_save: [16]bool = @splat(false);
        var par_nib: u64 = 0;
        var anc: [16]u32 = @splat(0);
        anc[0] = 1;
        for (1..rows) |r| {
            const p: u32 = @intCast(row_parents[r]);
            par_nib |= (@as(u64, p & 0xF) << @intCast(r * 4));
            if (p + 1 != r) needs_save[p] = true;
            anc[r] = anc[p] | (@as(u32, 1) << @intCast(r));
        }
        var save_nib: u64 = 0xFFFFFFFFFFFFFFFF;
        var next_slot: u32 = 0;
        for (0..rows) |r| {
            if (needs_save[r]) {
                if (next_slot >= 15) return error.TreeTooManyBranches;
                save_nib &= ~(@as(u64, 0xF) << @intCast(r * 4));
                save_nib |= (@as(u64, next_slot) << @intCast(r * 4));
                next_slot += 1;
            }
        }

        const gs = s.h_gseg.slice(kernels.GdpSeg)[0..1];
        gs[0] = .{
            .first = 0,
            .rows = rows,
            .kept = st.kept,
            .flags = kernels.seg_tree,
            .slot = slot,
            .keep_path = st.keep_path,
            .parent_nibbles = par_nib,
            .save_nibbles = save_nib,
        };
        const mr = s.h_mrows.slice(kernels.DsaRow)[0..rows];
        for (0..rows) |r| {
            mr[r] = .{
                .slot = slot,
                .pos = st.pos + @as(u32, @intCast(r)),
                .anc_mask = anc[r],
                .base_pos = st.pos,
            };
        }
        const dst = s.h_ids.slice(u32)[0..rows];
        @memcpy(dst, tokens);
        try s.d.check(s.d.api.cuMemcpyHtoDAsync_v2(s.gseg.ptr, gs.ptr, @sizeOf(kernels.GdpSeg), stream.handle), "cuMemcpyHtoDAsync");
        try s.d.check(s.d.api.cuMemcpyHtoDAsync_v2(s.mrows.ptr, mr.ptr, rows * @sizeOf(kernels.DsaRow), stream.handle), "cuMemcpyHtoDAsync");
        try s.d.check(s.d.api.cuMemcpyHtoDAsync_v2(s.ids.ptr, dst.ptr, rows * 4, stream.handle), "cuMemcpyHtoDAsync");

        s.rows = rows;
        s.nseg = 1;
        s.max_pos = st.pos + rows - 1;
        s.gdp_chunk_ok = false;
        s.gdp_commit_nokept = false;
        s.gdp_chunk_slot = slot;
    }

    pub fn uploadMtpMeta(s: *Scratch, sync_ids: []const u32, mrows: []const kernels.DsaRow, stream: cuda.Stream) !void {
        if (sync_ids.len > 0) {
            const dst_ids = s.h_mtp_sync_ids.slice(u32)[0..sync_ids.len];
            @memcpy(dst_ids, sync_ids);
            try s.d.check(s.d.api.cuMemcpyHtoDAsync_v2(s.mtp_sync_ids.ptr, dst_ids.ptr, sync_ids.len * 4, stream.handle), "cuMemcpyHtoDAsync");
        }
        if (mrows.len > 0) {
            const dst_mr = s.h_mtp_mrows.slice(kernels.DsaRow)[0..mrows.len];
            @memcpy(dst_mr, mrows);
            try s.d.check(s.d.api.cuMemcpyHtoDAsync_v2(s.mtp_mrows.ptr, dst_mr.ptr, mrows.len * @sizeOf(kernels.DsaRow), stream.handle), "cuMemcpyHtoDAsync");
        }
    }

    pub fn queueHLastDownload(s: *Scratch, hidden: u32, stream: cuda.Stream) !void {
        const bytes: usize = @as(usize, hidden) * 2;
        const dst = s.h_h_last.slice(u8)[0..bytes];
        try s.d.check(s.d.api.cuMemcpyDtoHAsync_v2(dst.ptr, s.h_final.ptr, bytes, stream.handle), "cuMemcpyDtoHAsync");
    }

    pub fn hLastSlice(s: *const Scratch, hidden: u32) []const u8 {
        return s.h_h_last.slice(u8)[0 .. @as(usize, hidden) * 2];
    }

    pub fn uploadHeadScreenRules(s: *Scratch, inv_t: []const f32, min_log: []const f32, stream: cuda.Stream) !void {
        const n = inv_t.len;
        const ctrl = s.h_hs_ctrl.slice(f32);
        @memcpy(ctrl[0..n], inv_t);
        @memcpy(ctrl[16 .. 16 + n], min_log);
        const hl = s.hs_layout;
        try s.d.check(s.d.api.cuMemcpyHtoDAsync_v2(s.hs_scratch.ptr + hl.off_inv_t, ctrl[0..n].ptr, n * 4, stream.handle), "cuMemcpyHtoDAsync");
        try s.d.check(s.d.api.cuMemcpyHtoDAsync_v2(s.hs_scratch.ptr + hl.off_min_log, ctrl[16 .. 16 + n].ptr, n * 4, stream.handle), "cuMemcpyHtoDAsync");
    }

    pub fn queueHeadScreenMeta(s: *Scratch, rows: usize, stream: cuda.Stream) !void {
        const ctrl = s.h_hs_ctrl.slice(u32);
        ctrl[32] = 1;
        @memset(ctrl[33 .. 33 + rows], 0);
        const hl = s.hs_layout;
        try s.d.check(s.d.api.cuMemcpyDtoHAsync_v2(&ctrl[32], s.hs_scratch.ptr + hl.off_fb_any, 4, stream.handle), "cuMemcpyDtoHAsync");
        try s.d.check(s.d.api.cuMemcpyDtoHAsync_v2(&ctrl[33], s.hs_scratch.ptr + hl.off_sample_cnt, rows * 4, stream.handle), "cuMemcpyDtoHAsync");
    }

    pub fn headScreenMeta(s: *const Scratch, rows: usize) struct { fb_any: u32, counts: []const u32 } {
        const ctrl = s.h_hs_ctrl.slice(u32);
        return .{ .fb_any = ctrl[32], .counts = ctrl[33 .. 33 + rows] };
    }

    pub fn queueHeadScreenRow(s: *Scratch, row: usize, cnt: usize, stream: cuda.Stream) !void {
        if (cnt == 0) return;
        const off = row * head_screen.sample_cap;
        const ids = s.h_hs_ids.slice(u32)[off .. off + cnt];
        const vals = s.h_hs_vals.slice(f32)[off .. off + cnt];
        const hl = s.hs_layout;
        try s.d.check(s.d.api.cuMemcpyDtoHAsync_v2(ids.ptr, s.hs_scratch.ptr + hl.off_sample_ids + off * 4, cnt * 4, stream.handle), "cuMemcpyDtoHAsync");
        try s.d.check(s.d.api.cuMemcpyDtoHAsync_v2(vals.ptr, s.hs_scratch.ptr + hl.off_sample_vals + off * 4, cnt * 4, stream.handle), "cuMemcpyDtoHAsync");
    }

    pub fn headScreenRow(s: *const Scratch, row: usize, cnt: usize) struct { ids: []const u32, vals: []const f32 } {
        const off = row * head_screen.sample_cap;
        return .{ .ids = s.h_hs_ids.slice(u32)[off .. off + cnt], .vals = s.h_hs_vals.slice(f32)[off .. off + cnt] };
    }

    pub fn deinit(s: *Scratch) void {
        s.ev_join.deinit();
        s.ev_fork.deinit();
        s.s_moe.deinit();
        s.h_hs_vals.free();
        s.h_hs_ids.free();
        s.h_hs_ctrl.free();
        s.h_h_last.free();
        s.h_draft_top4.free();
        s.h_tokens.free();
        s.h_mtp_mrows.free();
        s.h_mtp_sync_ids.free();
        s.h_mrows.free();
        s.h_gseg.free();
        s.h_ids.free();
        for (s.slabs[0..s.n_slabs]) |*b| b.free();
    }
};
