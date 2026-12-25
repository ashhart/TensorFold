//! GLM-5.3's TP forward on CUDA (the Python family's forward.compute and commit), partials over NCCL or copied.

const std = @import("std");
const cuda = @import("cuda");
const cfg = @import("config.zig");
const weights = @import("cuda_weights.zig");
const glue = @import("cuda_glue.zig");
const kda = cuda.kda;
const b16 = @import("cuda_b16.zig");
const cuda_pdl = @import("cuda_pdl.zig");
const projection = @import("cuda_proj.zig");
const latent = @import("cuda_latent.zig");
const sparse = @import("cuda_sparse.zig");
const experts = @import("cuda_experts.zig");
const kda_block = @import("cuda_kda_block.zig");
const dsa_block = @import("cuda_dsa_block.zig");
const mlp = @import("cuda_mlp.zig");
const moe = @import("cuda_moe.zig");
const quant = @import("cuda_quant.zig");
const q4 = @import("cuda_q4.zig");
const taps_mod = @import("cuda_taps.zig");
const state = @import("cuda_state.zig");
const mm_mod = @import("cuda_mm.zig");
const trace = @import("cuda_prefill_trace.zig");
const prof_mod = @import("cuda_prof.zig");
const images_mod = @import("cuda_images.zig");
const exl3 = @import("cuda_exl3.zig");
const shared = @import("cuda_shared.zig");
const index_mod = @import("cuda_index.zig");
const l2pf_mod = @import("cuda_l2pf.zig");
const pieces_mod = @import("cuda_forward_pieces.zig");
pub const prefill_rows = state.prefill_rows;
pub const solo_rows = state.solo_rows;
pub const window_rows = state.window_rows;
pub const State = state.State;
pub const Buffers = state.Buffers;

/// The modules a forward launches from: our fatbins.
pub const Modules = struct {
    glue: glue.Kernels,
    mods: [8]cuda.Module,
    kda: kda.Kernels,
    lane: cuda.qmmf.Lane, // the NVFP4 linears' decode rows (qlinear)
    prompt: cuda.nvfp4.Prompt, // and their prompt rows
    experts: experts.Kernels,
    kv_ranks: ?@import("cuda_kv_ranks.zig").Kernels = null, // TF_GLM_KV_RANKS (the engine loads it)
    mul1: ?@import("cuda_mul1.zig").Runtime = null,
    exl3: exl3.Kernels, // an EXL3 checkpoint's routed experts
    mm: mm_mod.Kernels, // glm_mm: the bf16 linears on tiled weights
    index: ?index_mod.Kernels, // TF_GLM_INDEX_CUDA: a prompt chunk's indexer scores and pools (glm_index)
    priced_windows: bool = false, // TF_GLM_PRICED_WINDOWS: DFlash2 publishes target prices and raw block chances
    dsel: bool, // TF_GLM_DSEL (default on): a decode window's DSA select on many CTAs (cuda_sparse.decodeSelect)
    dscore: ?index_mod.Kernels, // TF_GLM_DSCORES (default on): a decode window's index scores on glm_index_scores
    moe_direct: bool, // TF_GLM_MOE_DIRECT (default off): a decode window's EXL3 MoE without row copies (cuda_moe.direct)
    tiled: bool = false, // eligible bf16 linears are tiled; KDA inputs with uneven strides retain their row-major path
    packs: ?*const mm_mod.Packed = null, // the linears packed to 4, 6 or 8 bits (TF_GLM_DENSE_BITS, _HEAD_BITS)
    copy_rows: cuda.Function,
    put_slot: cuda.Function,
    tfq3_grouped: bool, // TF_GLM_TFQ3_GROUPED_MOE (default off): opt-in TFQ3 grouped MoE and fused dense SwiGLU prefill
    pack_dense: cuda.Function,
    quant: quant.Kernels,
    q4: q4.Kernels,
    mla: ?cuda.mla.Mla, // `roped` (Config.rope: full GLM-5.3's 576-wide latent rows): the roped MLA image
    mla_ovn: glue.Mla = .{}, // TF_GLM_OVN_MLA_FUSEMERGE: the MLA launch choices, read once at load
    tfq3: ?cuda.tfq3.Kernels = null,
    tfq3_prompt: ?cuda.tfq3.Prompt.Kernels = null,
    tfq5: ?cuda.tfq5.Kernels = null,
    tfq5_prefill: cuda.tfq5.PrefillKind = .fp16,
    tfq6: ?cuda.tfq6.Kernels = null, // a checkpoint with TFQ v6 experts (cuda_tfq6)

    /// `block32`: a csf0_v1 checkpoint's block 32 experts' image too (experts.wantsBlock32); `with_tfq6`: cuda_tfq6's.
    pub fn load(d: *const cuda.Driver, ctx: *const cuda.Context, block32: ?cuda.experts32.Values, roped: bool, with_tfq3: bool, with_tfq6: ?@import("cuda_tfq6.zig").Shape) !Modules {
        try cuda_pdl.bind(ctx);
        const k = cuda.kernels;
        var m: Modules = undefined;
        var n: usize = 0;
        errdefer for (m.mods[0..n]) |*x| x.unload();
        for (&m.mods, [_][]const u8{ k.glm_kda, k.glm_ops, k.experts, k.affine4_pack, k.glm_quant, k.qmm_group, k.glm_glue, k.glm_mm }) |*x, image| {
            x.* = try cuda.Module.load(d, image);
            n += 1;
        }
        m.lane = try cuda.qmmf.Lane.load(d, @intCast(try ctx.attribute(.compute_capability_major)));
        m.lane.pdl = @import("cuda_pdl.zig").on();
        errdefer m.lane.unload();
        m.prompt = try cuda.nvfp4.Prompt.load(d);
        errdefer m.prompt.unload();
        m.kda = try kda.Kernels.load(m.mods[0]);
        m.kda.pdl = @import("cuda_pdl.zig").on();
        m.experts = try experts.Kernels.load(d, m.mods[2], @intCast(try ctx.attribute(.multiprocessor_count)), block32);
        errdefer m.experts.unload();
        m.copy_rows = try m.mods[1].function("tf_glm_copy_rows");
        m.put_slot = try m.mods[1].function("tf_glm_put_slot");
        m.pack_dense = try m.mods[3].function("tf_pack_dense");
        m.quant = try quant.Kernels.load(m.mods[4]);
        m.q4 = try q4.Kernels.load(m.mods[5], m.mods[3], ctx);
        m.glue = try glue.Kernels.load(m.mods[6]);
        m.mla_ovn = try glue.Mla.read();
        if (m.mla_ovn.fuse_rows != 0) std.log.info("TF_GLM_OVN_MLA_FUSEMERGE={d}: chunks and merge run as one launch from {d} rows on 32-head blocks", .{ m.mla_ovn.fuse_rows, m.mla_ovn.fuse_rows });
        m.exl3 = try exl3.Kernels.load(d);
        errdefer m.exl3.unload();
        m.mm = try mm_mod.Kernels.load(m.mods[7]);
        m.mla = if (roped) try cuda.mla.Mla.load(d) else null;
        errdefer if (m.mla) |*x| x.unload();
        m.mul1 = null;
        m.kv_ranks = null;
        m.tfq3 = null;
        m.tfq3_prompt = null;
        m.tfq5 = null;
        m.tfq5_prefill = if ((try ctx.capability()) >= 89) .fp8 else .fp16;
        errdefer if (m.tfq3) |*x| x.unload();
        errdefer if (m.tfq5) |*x| x.unload();
        m.tfq6 = if (with_tfq6) |at| try @import("cuda_tfq6.zig").kernels(d, at) else null;
        errdefer if (m.tfq6) |*x| x.unload();
        if (with_tfq3) {
            var tk = try cuda.tfq3.Kernels.load(d);
            errdefer tk.unload();
            try tk.reserve(512 * 16384, 64 * 34816 * 8, prefill_rows * 8 * 2048);
            m.tfq3_prompt = try cuda.tfq3.Prompt.Kernels.resolve(tk.mod_moe);
            m.tfq3 = tk;
            var tk5 = try cuda.tfq5.Kernels.load(d);
            errdefer tk5.unload();
            try tk5.reserve(512 * 16384, 8 * 154880 * 8);
            try tk5.reserveMoe(64 * 8 * 2048);
            m.tfq5 = tk5;
        }
        m.index = null;
        errdefer if (m.index) |*x| x.unload();
        const mode = index_mod.Mode.read() catch return error.BadIndexSetting;
        if (mode != .off) m.index = index_mod.Kernels.load(d, k.glm_index, mode) catch |err| blk: {
            std.log.warn("glm: the indexer kernels are not used ({t}); prompt chunks use tf_glm_scores, as with TF_GLM_INDEX_CUDA=0", .{err});
            break :blk null;
        };
        m.priced_windows = try @import("cuda_lane_costs.zig").pricedWindows();
        m.dsel = try @import("sys").environment.read(bool, "TF_GLM_DSEL", true);
        if (!m.dsel) std.log.warn("TF_GLM_DSEL=0: a decode window's DSA select keeps one 1,024-thread CTA a row", .{});
        m.dscore = null;
        errdefer if (m.dscore) |*x| x.unload();
        if (try @import("sys").environment.read(bool, "TF_GLM_DSCORES", true)) {
            m.dscore = index_mod.Kernels.load(d, k.glm_index, .scores) catch |err| blk: {
                std.log.warn("TF_GLM_DSCORES: glm_index is not loaded ({t}); decode windows keep tf_glm_scores", .{err});
                break :blk null;
            };
        } else std.log.warn("TF_GLM_DSCORES=0: a decode window's index scores keep tf_glm_scores", .{});
        m.moe_direct = try @import("sys").environment.read(bool, "TF_GLM_MOE_DIRECT", false);
        if (m.moe_direct) std.log.info("TF_GLM_MOE_DIRECT=1: a decode window's EXL3 experts read flat picks, one slot sum", .{});
        m.tfq3_grouped = try @import("sys").environment.read(bool, "TF_GLM_TFQ3_GROUPED_MOE", false);
        if (m.tfq3_grouped) {
            std.log.info("TF_GLM_TFQ3_GROUPED_MOE=1: opt-in TFQ3 grouped MoE and fused dense SwiGLU prefill", .{});
            if (m.tfq3) |*x| try x.loadOpt(false);
        }
        m.tiled = false;
        m.packs = null; // `m` starts undefined: the field default does not apply
        return m;
    }
    /// What weights.load runs: the dense packing, the FP8 lane, and the MTP head's quantizers and 4-bit tiling.
    pub fn tools(m: *Modules) weights.Tools {
        return .{ .pack_dense = m.pack_dense, .lane = &m.lane, .quant = &m.quant, .q4 = &m.q4, .mul1 = if (m.mul1) |*r| r else null };
    }
    pub fn ops(m: *const Modules) cuda.Module {
        return m.mods[1];
    }
    pub fn deinit(m: *Modules) void {
        inline for (.{ &m.index, &m.dscore, &m.mla, &m.kv_ranks, &m.tfq6, &m.tfq5, &m.tfq3 }) |k| if (k.*) |*x| x.unload();
        if (m.mul1) |*r| r.deinit();
        m.exl3.unload();
        for (&m.mods) |*x| x.unload();
        m.lane.unload();
        m.prompt.unload();
        m.experts.unload();
        m.* = undefined;
    }
};
pub const row_step = pieces_mod.row_step;
pub const max_pieces = pieces_mod.max_pieces;
pub const ranges = pieces_mod.ranges;
pub const Pieces = pieces_mod.Pieces;
/// How the ranks' partials meet: every rank in-process copying into the others' slots, or one rank over NCCL.
pub const Exchange = union(enum) {
    local,
    // collective: the boundary's gathers through it (the group's RoCE route once installed); side streams stay raw
    nccl: struct { lib: *const cuda.nccl.Library, comm: cuda.nccl.Comm, collective: ?@import("tp").Collective = null, gather_post: ?*@import("cuda").roce.Gather = null },
};
/// One rank of the forward: its weights, its sequence's caches, the window's buffers.
pub const Rank = struct {
    w: *const weights.Weights,
    st: *State,
    b: *Buffers,
    /// A shared window (Buffers.initShared): each stream's rows in row order; empty: every row on `st`.
    segs: []const Seg = &.{},
};
/// The engine's image rows and the sequence the forward runs on (they splice into that sequence's rows only).
pub const ImageRows = struct { v: *images_mod.Images, slot: u32 };
/// One stream's rows of a shared window: rows row0..row0 + rows, on sequence `st` from its position.
pub const Seg = struct { st: *State, row0: usize, rows: usize, propose: bool = true, image_slot: u32 = 0 };
pub fn checkTokenIds(ids: []const i32, vocab: u32) error{BadTokenId}!void {
    for (ids) |id| if (id < 0 or @as(u32, @intCast(id)) >= vocab) return error.BadTokenId;
}
pub const Forward = struct {
    d: *const cuda.Driver,
    m: *const Modules,
    stream: cuda.Stream,
    ranks: []const Rank, // every rank of a local check, or this process's one
    exchange: Exchange,
    kda_wide: bool = true, // TF_GLM_KDA_DECODE_WIDE (the Python family's default): decode windows on KDA's three-kernel chain
    pieces: ?*const Pieces = null, // a prompt chunk's exchanges in row pieces on a second stream (null: whole)
    split: bool = true, // TF_GLM_PREFILL_REDUCE=split (the default with send/recv): each rank glues its own rows
    ring: bool = false, // TF_GLM_PREFILL_REDUCE=ring: split, its exchanges passed along the ring (cuda_relay)
    bi: bool = false, // TF_GLM_PREFILL_REDUCE=bi: split, the partials relayed along both ring directions (the fold is ring's)
    images: ?ImageRows = null, // a prompt pass's image rows over their placeholders' embeddings (its sequence only)
    prof: ?*prof_mod.Prof = null, // TF_GLM_PROF=1: events between the sections
    pair_experts: bool = false, // TF_GLM_PAIR_EXPERTS=1: paired NVFP4 MoE layers route both chunks together
    taps: ?taps_mod.Taps = null, // DFlash2 (--drafter): the tapped layers' rows, after each such layer
    index_split: bool = false, // TF_GLM_INDEX_SPLIT: this prompt chunk's indexer rows split across the ranks (rank 0's choice)
    shared_side: ?*@import("cuda_shared_side.zig").Side = null,
    l2pf: ?*const l2pf_mod.L2pf = null, // TF_GLM_L2PF: a decode window's sites read their next weights into L2
    index_share: bool = false, // TF_GLM_INDEX_SHARE: a shared window's runs over one kept prefix score it once (cuda_index_share)
    /// TF_GLM_L2PF on this forward: a decode window of this process's one rank (a prompt chunk reads at full rate).
    pub fn prefetch(f: *const Forward) ?*const l2pf_mod.L2pf {
        return if (f.ranks.len == 1 and !f.ranks[0].b.prefill) f.l2pf else null;
    }
    pub fn set(f: *const Forward) glue.Set {
        return .{ .tfq6 = if (f.m.tfq6) |*x| x else null, .glue = &f.m.glue, .index = if (f.m.index) |*x| x else null, .mm = if (f.m.tiled) &f.m.mm else null, .packs = f.m.packs, .prompt = f.ranks[0].b.prefill, .linear = .{ .lane = &f.m.lane }, .copy_rows = f.m.copy_rows, .dsel = f.m.dsel, .dscore = if (f.m.dscore) |*x| x else null, .mla = if (f.m.mla) |*x| x else null, .mla_ovn = f.m.mla_ovn, .tfq3 = if (f.m.tfq3) |*x| x else null, .tfq3_grouped = f.m.tfq3_grouped, .tfq5 = if (f.m.tfq5) |*x| x else null, .tfq5_prefill = f.m.tfq5_prefill, .mul1 = if (f.m.mul1) |*r| r else null };
    }
    /// The layer sums' boundary (cuda_boundary.zig): every rank's fp32 partial into every gathered buffer.
    pub fn resolve(f: *const Forward, rows: usize) !void {
        return @import("cuda_boundary.zig").resolve(f, rows);
    }
    pub fn slot(r: Rank, rows: usize) u64 {
        return r.b.gathered + r.w.share.rank * rows * r.w.config.hidden * 4;
    }
    /// forward._pre: hc_pre of every row at a site into b.normed, xs, post and comb; full GLM-5.3: the site's rmsnorm.
    pub fn pre(f: *const Forward, r: Rank, hc: weights.Hc, norm: glue.Norm, rows: usize) !void {
        const stamp = prof_mod.span(f.prof, f.stream, .glue);
        defer stamp.end();
        const c = &r.w.config;
        const b = r.b;
        if (c.dsa) return glue.rmsnormBy(f.set(), f.stream, b.x, c.hidden, norm, b.normed, c.hidden, b.xs, c.eps, rows, c.hidden);
        try glue.hcPre(f.set(), f.stream, b.x, hc.fn_w, hc.base, hc.scale, norm, b.normed, b.xs, b.post, b.comb, b.hcpart, c.eps, c.hc_eps, c.sinkhorn, rows, c.hidden, c.hc);
    }

    pub fn post(f: *const Forward, r: Rank, rows: usize) !void {
        const stamp = prof_mod.span(f.prof, f.stream, .glue);
        defer stamp.end();
        const c = &r.w.config;
        if (c.dsa) return glue.residualAdd(f.set(), f.stream, r.b.x, r.b.x, r.b.gathered, rows, c.hidden, r.w.share.world);
        try glue.hcPost(f.set(), f.stream, r.b.x, r.b.x, r.b.gathered, r.b.post, r.b.comb, rows, c.hidden, c.hc, r.w.share.world);
    }

    /// forward._mixer: the layer's KDA or DSA block on b.normed; `li`/`di`: its index among loaded KDA / DSA layers.
    pub fn mixer(f: *const Forward, r: Rank, l: weights.Layer, li: usize, di: usize, rows: usize, nch: usize, out: ?u64) !void {
        const c = &r.w.config;
        const b = r.b;
        const st = r.st;
        switch (l.mixer) {
            .kda => |k| {
                const cur = st.cur[li];
                var s = b.kda;
                s.p = if (b.prefill) b.kproj else st.proj + li * st.proj_layer * 2;
                s.saves.state_out = st.recAt(1 - cur, li);
                if (!b.prefill) { // a window's saved rows stay with the layer until its commit
                    const kv = li * window_rows * st.heads * kda.dk;
                    s.saves.k = st.save_k + kv * 4;
                    s.saves.v = st.save_v + kv * 2;
                    s.saves.g = st.save_g + kv * 4;
                    s.saves.b = st.save_b + li * window_rows * st.heads * 4;
                }
                const conv = st.conv + li * 3 * st.conv_c * 2;
                try kda_block.bodyProfile(f.set(), &f.m.kda, f.stream, k, s, b.normed, c.hidden, rows, conv, st.recAt(cur, li), !b.prefill and f.kda_wide, b.prefill, f.prof, if (f.prefetch()) |p| .{ .l2 = p, .layer = l.index } else null);
                if (out) |o| try kda_block.fill(f.set(), f.stream, k, s, 0, rows, o);
                if (b.prefill) st.cur[li] = 1 - cur; // a prompt chunk keeps every row: the layer commits now
            },
            .mla => |a| {
                try dsa_block.body(.{ .set = f.set(), .ops = f.m.ops(), .prof = f.prof, .split = f.indexSplit(r), .columns = f.dsaColumns(r), .ranks = try @import("cuda_kv_ranks.zig").of(f, r, di) }, f.stream, a, st.caches[di], b.dsa, b.normed, c.hidden, rows, st.pos_dev, st.pos, nch, b.part_rows);
                if (out) |o| try dsa_block.fill(f.set(), f.stream, a, b.dsa, 0, rows, o);
            },
        }
    }

    /// A prompt chunk's indexer rows split across the ranks (index_split) over NCCL; in-process ranks pick every row.
    pub fn indexSplit(f: *const Forward, r: Rank) ?sparse.Split {
        if (!f.index_split or !r.b.prefill) return null;
        return switch (f.exchange) {
            .local => null,
            .nccl => |x| .{ .lib = x.lib, .comm = x.comm, .rank = r.w.share.rank, .world = r.w.share.world },
        };
    }
    /// This rank's DSA output-column transport, absent on an unsupported local exchange.
    pub fn dsaColumns(f: *const Forward, r: Rank) ?dsa_block.Columns {
        return dsa_block.columnsFor(f.exchange, r.w.share.rank, r.w.share.world);
    }

    /// forward._ffn: the dense MLP or MoE block on b.normed into this rank's slot.
    pub fn ffn(f: *const Forward, r: Rank, l: weights.Layer, rows: usize, out: ?u64) !void {
        const stamp = prof_mod.span(f.prof, f.stream, .ffn);
        defer stamp.end();
        const c = &r.w.config;
        const b = r.b;
        switch (l.ffn) {
            .dense => |m| {
                try mlp.body(f.mlpKernels(), f.stream, m, b.dense, b.normed, c.hidden, rows, b.prefill);
                if (out) |o| try mlp.fill(f.mlpKernels(), f.stream, m, b.dense, 0, rows, b.prefill, o);
            },
            .moe => |m| {
                if (!b.prefill and out != null) if (f.shared_side) |side|
                    return side.run(f.moeKernels(), f.stream, m, b.moe, b.normed, c.hidden, rows, out.?);
                try moe.body(f.moeKernels(), f.stream, m, b.moe, b.normed, c.hidden, rows, b.prefill);
                if (out) |o| try moe.fill(f.moeKernels(), f.stream, m, b.moe, b.normed, c.hidden, 0, rows, b.prefill, o);
            },
        }
    }

    fn mlpKernels(f: *const Forward) mlp.Kernels {
        return .{ .set = f.set(), .linear = .{ .lane = &f.m.lane, .nvfp4_prompt = &f.m.prompt }, .copy_rows = f.m.copy_rows };
    }

    pub fn moeKernels(f: *const Forward) moe.Kernels {
        return .{ .set = f.set(), .experts = &f.m.experts, .exl3 = &f.m.exl3, .tfq3 = if (f.m.tfq3) |*x| x else null, .tfq3_prompt = f.m.tfq3_prompt, .tfq3_grouped = f.m.tfq3_grouped, .tfq5 = if (f.m.tfq5) |*x| x else null, .tfq6 = if (f.m.tfq6) |*x| x else null, .put_slot = f.m.put_slot, .prof = f.prof, .direct = f.m.moe_direct };
    }

    pub const Site = enum { mixer, ffn };

    /// forward.out_proj's fill of rows lo..hi at a site of layer `l` into `out` (this rank's rows of a piece).
    pub fn fillRows(f: *const Forward, r: Rank, l: weights.Layer, site: Site, lo: usize, hi: usize, out: u64) !void {
        const stamp = prof_mod.span(f.prof, f.stream, .output_projection);
        defer stamp.end();
        const c = &r.w.config;
        const b = r.b;
        switch (site) {
            .mixer => switch (l.mixer) {
                .kda => |k| try kda_block.fill(f.set(), f.stream, k, b.kda, lo, hi, out),
                .mla => |a| try dsa_block.fill(f.set(), f.stream, a, b.dsa, lo, hi, out),
            },
            .ffn => switch (l.ffn) {
                .dense => |m| try mlp.fill(f.mlpKernels(), f.stream, m, b.dense, lo, hi, b.prefill, out),
                .moe => |m| try moe.fill(f.moeKernels(), f.stream, m, b.moe, b.normed, c.hidden, lo, hi, b.prefill, out),
            },
        }
    }

    /// Piece [lo, hi)'s room in a rank's gathered buffer (pieces never share bytes): [world][hi - lo][dims] fp32.
    pub const room = pieces_mod.room;

    /// reduce.shares: [lo, hi) of the rows of a piece of `n` each rank owns: about equal, the first n % world one more.
    pub const share = cuda.rank_scatter.share;

    /// Whether piece [lo, lo + n) splits (TF_GLM_PREFILL_REDUCE=split): at least one row for every rank.
    pub const splits = pieces_mod.splits;

    pub const copy = pieces_mod.copy;

    const exchangePieces = @import("cuda_forward_pieces.zig").exchangePieces;

    /// hc_post of rows lo..hi from ranked partials g; nonzero own replaces only rank me's gathered slot.
    fn postRows(f: *const Forward, r: Rank, lo: usize, hi: usize, g: u64, own: u64) !void {
        const c = &r.w.config;
        const b = r.b;
        const S: usize = c.hc;
        const D: usize = c.hidden;
        const x = b.x + lo * S * D * 2;
        if (c.dsa) { // one stream (S 1): a plain residual
            if (own != 0) return glue.residualAddOwn(f.set(), f.stream, x, x, g, hi - lo, D, r.w.share.world, own, r.w.share.rank);
            return glue.residualAdd(f.set(), f.stream, x, x, g, hi - lo, D, r.w.share.world);
        }
        if (own != 0) return glue.hcPostOwn(f.set(), f.stream, x, x, g, b.post + lo * S * 4, b.comb + lo * S * S * 4, hi - lo, D, S, r.w.share.world, own, r.w.share.rank);
        return glue.hcPost(f.set(), f.stream, x, x, g, b.post + lo * S * 4, b.comb + lo * S * S * 4, hi - lo, D, S, r.w.share.world);
    }

    /// forward._pre of rows lo..hi.
    fn preRows(f: *const Forward, r: Rank, hc: weights.Hc, norm: glue.Norm, lo: usize, hi: usize) !void {
        const c = &r.w.config;
        const b = r.b;
        const S: usize = c.hc;
        const D: usize = c.hidden;
        if (c.dsa) return glue.rmsnormBy(f.set(), f.stream, b.x + lo * D * 2, D, norm, b.normed + lo * D * 2, D, b.xs + lo * (D / 64) * 4, c.eps, hi - lo, D);
        try glue.hcPre(f.set(), f.stream, b.x + lo * S * D * 2, hc.fn_w, hc.base, hc.scale, norm, b.normed + lo * D * 2, b.xs + lo * (D / 64) * 4, b.post + lo * S * 4, b.comb + lo * S * S * 4, b.hcpart, c.eps, c.hc_eps, c.sinkhorn, hi - lo, D, S);
    }

    /// One piece's glue after a site: hc_post, then the next layer's hc_pre or (after the last layer) the stream mean.
    pub fn glueRows(f: *const Forward, r: Rank, j: usize, site: Site, lo: usize, hi: usize, g: u64, own: u64) !void {
        const stamp = prof_mod.span(f.prof, f.stream, .glue);
        defer stamp.end();
        const c = &r.w.config;
        const l = r.w.layers[pieces_mod.layerOf(f, j)];
        try f.postRows(r, lo, hi, g, own);
        if (site == .mixer) return f.preRows(r, l.ffn_hc, l.post_norm, lo, hi);
        if (c.loop.body > 0) try @import("cuda_loop.zig").passed(f, r, j, lo, hi);
        if (j + 1 < pieces_mod.passes(f)) {
            const next = r.w.layers[pieces_mod.layerOf(f, j + 1)];
            return f.preRows(r, next.attn_hc, next.in_norm, lo, hi);
        }
        try glue.streamMean(f.set(), f.stream, r.b.x + lo * c.hc * c.hidden * 2, r.b.hidden + lo * c.hidden * 2, hi - lo, c.hidden, c.hc);
    }

    const gluePieces = @import("cuda_forward_pieces.zig").gluePieces;
    const tapPieces = @import("cuda_forward_pieces.zig").tapPieces;
    const shareTaps = @import("cuda_forward_pieces.zig").shareTaps;
    const shareTapsAsync = @import("cuda_forward_pieces.zig").shareTapsAsync;
    const waitTapsAsync = @import("cuda_forward_pieces.zig").waitTapsAsync;

    /// forward.pieced_layers: a prompt chunk's layers with exchanges in row pieces; same kernels and bits as unpieced.
    fn pieced(f: *const Forward, p: *const Pieces, R: usize, cut: []const [2]usize) !void {
        const layers = f.ranks[0].w.layers;
        for (f.ranks) |r| try f.pre(r, r.w.layers[0].attn_hc, r.w.layers[0].in_norm, R);
        var li: usize = 0;
        var di: usize = 0;
        for (layers, 0..) |_, j| {
            prof_mod.context(f.prof, j, null, .mixer);
            for (f.ranks) |r| if (r.segs.len > 0) try shared.mixer(f, r, r.w.layers[j], li, di, R, null) else try f.mixer(r, r.w.layers[j], li, di, R, @min(latent.chunksFor(r.st.pos + R), r.b.nch), null);
            try f.exchangePieces(p, j, .mixer, cut);
            try f.gluePieces(p, j, .mixer, cut);
            prof_mod.context(f.prof, j, null, .ffn);
            for (f.ranks) |r| try f.ffn(r, r.w.layers[j], R, null);
            try f.exchangePieces(p, j, .ffn, cut);
            try f.gluePieces(p, j, .ffn, cut);
            if (f.taps) |t| try f.tapPieces(t, j, cut);
            switch (layers[j].mixer) {
                .kda => li += 1,
                .mla => di += 1,
            }
        }
    }

    pub const pairBody = @import("cuda_forward_pair.zig").pairBody;

    /// forward.forward of `ids`: logits in b.logits; a prompt chunk's KDA layers committed, a window's at `commit`.
    pub fn run(f: *const Forward, ids: []const i32) !void {
        return f.runMode(ids, true);
    }

    /// The same pass with `lm_head` only when its logits are read; final norms always cover every row.
    pub fn runMode(f: *const Forward, ids: []const i32, head: bool) !void {
        try f.stage(ids);
        try f.kernels(ids.len, head);
    }

    pub const stage = @import("cuda_forward_stage.zig").stage;

    /// run's launches over `R` staged rows, from the embedding to the head (a window's graph body: cuda_window_graph).
    pub fn kernels(f: *const Forward, R: usize, head: bool) !void {
        const c = &f.ranks[0].w.config;
        const embed_stamp = prof_mod.span(f.prof, f.stream, .embed);
        for (f.ranks) |r| try glue.embedB16(f.set(), f.stream, r.b.ids, r.w.embed, r.b.x, R, c.hidden, c.hc);
        if (f.images) |im| for (f.ranks) |r| try im.v.splice(f.stream, im.slot, r.st.pos, r.st.pos + R, r.b.x, c.hc);
        embed_stamp.end();
        if (f.prof) |p| p.mark(f.stream, .embed);
        var cut: [max_pieces][2]usize = undefined;
        const pieces = if (f.pieces) |p| (if (f.ranks[0].b.prefill) ranges(R, p.count, &cut) else 0) else 0;
        // overlap.Overlap.begin: pieced with two pieces or more, and split takes a chunk of one piece too
        var taps_finished = false;
        if (pieces > 1 or (pieces == 1 and f.splits(R))) {
            if (c.loop.body > 0) try @import("cuda_loop.zig").pieced(f, f.pieces.?, R, cut[0..pieces]) else try f.pieced(f.pieces.?, R, cut[0..pieces]);
            if (f.taps) |t| {
                const p = f.pieces.?;
                if (p.tap_overlap != null) {
                    try pieces_mod.finishTapsAsync(f, p, t, cut[0..pieces], R, head, pieces_mod.Finish);
                    taps_finished = true;
                } else try f.shareTaps(f.stream, t, cut[0..pieces]);
            }
        } else if (c.loop.body > 0) try @import("cuda_loop.zig").whole(f, R) else try f.whole(R);
        if (!taps_finished) try f.finish(R, head);
        if (f.prof) |p| p.mark(f.stream, .head);
    }

    /// The unpieced loop over the layers (and the stream mean): each site's partials whole, then the glue.
    fn whole(f: *const Forward, R: usize) !void {
        const c = &f.ranks[0].w.config;
        const pf = f.prefetch();
        var li: usize = 0;
        var di: usize = 0;
        for (f.ranks[0].w.layers, 0..) |_, j| {
            prof_mod.context(f.prof, j, null, .mixer);
            for (f.ranks) |r| {
                const l = r.w.layers[j];
                try f.pre(r, l.attn_hc, l.in_norm, R);
                if (r.segs.len > 0) try shared.mixer(f, r, l, li, di, R, slot(r, R)) else try f.mixer(r, l, li, di, R, @min(latent.chunksFor(r.st.pos + R), r.b.nch), slot(r, R));
            }
            if (f.prof) |p| p.mark(f.stream, if (f.ranks[0].w.layers[j].mixer == .kda) .kda else .mla);
            if (pf) |p| try p.fork(f.stream, j, .f);
            const fused_a = try @import("cuda_boundary.zig").resolvePost(f, R);
            if (f.prof) |p| p.mark(f.stream, .gather_a);
            prof_mod.context(f.prof, j, null, .ffn);
            for (f.ranks) |r| {
                const l = r.w.layers[j];
                if (!fused_a) try f.post(r, R);
                try f.pre(r, l.ffn_hc, l.post_norm, R);
                try f.ffn(r, l, R, slot(r, R));
            }
            if (f.prof) |p| p.mark(f.stream, if (f.ranks[0].w.layers[j].ffn == .dense) .dense else .shared); // MoE: its fill
            if (pf) |p| try p.fork(f.stream, j, .n);
            const fused_b = try @import("cuda_boundary.zig").resolvePost(f, R);
            if (!fused_b) for (f.ranks) |r| try f.post(r, R);
            if (f.taps) |t| try t.at(f.stream, j, f.ranks[0].b.x, 0, R);
            if (f.prof) |p| p.mark(f.stream, .gather_b);
            switch (f.ranks[0].w.layers[j].mixer) {
                .kda => li += 1,
                .mla => di += 1,
            }
        }
        for (f.ranks) |r| try glue.streamMean(f.set(), f.stream, r.b.x, r.b.hidden, R, c.hidden, c.hc);
        if (pf) |p| try p.join(f.stream);
    }
    /// The final norm and this rank's rows of the head (a prompt buffer's last row only).
    pub fn finish(f: *const Forward, R: usize, head: bool) !void {
        prof_mod.context(f.prof, null, null, .chunk);
        const stamp = prof_mod.span(f.prof, f.stream, .head);
        defer stamp.end();
        const c = &f.ranks[0].w.config;
        for (f.ranks) |r| {
            const b = r.b;
            try glue.rmsnormBy(f.set(), f.stream, b.hidden, c.hidden, r.w.norm, b.fnormed, c.hidden, b.fxs, c.eps, R, c.hidden);
            if (b.prefill and r.segs.len > 0) {
                try shared.heads(f, r);
                continue;
            }
            if (!head) continue;
            const head_rows: usize = if (b.prefill) 1 else R;
            const first = if (b.prefill) R - 1 else 0;
            try projection.matmul(f.set(), f.stream, r.w.head, b.fnormed + first * c.hidden * 2, c.hidden, b.logits, b.kda.mm_part, head_rows, r.w.share.vocab.len(), c.hidden, false);
        }
    }
    /// mtp.mtp_forward: caches from mtp_len, drafts in b.logits; `r.segs` runs one pass across several streams.
    pub fn mtp(f: *const Forward, ids: []const i32, hidden: []const u64) !void {
        return f.mtpMode(ids, hidden, true);
    }
    pub fn mtpMode(f: *const Forward, ids: []const i32, hidden: []const u64, propose: bool) !void {
        if (f.ranks.len > 0 and f.ranks[0].segs.len > 0 and !f.ranks[0].b.prefill) return @import("cuda_mtp_shared.zig").mtpMode(f, ids, hidden, propose);
        return f.mtpInput(ids, hidden, propose, null);
    }
    /// One already prepared device ID, followed by exactly the same MTP body as a host-fed draft.
    pub fn mtpDevice(f: *const Forward, id: u64, hidden: []const u64) !void {
        return f.mtpInput(&.{0}, hidden, true, id);
    }
    fn mtpInput(f: *const Forward, ids: []const i32, hidden: []const u64, propose: bool, device_id: ?u64) !void {
        const n = ids.len;
        const context = trace.mtpContext(n);
        defer context.end();
        const layer_stamp = trace.span(f.stream, .mtp_layer);
        defer layer_stamp.end();
        try checkTokenIds(ids, f.ranks[0].w.config.vocab);
        const c = &f.ranks[0].w.config;
        const D: usize = c.hidden;
        // every rank shares this buffer and this row count, so every rank takes the same path and the gathers match
        const last_row = propose and f.ranks[0].b.prefill and n > 1;
        const tail = if (last_row) (n - 1) * D * 2 else 0; // b.mx's last row, or its front
        const rows: usize = if (last_row) 1 else n; // the pass past the caches works on that row alone
        for (f.ranks, 0..) |r, i| {
            const h = hidden[if (hidden.len == 1) 0 else i]; // one row set for every in-process share: the same bits
            if (r.w.mtp == null) return error.NoMtpHead;
            if (n == 0 or n > r.b.rows) return error.BadWindow;
            try r.st.readyMtp(f.stream, n);
            if (device_id) |src| {
                if (src != r.b.ids) try f.d.check(f.d.api.cuMemcpyDtoDAsync_v2(r.b.ids, src, 4, f.stream.handle), "cuMemcpyDtoDAsync");
            } else try cuda.copy_source.enqueue(f.d, r.b.ids, std.mem.sliceAsBytes(ids), f.stream);
            if (h != r.b.hin) try f.d.check(f.d.api.cuMemcpyDtoDAsync_v2(r.b.hin, h, n * D * 2, f.stream.handle), "cuMemcpyDtoDAsync");
            const m = r.w.mtp.?;
            const b = r.b;
            const embed_stamp = trace.span(f.stream, .embed);
            try glue.embedB16(f.set(), f.stream, b.ids, r.w.embed, b.me, n, D, 1);
            // the head reads each row's next token: an image's rows one place on
            if (f.images) |im| try im.v.splice(f.stream, im.slot, r.st.mtp_len + 1, r.st.mtp_len + 1 + n, b.me, 1);
            if (r.st.mtp_len == 0) try f.d.check(f.d.api.cuMemsetD8Async(b.me, 0, D * 2, f.stream.handle), "cuMemsetD8Async"); // position 0's embedding is zeroed
            embed_stamp.end();
            try glue.rmsnorm(f.set(), f.stream, b.me, D, m.enorm, b.mcat, 2 * D, null, c.eps, n, D);
            try glue.rmsnorm(f.set(), f.stream, b.hin, D, m.hnorm, b.mcat + D * 2, 2 * D, null, c.eps, n, D);
            const projection_stamp = trace.span(f.stream, .mtp_projection);
            try projection.matmul(f.set(), f.stream, m.eh, b.mcat, 2 * D, b.mx, b.kda.mm_part, n, D, 2 * D, false);
            projection_stamp.end();
            try glue.rmsnormBy(f.set(), f.stream, b.mx, D, m.layer.in_norm, b.normed, D, b.xs, c.eps, n, D);
            const nch = @min(latent.chunksFor(r.st.mtp_len + n), b.nch);
            const k: dsa_block.Kernels = .{ .set = f.set(), .ops = f.m.ops(), .columns = f.dsaColumns(r) };
            if (!propose) {
                try dsa_block.commit(k, f.stream, m.layer.mixer.mla, r.st.mtp_caches, b.dsa, b.normed, D, n, r.st.mtp_pos_dev, r.st.mtp_len);
            } else if (last_row) { // all n rows' caches, one row's attention, its partial in the slot's row 0
                try dsa_block.blockLastRow(k, f.stream, m.layer.mixer.mla, r.st.mtp_caches, b.dsa, b.normed, D, n, r.st.mtp_pos_dev, r.st.mtp_len, nch, slot(r, 1));
            } else {
                try dsa_block.block(k, f.stream, m.layer.mixer.mla, r.st.mtp_caches, b.dsa, b.normed, D, n, r.st.mtp_pos_dev, r.st.mtp_len, nch, b.part_rows, slot(r, n));
            }
        }
        if (!propose) return;
        try f.resolve(rows);
        for (f.ranks) |r| {
            const m = r.w.mtp.?;
            const b = r.b;
            try glue.residualAdd(f.set(), f.stream, b.mx + tail, b.mx + tail, b.gathered, rows, D, r.w.share.world);
            try glue.rmsnormBy(f.set(), f.stream, b.mx + tail, D, m.layer.post_norm, b.normed, D, b.xs, c.eps, rows, D);
            try f.ffn(r, m.layer, rows, slot(r, rows));
        }
        try f.resolve(rows);
        for (f.ranks) |r| {
            const m = r.w.mtp.?;
            const b = r.b;
            try glue.residualAdd(f.set(), f.stream, b.mx + tail, b.mx + tail, b.gathered, rows, D, r.w.share.world);
            try glue.rmsnorm(f.set(), f.stream, b.mx + (n - 1) * D * 2, D, m.norm, b.fnormed, D, b.fxs, c.eps, 1, D);
            if (!b.prefill) try m.draft.project(f.set(), &f.m.q4, if (f.m.tfq3) |*x| x else null, f.stream, b.fnormed, b.fxs, b.logits, 1);
        }
    }
    /// forward.commit: keep the first `keep` rows; window KDA layers take new states (replayed if fewer), conv shifted.
    pub const commit = @import("cuda_forward_commit.zig").commit;
};
