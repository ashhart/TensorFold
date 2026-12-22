//! GLM-5.3-Flash's per-rank CUDA memory: forward Buffers (shared by sequences) and a sequence's State, an arena each.
const std = @import("std");
const cuda = @import("cuda");
const exl3 = @import("cuda_exl3.zig");
const weights = @import("cuda_weights.zig");
const kda = cuda.kda;
const b16 = @import("cuda_b16.zig");
const latent = @import("cuda_latent.zig");
const sparse = @import("cuda_sparse.zig");
const experts = @import("cuda_experts.zig");
const dsa_block = @import("cuda_dsa_block.zig");
const moe = @import("cuda_moe.zig");
const pair_layout = @import("cuda_pair_layout.zig");
const glue = @import("cuda_glue.zig");
const mlp = @import("cuda_mlp.zig");
const kda_block = @import("cuda_kda_block.zig");
/// The fixed upper bound for a regular prompt chunk (decode.PREFILL_ROWS).
pub const prefill_rows = 2048;
/// A decode window's rows (Engine's max_rows).
pub const window_rows = 32;
/// Prompts one prompt pass takes together (cuda_prompts): a prompt buffer's logits rows, one a prompt.
pub const prompt_heads = 16;
/// The context the buffers' dense attention partials reach (Buffers' min(capacity, 2560)).
pub const dense_reach = 2560;
/// Index-key and gate rows a DSA cache holds (a ring): pool_keys reads only from the current pool's first row on.
pub const index_ring = 2 * prefill_rows;
/// A solo prompt pass's rows (TF_GLM_CHUNK_SOLO): a whole ring, which a rebase at a grid point leaves it.
pub const solo_rows = index_ring;

const Arena = @import("cuda_state_arena.zig").Arena;
const arena = @import("cuda_state_arena.zig").arena;
/// Rows a KV page holds: one dense latent chunk (latent.chunk), and the keys of its 128 pools.
pub const page_rows = @import("cuda_cache_shape.zig").page_rows;

/// Where a paged sequence's caches are: the pool's pages at `kv`, `page_bytes` apart, through a table of `pages`.
pub const Paged = struct {
    kv: u64,
    pages: usize,
    page_bytes: u64,
    pk: u64 = 0, // TF_GLM_KV_HOST and TF_GLM_KV_SPLIT: the pooled keys' own pages, `pk_page` apart
    pk_page: u64 = 0,
    split: bool = false, // TF_GLM_KV_SPLIT: `kv` holds the latent rows alone, reached through a table of their own
};
/// The DSA (MLA) layers among the loaded ones; the MTP layer's caches come after theirs.
pub fn mlaLayers(w: *const weights.Weights) usize {
    var nd: usize = 0;
    for (w.layers) |l| nd += @intFromBool(l.mixer == .mla);
    return nd;
}

pub const Shape = @import("cuda_cache_shape.zig").Shape;

/// The loaded DSA layers' caches and the MTP layer's; a shared indexer layer's keeps no index keys.
pub fn shapeOf(w: *const weights.Weights) Shape {
    return shapeOfFormat(w, false, true);
}
pub fn shapeOfFormat(w: *const weights.Weights, kv8: bool, head: bool) Shape {
    return Shape.ofFormat(&w.config, mlaLayers(w) + @intFromBool(head), kv8);
}
pub fn pkPageBytes(w: *const weights.Weights) u64 {
    return shapeOf(w).pkPageBytes();
}
/// TF_GLM_KV_SPLIT: a page's latent rows in their own region.
pub fn latentPageBytes(w: *const weights.Weights) u64 {
    return latentPageBytesOf(w, false, true);
}
pub fn latentPageBytesOf(w: *const weights.Weights, kv8: bool, head: bool) u64 {
    return shapeOfFormat(w, kv8, head).caches * shapeOfFormat(w, kv8, head).latentBytes();
}
/// A page's bytes: every DSA layer's part, then the MTP layer's.
pub fn pageBytes(w: *const weights.Weights) u64 {
    return pageBytesOf(w, false, true);
}
/// A page's bytes for this cache format (bf16 13,056 B/row, E4M3 6,960 B/row with MTP head; 12,036/6,380 without).
pub fn pageBytesOf(w: *const weights.Weights, kv8: bool, head: bool) u64 {
    return shapeOfFormat(w, kv8, head).pageBytes();
}
fn onPages(x: *dsa_block.Caches, s: Shape, p: Paged, table: u64, ltable: u64, j: usize) void {
    x.lc = p.kv + if (p.split) j * s.latentBytes() else s.cacheAt(j);
    x.ls = if (s.kv8) x.lc + page_rows * s.row else 0;
    x.pk = if (!s.pooled(j)) 0 else if (p.pk != 0) p.pk + s.pooledBefore(j) * s.pkBytes() else x.lc + s.latentBytes();
    x.pks = p.pk_page;
    x.pt = if (ltable != 0) ltable else table;
    x.pkt = if (ltable != 0) table else 0;
    x.ps = p.page_bytes;
}
pub const mtpKv = @import("cuda_mtp_kv.zig").mtpKv;
/// A State's fields in order; on pages no latent or pooled rows, and last a table of `table` entries (and `ltable`'s).
fn stateSizes(gpa: std.mem.Allocator, w: *const weights.Weights, capacity: usize, kv8: bool, table: ?usize, ltable: bool, head: bool) ![]usize {
    const c = &w.config;
    const s = &w.share;
    const nd = mlaLayers(w);
    const nk = w.layers.len - nd;
    const n = s.kda.len() * c.kda_dim;
    const kw = @import("cuda_kda_block.zig").rowWidth(s.kda.len()); // TF_GLM_KDA_PAD
    const pk_rows = capacity / c.kpool + 2;
    const ring_rows = @min(capacity, shapeOf(w).keys);
    const rows: usize = @intFromBool(table == null); // on pages a cache's rows are the pool's
    var sizes: std.ArrayList(usize) = .empty;
    errdefer sizes.deinit(gpa);
    try sizes.appendSlice(gpa, &.{ 4, nk * 3 * 3 * n * 2, 2 * nk * s.kda.len() * kda.dk * kda.dv * 4, nk * window_rows * kw * 2 });
    try sizes.appendSlice(gpa, &.{ nk * window_rows * n * 4, nk * window_rows * n * 2, nk * window_rows * n * 4, nk * window_rows * s.kda.len() * 4 });
    const lc_bytes = try latent.cacheBytes(capacity, c.latentRow(), kv8);
    const shape = shapeOf(w);
    for (0..nd + 1) |j| { // a shared layer's cache: its latent rows alone
        const keep: usize = @intFromBool(j < nd or head);
        const k: usize = @intFromBool(shape.pooled(j)) * keep;
        try sizes.appendSlice(gpa, &.{ rows * keep * lc_bytes, k * ring_rows * c.i_dim * 2, k * ring_rows * c.i_dim * 2, k * rows * pk_rows * c.i_dim * 2 });
    }
    try sizes.appendSlice(gpa, &.{ 4, c.hidden * 2 }); // MTP position and sequence-owned first-draft row
    if (table) |t| try sizes.append(gpa, t * 4);
    if (table) |t| if (ltable) try sizes.append(gpa, t * 4);
    return sizes.toOwnedSlice(gpa);
}
/// A rank's B16 matmul shapes ([n, k]) whose split-K partials the buffers hold.
fn b16Shapes(w: *const weights.Weights) [12][2]usize {
    const c = &w.config;
    const s = &w.share;
    const n = s.kda.len() * c.kda_dim;
    const kw = @import("cuda_kda_block.zig").rowWidth(s.kda.len()); // TF_GLM_KDA_PAD
    const row = c.latentRow(); // kv_a: the latent, then its roped key columns
    const qh = c.nope + c.rope; // a q head
    return .{
        .{ kw, c.hidden },                  .{ n, c.kda_dim },                    .{ c.hidden, n },
        .{ c.q_lora + row, c.hidden },      .{ s.mla.len() * qh, c.q_lora },      .{ c.i_dim + c.i_heads, c.hidden },
        .{ c.i_heads * c.i_dim, c.q_lora }, .{ c.hidden, s.mla.len() * c.v_dim }, .{ 2 * s.shared.len(), c.hidden },
        .{ c.hidden, 2 * c.hidden }, // the MTP head's eh_proj
        if (c.exl3) .{ 2 * s.dense.len(), c.hidden } else .{ c.hidden, 2 * c.hidden }, // bf16 dense layers: [gate | up]
        if (c.exl3) .{ c.hidden, s.dense.len() } else .{ c.hidden, 2 * c.hidden }, // and down
    };
}

test "GLM TP3: existing scratch covers raw projections through the 127-row split-K boundary" {
    const c = @import("config.zig").Config{};
    const Share = @import("cuda_shard.zig").Share;
    for (0..3) |rank| {
        const w: weights.Weights = .{ .gpa = std.testing.allocator, .config = c, .share = try Share.of(&c, rank, 3) };
        const shapes = b16Shapes(&w);
        for ([_]usize{ 1, 17, 64, 65, 127, 128, 2066 }) |rows| {
            var planned: usize = 4;
            for (shapes) |shape| planned = @max(planned, b16.partBytes(@min(rows, b16.rows_from - 1), shape[0], shape[1]));
            for (shapes[0..2]) |shape| try std.testing.expect(b16.partBytes(rows, shape[0], shape[1]) <= planned);
        }
    }
}
/// selectTokens' `ls` bytes in a Buffers and its decode select's rows of bit words (0 on a prompt's buffers).
fn selectLs(rows: usize, prefill: bool, seg: usize, np_max: usize) struct { bytes: usize, bits_rows: usize } {
    const bits_rows: usize = if (prefill) 0 else @min(seg, sparse.wide_rows);
    return .{ .bytes = @max(rows * sparse.select_list * 4, sparse.bitsBytes(bits_rows, np_max)), .bits_rows = bits_rows };
}

test "GLM buffers: a decode's ls holds its select's bit words for bits_rows rows, and a prompt's holds none" {
    for ([_]usize{ 4096, 1048576 }) |capacity| {
        const np_max = capacity / sparse.pool;
        for ([_]usize{ 1, 8, 16, 48, 49, 64 }) |seg| {
            for ([_]usize{ seg, prefill_rows }) |rows| {
                const d = selectLs(rows, false, seg, np_max);
                try std.testing.expectEqual(@as(usize, @min(seg, sparse.wide_rows)), d.bits_rows);
                try std.testing.expect(d.bytes >= sparse.bitsBytes(d.bits_rows, np_max));
                try std.testing.expect(d.bytes >= rows * sparse.select_list * 4);
                try std.testing.expectEqual(@as(usize, 0), selectLs(rows, true, seg, np_max).bits_rows);
            }
        }
    }
}

test "GLM buffers: a paired chunk keeps its own token lists, which its shared indexer layers read sites later" {
    for (Buffers.twin_lists) |i| try std.testing.expect(Buffers.twinHolds(i, false, true) and !Buffers.twinHolds(i, false, false));
    try std.testing.expect(!Buffers.twinHolds(39, false, true)); // the select's position: used within the indexed layer's own site
}

test {
    _ = @import("cuda_state_fused_test.zig");
}
/// The partials' row count: dense calls, or one sparse call; a fused launch reads none, roped rows never fuse.
pub fn partialRows(latent_row: usize, width: usize, rows: usize, prefill: bool, seg: usize, capacity: usize, fuse_rows: usize) usize {
    const part_rows = if (prefill) @min(rows, dsa_block.prompt_att_rows) else seg;
    const nch = latent.chunksFor(@min(capacity, dense_reach) + seg);
    const most = if (fuse_rows != 0 and latent_row == latent.latent_width) @max(fuse_rows, latent.prompt_rows) - 1 else std.math.maxInt(usize);
    return @max(nch * @min(part_rows, most), latent.chunksFor(width) * @min(seg, most));
}
/// Scratch for windows of up to `rows` rows (the Python family's Buffers): a prompt buffer (`prefill`) or a decode's.
pub const Buffers = struct {
    arena: Arena,
    rows: usize,
    prefill: bool,
    part_rows: usize, // rows one dense attention call takes
    nch: usize, // the dense pass's most 512-key chunks
    ids: u64,
    x: u64,
    normed: u64,
    xs: u64,
    post: u64,
    comb: u64,
    hcpart: u64,
    gathered: u64, // fp32 [world][rows][dims]: every rank's partial in rank order
    kproj: u64, // a prompt chunk's or a shared window's KDA projection rows (a window's stay in the state, for its commit)
    kda: kda_block.Scratch,
    dsa: dsa_block.Scratch,
    dense: mlp.Scratch,
    moe: moe.Scratch,
    hidden: u64,
    fnormed: u64,
    fxs: u64,
    logits: u64, // bf16 [head rows][this rank's vocabulary]
    // the MTP head (every Buffers holds them, as the Python family's)
    hin: u64, // bf16 [rows][dims]: the hidden rows it reads
    me: u64, // bf16 [rows][dims]: the next tokens' embedding
    mcat: u64, // bf16 [rows][2 dims]: [enorm(me) | hnorm(hin)]
    mx: u64, // bf16 [rows][dims]: its stream
    part: u64, // fp32 [rows][dims]: this rank's partial rows a split exchange sends from

    pub fn init(d: *const cuda.Driver, w: *const weights.Weights, rows: usize, prefill: bool, capacity: usize, mla_ovn: glue.Mla) !Buffers {
        return make(d, w, rows, prefill, capacity, rows, prefill, null, false, mla_ovn);
    }
    /// A paired step's first chunk with room for both chunks' picks and grouped plan.
    pub fn initPairExperts(d: *const cuda.Driver, w: *const weights.Weights, rows: usize, capacity: usize, mla_ovn: glue.Mla) !Buffers {
        return make(d, w, rows, true, capacity, rows, true, null, true, mla_ovn);
    }
    /// A shared window's scratch: `rows` rows of several streams, each one's attention and KDA chain on `window_rows`.
    pub fn initShared(d: *const cuda.Driver, w: *const weights.Weights, rows: usize, capacity: usize, mla_ovn: glue.Mla) !Buffers {
        return make(d, w, rows, false, capacity, window_rows, true, null, false, mla_ovn);
    }
    /// A paired step's second chunk; `joint` also owns routed weights and expert temporaries.
    pub fn initTwin(d: *const cuda.Driver, w: *const weights.Weights, of: *const Buffers, capacity: usize, joint: bool, mla_ovn: glue.Mla) !Buffers {
        return make(d, w, of.rows, of.prefill, capacity, of.rows, of.prefill, of, joint, mla_ovn);
    }
    /// The fields a twin holds apart, by their index in make's sizes (make reads the fields from these indexes too).
    const twin_at = .{ .ids = 0, .x = 1, .normed = 2, .xs = 3, .post = 4, .comb = 5, .hcpart = 6, .gathered = 7, .hidden = 62, .fnormed = 63, .fxs = 64, .logits = 65, .part = 70 };
    /// The DSA token lists and counts (dsa.tokens, dsa.counts): a shared indexer layer reads its chunk's sites later.
    const twin_lists = [_]usize{ 40, 41 };
    /// make's size count when twin_at's indexes were last checked: adding or removing a size fails the build.
    const twin_checked = 77;

    /// Whether a twin holds size `i` apart: the regular and joint ones; with `lists` (full GLM-5.3) the token lists.
    fn twinHolds(i: usize, joint: bool, lists: bool) bool {
        return pair_layout.twinHolds(twin_at, i, joint) or lists and std.mem.indexOfScalar(usize, &twin_lists, i) != null;
    }
    /// `seg`: stream's max attention rows; `mla_ovn`: loaded forward launch choices, for partials sizing.
    fn make(d: *const cuda.Driver, w: *const weights.Weights, rows: usize, prefill: bool, capacity: usize, seg: usize, own_proj: bool, twin: ?*const Buffers, joint: bool, mla_ovn: glue.Mla) !Buffers {
        const c = &w.config;
        const s = &w.share;
        const D: usize = c.hidden;
        const S: usize = c.hc;
        const LL = s.kda.len();
        const HL = s.mla.len();
        const n = LL * c.kda_dim;
        const kw = @import("cuda_kda_block.zig").rowWidth(LL); // TF_GLM_KDA_PAD
        const mw = s.dense.len();
        const ew = s.moeMost(c);
        const sh = s.shared.len();
        const slots: usize = c.topk + 1;
        const pairs = rows * slots;
        const remap_pairs = if (twin == null and prefill and w.tfq3 != null) pairs else 0;
        const plan_pairs = if (joint) 2 * pairs else pairs;
        const count: usize = c.experts;
        const lw: usize = c.kv_lora;
        const row: usize = c.latentRow(); // the latent, then its roped key columns
        const qh: usize = c.nope + c.rope; // a q head
        const part_rows = if (prefill) @min(rows, dsa_block.prompt_att_rows) else seg;
        const nch = latent.chunksFor(@min(capacity, dense_reach) + seg);
        const width: usize = c.keyWidth(); // a token list (sparse.Geometry.width)
        const partial_rows = partialRows(row, width, rows, prefill, seg, capacity, mla_ovn.fuse_rows);
        const np_max = capacity / c.kpool;
        const sel = selectLs(rows, prefill, seg, np_max);
        var mm: usize = 4;
        // windows under rows_from rows keep their K slices apart (a prompt's tail chunk on the prefill buffers too)
        for (b16Shapes(w)) |sh_| mm = @max(mm, b16.partBytes(@min(rows, b16.rows_from - 1), sh_[0], sh_[1]));
        // EXL3 experts: each layer's path (the prompt kernels', or the grouped one) sizes it
        var x3: [4]usize = @splat(4);
        for (w.layers) |l| if (l.ffn == .moe) if (l.ffn.moe.exl3) |x| exl3.mostScratch(&x3, rows, D, ew, prefill, x);
        if (w.mtp) |m| if (m.layer.ffn == .moe) if (m.layer.ffn.moe.exl3) |x| exl3.mostScratch(&x3, rows, D, ew, prefill, x);
        var split = false; // a KDA stack in two parts moves each part's rows through one more buffer
        for (w.layers) |l| split = split or (l.mixer == .kda and (l.mixer.kda.proj == .split or l.mixer.kda.proj == .tfq3_split or l.mixer.kda.proj == .tfq5_split));
        const hist_len = if (plan_pairs > cuda.grouped.small) (plan_pairs + cuda.grouped.small - 1) / cuda.grouped.small * (count + 1) else 1;
        const sizes: [twin_checked]usize = .{
            rows * 4,     rows * S * D * 2, rows * D * 2,           rows * (D / 64) * 4,
            rows * S * 4, rows * S * S * 4, glue.hcPartBytes(rows), s.world * rows * D * 4,
            if (own_proj) rows * kw * 2 else 4, rows * n * 2, rows * n * 2, // kproj, ka, kg
            rows * n * 2, rows * n * 4, rows * n * 2, rows * n * 4, // saves out, k, v, g
            rows * LL * 4,                    rows * n * 4,               rows * n * 2, // saves b, wide q, y
            rows * (c.q_lora + row) * 2,      rows * c.q_lora * 2,        rows * (c.q_lora / 64) * 4,
            rows * row * 2,                   rows * (lw / 64) * 4,       rows * HL * qh * 2,
            rows * (c.i_dim + c.i_heads) * 2, rows * c.i_dim * 4,         glue.router_ks * rows * @max(count, c.i_dim) * 4,
            rows * HL * row * 2,              rows * HL * lw * 2,         rows * HL * c.v_dim * 2,
            rows * c.i_heads * c.i_dim * 2,   partial_rows * HL * lw * 4, partial_rows * HL * 4,
            partial_rows * HL * 4,
            4, // dummy
            @min(seg, sparse.select_rows) * np_max * 4,
            sel.bytes, // ls: the list rows, and on a decode's buffers its select's bit words
            rows * sparse.select_list * 4,
            (if (prefill) rows + s.world else rows) * (c.i_topk / c.kpool) * 8, // pools; a split's equal blocks end at most world - 1 rows past them
            4,
            rows * width * 4,
            rows * 4,
            mm,
            4, // a prompt block's position
            rows * mw * 2,
            rows * 2 * mw * 2,
            rows * mw * 2,
            rows * (mw / 64) * 4,
            rows * count * 4, plan_pairs * 4, pairs * 4, plan_pairs * 4, // mlog, pick, wts, members
            experts.maxItems(pairs, count + 1, experts.tile) * 3 * 4, // items (one chunk's decode bound covers the joint 128-pair plan)
            8,              @max(1, plan_pairs) * 4, hist_len * 4, // counts, rank, hist
            pairs * ew * 2, pairs * D * 4,           rows * 2 * sh * 2,
            rows * sh * 2,
            rows * (sh / 64) * 4, rows * D * 4, // sxs, sy
            rows * D * 2,         rows * D * 2,
            rows * (D / 64) * 4,  (if (prefill) prompt_heads else rows) * s.vocab.len() * 2,
            rows * D * 2, rows * D * 2, rows * 2 * D * 2, rows * D * 2, // hin, me, mcat, mx
            rows * D * 4, // part: this rank's fp32 partial rows a split exchange sends from
            x3[0], x3[1], x3[2], x3[3], // EXL3 experts: prompt rotations and activations, or compact decode picks and partials
            if (split) rows * @max(3 * n, kw - 3 * n) * 2 else 4, // a split KDA stack's part rows
            remap_pairs * @sizeOf(i32), // TFQ3 prefill's local expert picks
        };
        var held = sizes;
        if (twin != null) for (&held, 0..) |*bytes, i| { // a twin allocates its own rows only
            if (!twinHolds(i, joint, c.dsa)) bytes.* = 0;
        };
        var p: [sizes.len]u64 = undefined;
        const a = try arena(d, &held, &p);
        var out: Buffers = .{
            .arena = a,
            .rows = rows,
            .prefill = prefill,
            .part_rows = part_rows,
            .nch = nch,
            .ids = p[twin_at.ids],
            .x = p[twin_at.x],
            .normed = p[twin_at.normed],
            .xs = p[twin_at.xs],
            .post = p[twin_at.post],
            .comb = p[twin_at.comb],
            .hcpart = p[twin_at.hcpart],
            .gathered = p[twin_at.gathered],
            .kproj = p[8],
            .kda = .{ .p = 0, .ka = p[9], .kg = p[10], .saves = .{ .out = p[11], .state_out = 0, .k = p[12], .v = p[13], .g = p[14], .b = p[15] }, .wide = .{ .q = p[16], .y = p[17] }, .mm_part = p[42] },
            .dsa = .{
                .dp = p[18],
                .qr = p[19],
                .xs_qr = p[20],
                .lat = p[21],
                .xs_lat = p[22],
                .q = p[23],
                .ikr = p[24],
                .igr = p[25],
                .router_part = p[26],
                .qa = p[27],
                .ol = p[28],
                .vn = p[29],
                .qi = p[30],
                .partials = .{ .po = p[31], .pm = p[32], .pl = p[33] },
                .dummy = p[34],
                .select = .{ .scores = p[35], .ls = p[36], .li = p[37], .pools = p[38], .at = p[39], .bits_rows = sel.bits_rows },
                .tokens = p[40],
                .counts = p[41],
                .mm_part = p[42],
                .at = p[43],
            },
            .dense = .{ .tmp = p[44], .gu = p[45], .act = p[46], .xs_act = p[47], .mm_part = p[42] },
            .moe = .{ .mlog = p[48], .router_part = p[26], .pick = p[49], .wts = p[50], .plan = .{ .members = p[51], .items = p[52], .counts = p[53], .rank = p[54], .hist = p[55] }, .eact = p[56], .ey = p[57], .sgu = p[58], .sact = p[59], .sxs = p[60], .sy = p[61], .mm_part = p[42] },
            .hidden = p[twin_at.hidden],
            .fnormed = p[twin_at.fnormed],
            .fxs = p[twin_at.fxs],
            .logits = p[twin_at.logits],
            .hin = p[66],
            .me = p[67],
            .mcat = p[68],
            .mx = p[69],
            .part = p[twin_at.part],
        };
        out.moe.x3 = .{ .picks = p[71], .xg = p[72], .xu = p[73], .z = p[74] };
        out.kda.tmp = p[75];
        out.moe.remapped_picks = .{ .ptr = p[76], .len = remap_pairs };
        if (twin) |of| {
            var t = of.*;
            t.arena = out.arena;
            inline for (@typeInfo(@TypeOf(twin_at)).@"struct".field_names) |f| @field(t, f) = @field(out, f);
            if (joint) {
                t.moe.wts = out.moe.wts;
                t.moe.eact = out.moe.eact;
                t.moe.ey = out.moe.ey;
            }
            if (c.dsa) {
                t.dsa.tokens = out.dsa.tokens;
                t.dsa.counts = out.dsa.counts;
            }
            return t;
        }
        return out;
    }
    pub fn deinit(b: *Buffers) void {
        b.arena.buf.free();
        b.* = undefined;
    }
};
/// A sequence's committed caches on a rank (the Python family's State): KDA conv and states, saved rows, DSA caches.
pub const State = struct {
    arena: Arena,
    gpa: std.mem.Allocator,
    capacity: usize,
    pos: usize = 0,
    pending: usize = 0, // rows of the last forward, until its commit
    prompt: bool = false, // whether that forward was a prompt chunk
    pos_dev: u64, // i32
    conv: u64, // bf16 [kda layers][3][3 heads 128]
    rec: u64, // fp32 [2][kda layers][heads][128][128]
    proj: u64, // bf16 [kda layers][window rows][kda width]
    save_k: u64, // fp32 [kda layers][window rows][heads][128]
    save_v: u64, // bf16, as save_k
    save_g: u64, // fp32, as save_k
    save_b: u64, // fp32 [kda layers][window rows][heads]
    cur: []u1,
    kda_layers: usize,
    heads: usize, // this rank's KDA heads
    caches: []dsa_block.Caches,
    mtp_len: usize = 0, // rows in the MTP layer's caches
    mtp_pos_dev: u64, // i32
    mtp_caches: dsa_block.Caches, // the MTP layer's latent rows, index keys, gates and pooled keys (the Python family's index[-1])
    conv_c: usize,
    rec_layer: usize,
    proj_layer: usize,
    proj_row: usize,
    ring_rows: usize, // index rows each ring holds: min(capacity, Shape.keys)
    pool: usize, // rows a pooled key sums: a rebase keeps whole pools
    ring_row: usize, // bytes of one index row
    rings: []u64, // each DSA layer's ik ring then ig ring, the MTP layer's last: [layers + 1][2]
    base: usize = 0, // the first position the main rings hold (their pointers are ring - base rows)
    mtp_base: usize = 0,
    prompt_hidden: u64, // first-draft row owned and charged by this sequence arena
    table: u64 = 0, // on pages: its page table (i32, `pages` entries), else 0
    ltable: u64 = 0, // TF_GLM_KV_SPLIT: its latent rows' table, after `table` (the same ids until rows have owners)
    kv8: bool = false, // E4M3 latent rows (codes and fp32 scales): on pages each part holds both
    head: bool = true, // the target MTP head's cache holds rows (and on pages takes the pages' last part)
    pages: []const u32 = &.{}, // on pages: the page ids its table holds, in row order (none while no stream holds it)

    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, w: *const weights.Weights, capacity: usize) !State {
        return initFormat(gpa, d, w, capacity, false);
    }

    pub fn initFormat(gpa: std.mem.Allocator, d: *const cuda.Driver, w: *const weights.Weights, capacity: usize, kv8: bool) !State {
        return make(gpa, d, w, capacity, kv8, null, true);
    }
    /// A sequence whose latent rows and pooled keys are pages of `p`; it holds no rows until a stream maps some.
    pub fn initPaged(gpa: std.mem.Allocator, d: *const cuda.Driver, w: *const weights.Weights, capacity: usize, p: Paged) !State {
        return make(gpa, d, w, capacity, false, p, true);
    }
    /// `initPaged` for a cache format (`kv8`) and with or without the target MTP head's page part (`head`).
    pub fn initPagedFormat(gpa: std.mem.Allocator, d: *const cuda.Driver, w: *const weights.Weights, capacity: usize, p: Paged, kv8: bool, head: bool) !State {
        return make(gpa, d, w, capacity, kv8, p, head);
    }
    /// Bytes a sequence on pages allocates at any length (as `arena` rounds them), a table of `pages` (two: `split`).
    pub fn pagedBytes(gpa: std.mem.Allocator, w: *const weights.Weights, capacity: usize, pages: usize, split: bool) !usize {
        return pagedBytesOf(gpa, w, capacity, pages, split, true);
    }
    /// `pagedBytes` with or without the target MTP head's rings (its rows are the pages' part).
    pub fn pagedBytesOf(gpa: std.mem.Allocator, w: *const weights.Weights, capacity: usize, pages: usize, split: bool, head: bool) !usize {
        const sizes = try stateSizes(gpa, w, capacity, false, pages, split, head);
        defer gpa.free(sizes);
        var total: usize = 0;
        for (sizes) |n| total += std.mem.alignForward(usize, n, 256);
        return total;
    }

    pub fn make(gpa: std.mem.Allocator, d: *const cuda.Driver, w: *const weights.Weights, capacity: usize, kv8: bool, paged: ?Paged, head: bool) !State {
        const c = &w.config;
        const s = &w.share;
        const nk = w.layers.len - mlaLayers(w);
        const nd = mlaLayers(w);
        const n = s.kda.len() * c.kda_dim;
        const kw = @import("cuda_kda_block.zig").rowWidth(s.kda.len()); // TF_GLM_KDA_PAD
        const pk_rows = capacity / c.kpool + 2;
        const sizes = try stateSizes(gpa, w, capacity, kv8, if (paged) |q| q.pages else null, if (paged) |q| q.split else false, head);
        defer gpa.free(sizes);
        const p = try gpa.alloc(u64, sizes.len);
        defer gpa.free(p);
        var a = try arena(d, sizes, p);
        errdefer a.buf.free();
        const cur = try gpa.alloc(u1, nk);
        errdefer gpa.free(cur);
        @memset(cur, 0);
        const caches = try gpa.alloc(dsa_block.Caches, nd);
        errdefer gpa.free(caches);
        const shape = shapeOf(w);
        for (caches, 0..) |*x, j| x.* = .{ .lc = p[8 + 4 * j], .ls = if (kv8) p[8 + 4 * j] + capacity * c.latentRow() else 0, .ik = p[9 + 4 * j], .ig = p[10 + 4 * j], .pk = p[11 + 4 * j], .pk_rows = if (shape.pooled(j)) pk_rows else 0 };
        const rings = try gpa.alloc(u64, 2 * (nd + 1));
        for (0..nd + 1) |j| rings[2 * j ..][0..2].* = .{ p[9 + 4 * j], p[10 + 4 * j] };
        const ring_rows = @min(capacity, shapeOf(w).keys);
        var st: State = .{ .pool = c.kpool, .ring_rows = ring_rows, .ring_row = c.i_dim * 2, .rings = rings, .arena = a, .gpa = gpa, .capacity = capacity, .pos_dev = p[0], .conv = p[1], .rec = p[2], .proj = p[3], .save_k = p[4], .save_v = p[5], .save_g = p[6], .save_b = p[7], .cur = cur, .heads = s.kda.len(), .mtp_caches = .{ .lc = p[8 + 4 * nd], .ls = if (kv8 and head) p[8 + 4 * nd] + capacity * c.latentRow() else 0, .ik = p[9 + 4 * nd], .ig = p[10 + 4 * nd], .pk = p[11 + 4 * nd], .pk_rows = if (head) pk_rows else 0 }, .mtp_pos_dev = p[12 + 4 * nd], .prompt_hidden = p[13 + 4 * nd], .kda_layers = nk, .caches = caches, .conv_c = 3 * n, .rec_layer = s.kda.len() * kda.dk * kda.dv * 4, .proj_layer = window_rows * kw, .proj_row = kw, .kv8 = kv8, .head = head };
        if (paged) |q| {
            st.table = p[14 + 4 * nd];
            if (q.split) st.ltable = p[15 + 4 * nd];
            st.capacity = 0; // no rows until a stream's pages are mapped
            st.place(w, q);
        }
        return st;
    }

    /// A paged sequence's caches on the pages of `p` (the engine's own, made before its pool, placed when it is made).
    pub fn place(st: *State, w: *const weights.Weights, p: Paged) void {
        const s = shapeOfFormat(w, st.kv8, st.head);
        for (st.caches, 0..) |*x, j| onPages(x, s, p, st.table, st.ltable, j);
        if (st.head) onPages(&st.mtp_caches, s, p, st.table, st.ltable, st.caches.len);
    }

    pub fn deinit(st: *State) void {
        st.arena.buf.free();
        st.gpa.free(st.cur);
        st.gpa.free(st.caches);
        st.gpa.free(st.rings);
        st.* = undefined;
    }

    /// State.reset: a fresh sequence (zero conv windows and states, position 0); the caches past it are never read.
    pub fn reset(st: *State, stream: cuda.Stream) !void {
        const d = st.arena.buf.d;
        try d.check(d.api.cuMemsetD8Async(st.conv, 0, st.kda_layers * 3 * st.conv_c * 2, stream.handle), "cuMemsetD8Async");
        try d.check(d.api.cuMemsetD8Async(st.rec, 0, 2 * st.kda_layers * st.rec_layer, stream.handle), "cuMemsetD8Async");
        @memset(st.cur, 0);
        st.pending = 0;
        st.setBases(0, 0);
        try st.setPos(stream, 0);
        try st.setMtpLen(stream, 0);
    }

    /// Host side of a state just copied back (a kept prompt state): position, MTP rows, KDA parity, nothing pending.
    pub fn restoreHost(st: *State, stream: cuda.Stream, pos: usize, mtp_len: usize, cur: []const u1, bases: [2]usize) !void {
        @memcpy(st.cur, cur);
        st.setBases(bases[0], bases[1]);
        st.pending = 0;
        st.prompt = false;
        try st.setPos(stream, pos);
        try st.setMtpLen(stream, mtp_len);
    }

    /// State.set_mtp_len: rows in the MTP layer's caches (the next MTP step writes from here).
    pub fn setMtpLen(st: *State, stream: cuda.Stream, n: usize) !void {
        st.mtp_len = n;
        const v: i32 = @intCast(n);
        try st.arena.buf.d.check(st.arena.buf.d.api.cuMemsetD32Async(st.mtp_pos_dev, @bitCast(v), 1, stream.handle), "cuMemsetD32Async");
    }

    pub fn setPos(st: *State, stream: cuda.Stream, pos: usize) !void {
        st.pos = pos;
        const v: i32 = @intCast(pos);
        try st.arena.buf.d.check(st.arena.buf.d.api.cuMemsetD32Async(st.pos_dev, @bitCast(v), 1, stream.handle), "cuMemsetD32Async");
    }

    /// Before a pass of `rows` rows at pos: within capacity, and the index rings holding them (rebased if not).
    pub fn ready(st: *State, stream: cuda.Stream, rows: usize) !void {
        if (st.pos + rows > st.capacity) return error.PastCapacity;
        if (st.pos + rows > st.base + st.ring_rows) try st.rebase(stream, false);
        if (st.pos + rows > st.base + st.ring_rows) return error.PastRing; // rows past the ring overwrite its neighbour
    }

    /// Before the MTP head's pass of `n` rows at mtp_len, likewise for its caches.
    pub fn readyMtp(st: *State, stream: cuda.Stream, n: usize) !void {
        if (st.mtp_len + n > st.capacity) return error.PastCapacity;
        if (st.mtp_len + n > st.mtp_base + st.ring_rows) try st.rebase(stream, true);
        if (st.mtp_len + n > st.mtp_base + st.ring_rows) return error.PastRing;
    }

    /// Rebase at the earliest pool a rollback may revisit; MTP retains a whole verify window before its cursor.
    fn rebase(st: *State, stream: cuda.Stream, mtp: bool) !void {
        const at = if (mtp) st.mtp_len else st.pos;
        const old = if (mtp) st.mtp_base else st.base;
        const floor = if (mtp) at -| window_rows else at;
        const nb = floor / st.pool * st.pool;
        if (nb < old) return error.PastRing; // a backward rebase would copy from before the ring (nb - old underflows)
        const keep = (at - nb) * st.ring_row;
        const d = st.arena.buf.d;
        const first: usize = if (mtp) st.caches.len else 0;
        const last: usize = if (mtp) st.caches.len + 1 else st.caches.len;
        if (keep > 0) for (first..last) |j| {
            if (j < st.caches.len and st.caches[j].pk_rows == 0) continue; // a shared layer's cache: no rings
            for (st.rings[2 * j ..][0..2]) |r| try d.check(d.api.cuMemcpyDtoDAsync_v2(r, r + (nb - old) * st.ring_row, keep, stream.handle), "cuMemcpyDtoDAsync");
        };
        if (mtp) st.setBases(st.base, nb) else st.setBases(nb, st.mtp_base);
    }

    /// The caches' ik and ig pointers for ring bases `main` and `mtp` (position p's row at pointer + p rows).
    fn setBases(st: *State, main: usize, mtp: usize) void {
        st.base = main;
        st.mtp_base = mtp;
        for (st.caches, 0..) |*c, j| {
            c.ik = st.rings[2 * j] -% main * st.ring_row;
            c.ig = st.rings[2 * j + 1] -% main * st.ring_row;
        }
        const j = st.caches.len;
        st.mtp_caches.ik = st.rings[2 * j] -% mtp * st.ring_row;
        st.mtp_caches.ig = st.rings[2 * j + 1] -% mtp * st.ring_row;
    }

    pub fn recAt(st: *const State, copy: u1, li: usize) u64 {
        return st.rec + (@as(usize, copy) * st.kda_layers + li) * st.rec_layer;
    }
};
