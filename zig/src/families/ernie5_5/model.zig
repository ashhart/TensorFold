//! ERNIE 5.5 on one GPU: a stream's rows through every layer, the fold, the norm, the head and MultiMax.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const Config = @import("config.zig").Config;
const forward = @import("forward.zig");
const weights = @import("weights.zig");
const state = @import("state.zig");
const plan = @import("plan.zig");
const hca_cuda = @import("cuda_hca.zig");
const index_cuda = @import("cuda_index.zig");
const mhc_cuda = @import("cuda_mhc.zig");
const head_cuda = @import("cuda_head.zig");
const moe_cuda = @import("cuda_moe.zig");

const DeviceBuffer = cuda.DeviceBuffer;
const window = index_cuda.window;
const kv = core.kv_pool;

/// The modules the blocks launch from.
pub const Kernels = struct {
    lane: cuda.qmmf.Lane,
    norms: cuda.norms.Norms,
    mla: cuda.mla.Mla,
    attn: hca_cuda.Attn,
    hca: hca_cuda.Hca,
    act: cuda.act_rows.ActRows,
    mhc: mhc_cuda.Mhc,
    qk: cuda.qk_rows.QkRows,
    si: cuda.sparse_index.SparseIndex,
    topk: cuda.topk_rows.TopkRows,
    index: index_cuda.Index,
    head: head_cuda.Head,
    moe: moe_cuda.Moe,
    glue: cuda.moe_glue.MoeGlue,
    mx: cuda.experts.Mxfp4Experts,
    experts: cuda.Module, // the plan's kernels
    router: cuda.grouped.Router,

    pub fn load(d: *const cuda.Driver, sm: u32) !Kernels {
        var k: Kernels = undefined;
        k.lane = try cuda.qmmf.Lane.load(d, sm);
        errdefer k.lane.unload();
        k.norms = try cuda.norms.Norms.load(d);
        errdefer k.norms.unload();
        k.mla = try cuda.mla.Mla.load(d);
        errdefer k.mla.unload();
        k.attn = try hca_cuda.Attn.load(d);
        errdefer k.attn.unload();
        k.hca = try hca_cuda.Hca.load(d);
        errdefer k.hca.unload();
        k.act = try cuda.act_rows.ActRows.load(d);
        errdefer k.act.unload();
        k.mhc = try mhc_cuda.Mhc.load(d);
        errdefer k.mhc.unload();
        k.qk = try cuda.qk_rows.QkRows.load(d);
        errdefer k.qk.unload();
        k.si = try cuda.sparse_index.SparseIndex.load(d);
        errdefer k.si.unload();
        k.topk = try cuda.topk_rows.TopkRows.load(d);
        errdefer k.topk.unload();
        k.index = try index_cuda.Index.load(d);
        errdefer k.index.unload();
        k.head = try head_cuda.Head.load(d);
        errdefer k.head.unload();
        k.moe = try moe_cuda.Moe.load(d);
        errdefer k.moe.unload();
        k.glue = try cuda.moe_glue.MoeGlue.load(d);
        errdefer k.glue.unload();
        k.mx = try cuda.experts.Mxfp4Experts.load(d, k.lane.prompt_sms);
        errdefer k.mx.unload();
        k.experts = try cuda.Module.load(d, cuda.kernels.experts);
        errdefer k.experts.unload();
        k.router = try cuda.grouped.Router.resolve(k.experts);
        return k;
    }

    pub fn unload(k: *Kernels) void {
        k.experts.unload();
        k.mx.unload();
        k.glue.unload();
        k.moe.unload();
        k.head.unload();
        k.index.unload();
        k.topk.unload();
        k.si.unload();
        k.qk.unload();
        k.mhc.unload();
        k.act.unload();
        k.hca.unload();
        k.attn.unload();
        k.mla.unload();
        k.norms.unload();
        k.lane.unload();
    }
};

/// A layer's attention state for one stream, by position.
const LayerState = union(plan.Attention) {
    hca: struct { store: u64, st: u64 },
    dsa: struct { cache: u64, ixk: u64 },
};

/// One stream's state on the device: every layer's keys by position, and the positions it holds.
pub const Stream = struct {
    layers: []LayerState,
    buffers: std.ArrayList(DeviceBuffer) = .empty,
    len: usize = 0,
    /// Positions it may hold: its DSA rows' (the HCA rows are the model's `store.positions`).
    cap: usize = 0,
    /// With a pool: its pages for the DSA layers' latent rows, and their ids on the device (i32 [pages]).
    lease: kv.Lease = .{},
    table: u64 = 0,
};

/// Every DSA layer's latent rows on one pool's pages: a page holds 512 positions of each layer, one part a layer.
pub const Paging = struct {
    pool: kv.Pool,
    arena: DeviceBuffer,
    layers: usize,
    row: usize, // a latent row's bytes

    pub const rows = 512;

    /// Rows a page id steps over: a page's rows across its layers.
    pub fn step(p: *const Paging) usize {
        return p.layers * rows;
    }

    pub fn pages(positions: usize) usize {
        return (positions + rows - 1) / rows;
    }

    /// Layer j's part of page 0: its base, a position's row at window.onPages's.
    fn base(p: *const Paging, j: usize) u64 {
        return p.arena.ptr + j * rows * p.row;
    }
};

/// A stream's table on the device: the pool's new ids written at their entries.
const Upload = struct {
    d: *const cuda.Driver,
    table: u64,

    fn write(ctx: *anyopaque, ids: []const u32, from: usize) anyerror!void {
        const u: *Upload = @ptrCast(@alignCast(ctx));
        const b: DeviceBuffer = .{ .d = u.d, .ptr = u.table + from * 4, .len = (ids.len - from) * 4, .borrowed = true };
        try b.upload(0, std.mem.sliceAsBytes(ids[from..]));
    }
};

/// A real rank of world 2: it runs its own half and gathers the other's fp32 partials before each sum.
pub const Peer = struct { lib: *const cuda.nccl.Library, comm: cuda.nccl.Comm, rank: usize };

pub const Model = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    s: cuda.Stream,
    w: *const weights.Weights,
    k: *const Kernels,
    plan: plan.Plan,
    /// The most rows a call takes, and the most positions a stream holds.
    rows: usize,
    store: state.Store,
    part: u64 = 0,
    freq: u64 = 0, // HCA's YaRN
    inv: u64 = 0, // DSA's plain RoPE
    posv: u64 = 0, // i32 [positions]: 0 ..
    icnt: u64 = 0, // i32 [positions]: max(0, p + 1 - 128), DSA's keys before a row's window
    fold_scale: u64 = 0,
    // a call's work rows
    e: u64 = 0,
    res: [2]u64 = .{ 0, 0 },
    h: u64 = 0,
    x: u64 = 0,
    mix: forward.MhcBufs = .{ .post = 0, .comb = 0 },
    hb: forward.HcaBufs = undefined,
    db: forward.DsaBufs = undefined,
    fb: forward.DenseBufs = undefined,
    /// Two virtual ranks in place of one (#3476's definition of the split): each rank's rows, where they meet.
    split: bool = false,
    /// The real rank a split process is, meeting the other over NCCL; none runs both virtual ranks.
    peer: ?Peer = null,
    /// The DSA layers' latent rows on a pool's pages (page); none: each stream's own buffer.
    paging: ?Paging = null,
    sk: forward.SplitKernels = undefined,
    sb: forward.SplitBufs = undefined,
    hr: [2]forward.HcaRankBufs = undefined,
    dr: [2]forward.DsaRankBufs = undefined,
    fr: [2]forward.DenseRankBufs = undefined,
    mb: forward.MoeBufs = undefined, // set when a layer is MoE
    moe_host: []i32 = &.{}, // mb's host room for the picks
    row: u64 = 0, // the last row folded, then normed
    rown: u64 = 0,
    logits: u64 = 0, // fp32 [vocab]: the last row's MultiMax logits
    tok_host: []i32 = &.{},
    cnt_host: []i32 = &.{},
    buffers: std.ArrayList(DeviceBuffer) = .empty,

    fn buf(m: *Model, len: usize) !u64 {
        const b = try DeviceBuffer.alloc(m.d, @max(len, 4));
        errdefer {
            var x = b;
            x.free();
        }
        try m.buffers.append(m.gpa, b);
        return b.ptr;
    }

    fn put(m: *Model, bytes: []const u8) !u64 {
        const b = try DeviceBuffer.fromHost(m.d, bytes);
        errdefer {
            var x = b;
            x.free();
        }
        try m.buffers.append(m.gpa, b);
        return b.ptr;
    }

    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, s: cuda.Stream, w: *const weights.Weights, k: *const Kernels, rows: usize, positions: u32, split: bool) !Model {
        const c = &w.config;
        var m: Model = .{ .gpa = gpa, .d = d, .s = s, .w = w, .k = k, .plan = plan.build(c), .rows = rows, .store = .{ .positions = positions, .chunk = @intCast(@min(rows, positions)) }, .split = split };
        errdefer m.deinit();
        if (w.layers.len != c.layers) return error.LayersCapped;
        const hidden: usize = c.hidden;
        const wide = hidden * c.hc.streams;
        const a = c.hca;
        const ml = c.mla;
        const ix = c.index;
        const hd: usize = a.head_dim;
        const g_wide: usize = @as(usize, a.o_groups) * a.o_lora;
        const mrow: usize = @as(usize, ml.kv_lora) + ml.rope;
        const list = window.topk + window.window;
        // the lane's partials for its widest call
        var most: usize = 0;
        for (w.layers) |l| {
            switch (l.attention) {
                .hca => |h| for ([_]cuda.qmmf.Weight{ h.q_down, h.kv, h.q_up, h.wa[0], h.gate, h.wb[0], h.ckv }) |x| {
                    most = @max(most, k.lane.partBytes(rows, x));
                },
                .dsa => |x| for ([_]cuda.qmmf.Weight{ x.q_a, x.kv_a, x.q_b, x.gate, x.ix_q, x.wo[0], x.ix_k, x.ix_w }) |y| {
                    most = @max(most, k.lane.partBytes(rows, y));
                },
            }
            switch (l.ffn) {
                .dense => |f| for ([_]cuda.qmmf.Weight{ f.gate, f.up, f.down[0] }) |x| {
                    most = @max(most, k.lane.partBytes(rows, x));
                },
                .moe => |f| for ([_]cuda.qmmf.Weight{ f.router, f.fc1, f.fc2, f.s_gate, f.s_up, f.s_down[0] }) |x| {
                    most = @max(most, k.lane.partBytes(rows, x));
                },
            }
        }
        most = @max(most, k.lane.partBytes(1, w.head));
        if (most > 0) m.part = try m.buf(most);
        const yarn = core.rope_yarn.yarn(c.rope.compress_theta, c.rope.factor, c.rope.original).freq;
        m.freq = try m.put(std.mem.sliceAsBytes(&yarn));
        const plain = cuda.mla.ropeFreqs(c.rope.theta);
        m.inv = try m.put(std.mem.sliceAsBytes(&plain));
        const pv = try gpa.alloc(i32, positions);
        defer gpa.free(pv);
        for (pv, 0..) |*v, p| v.* = @intCast(p);
        m.posv = try m.put(std.mem.sliceAsBytes(pv));
        for (pv, 0..) |*v, p| v.* = @intCast(if (p + 1 > window.window) p + 1 - window.window else 0);
        m.icnt = try m.put(std.mem.sliceAsBytes(pv));
        m.fold_scale = try m.put(std.mem.asBytes(&w.fold_scale));
        m.e = try m.buf(rows * hidden * 2);
        for (&m.res) |*r| r.* = try m.buf(rows * wide * 2);
        m.h = try m.buf(rows * hidden * 2);
        m.x = try m.buf(rows * hidden * 2);
        m.mix = .{ .post = try m.buf(rows * c.hc.streams * 4), .comb = try m.buf(rows * c.hc.streams * c.hc.streams * 4) };
        const width = m.store.width();
        const hca_nch = (width + hca_cuda.hca.chunk - 1) / hca_cuda.hca.chunk;
        const hca_part = hca_nch * rows * a.heads;
        m.hb = .{
            .store = 0,
            .st = 0,
            .pos = 0,
            .block_pos = 0,
            .tok = try m.buf(rows * width * 4),
            .cnt = try m.buf(rows * 4),
            .freq = m.freq,
            .qr = try m.buf(rows * a.q_lora * 2),
            .kv = try m.buf(rows * hd * 2),
            .qrn = try m.buf(rows * a.q_lora * 2),
            .kvn = try m.buf(rows * hd * 2),
            .q = try m.buf(rows * a.heads * hd * 2),
            .qn = try m.buf(rows * a.heads * hd * 2),
            .o = try m.buf(rows * a.heads * hd * 2),
            .ov = try m.buf(rows * a.heads * hd * 2),
            .oi = try m.buf(rows * a.heads * hd * 2),
            .zt = try m.buf(rows * a.o_lora * 2),
            .z = try m.buf(rows * g_wide * 2),
            .g = try m.buf(rows * g_wide * 2),
            .y = try m.buf(rows * g_wide * 2),
            .halves = try m.buf(2 * rows * hidden * 4),
            .parts = .{ .po = try m.buf(hca_part * hd * 4), .pm = try m.buf(hca_part * 4), .pl = try m.buf(hca_part * 4) },
            .st_wrap = if (m.store.stRing() < positions) try m.buf(rows * 2 * hd * 4) else 0,
        };
        const dsa_part = (list + 511) / 512 * rows * ml.heads;
        m.db = .{
            .cache = 0,
            .ixk = 0,
            .pos = 0,
            .icnt = 0,
            .inv = m.inv,
            .qr = try m.buf(rows * ml.q_lora * 2),
            .qrn = try m.buf(rows * ml.q_lora * 2),
            .kv = try m.buf(rows * mrow * 2),
            .kvc = try m.buf(rows * ml.kv_lora * 2),
            .kvn = try m.buf(rows * ml.kv_lora * 2),
            .q = try m.buf(rows * ml.heads * (@as(usize, ml.nope) + ml.rope) * 2),
            .qa = try m.buf(rows * ml.heads * mrow * 2),
            .ixk_raw = try m.buf(rows * ix.dim * 2),
            .qi_raw = try m.buf(rows * @as(usize, ix.heads) * ix.dim * 2),
            .qi = try m.buf(rows * @as(usize, ix.heads) * ix.dim * 2),
            .wts = try m.buf(rows * @as(usize, ix.heads) * 4),
            .scores = try m.buf(rows * positions * 4),
            .picks = try m.buf(rows * window.topk * 4),
            .picked = try m.buf(rows * 4),
            .tok = try m.buf(rows * list * 4),
            .cnt = try m.buf(rows * 4),
            .ol = try m.buf(rows * ml.heads * ml.kv_lora * 2),
            .o = try m.buf(rows * ml.heads * ml.value * 2),
            .ov = try m.buf(rows * ml.heads * ml.value * 2),
            .g = try m.buf(rows * ml.heads * ml.value * 2),
            .y = try m.buf(rows * ml.heads * ml.value * 2),
            .halves = try m.buf(2 * rows * hidden * 4),
            .parts = .{ .po = try m.buf(dsa_part * ml.kv_lora * 4), .pm = try m.buf(dsa_part * 4), .pl = try m.buf(dsa_part * 4) },
        };
        const inter: usize = c.moe.dense_inter;
        m.fb = .{ .g = try m.buf(rows * inter * 2), .u = try m.buf(rows * inter * 2), .a = try m.buf(rows * inter * 2), .halves = try m.buf(2 * rows * hidden * 4) };
        if (split) {
            m.sk = try forward.splitKernels(&k.hca);
            const z: usize = rows * @max(hd, ml.value) * hca_cuda.hca.vha_rank * 4;
            m.sb = .{ .zparts = try m.buf(2 * z), .zsum = try m.buf(z), .halves = try m.buf(2 * rows * hidden * 4) };
            const rh: usize = a.heads / 2;
            const hp = hca_nch * rows * rh;
            for (&m.hr) |*r| r.* = .{
                .q = try m.buf(rows * rh * hd * 2),
                .qn = try m.buf(rows * rh * hd * 2),
                .o = try m.buf(rows * rh * hd * 2),
                .ov = try m.buf(rows * rh * hd * 2),
                .oi = try m.buf(rows * rh * hd * 2),
                .zt = try m.buf(rows * a.o_lora * 2),
                .z = try m.buf(rows * g_wide / 2 * 2),
                .g = try m.buf(rows * g_wide / 2 * 2),
                .y = try m.buf(rows * g_wide / 2 * 2),
                .parts = .{ .po = try m.buf(hp * hd * 4), .pm = try m.buf(hp * 4), .pl = try m.buf(hp * 4) },
            };
            const mh: usize = ml.heads / 2;
            const dp = (list + 511) / 512 * rows * mh;
            for (&m.dr) |*r| r.* = .{
                .q = try m.buf(rows * mh * (@as(usize, ml.nope) + ml.rope) * 2),
                .qa = try m.buf(rows * mh * mrow * 2),
                .ol = try m.buf(rows * mh * ml.kv_lora * 2),
                .o = try m.buf(rows * mh * ml.value * 2),
                .ov = try m.buf(rows * mh * ml.value * 2),
                .g = try m.buf(rows * mh * ml.value * 2),
                .y = try m.buf(rows * mh * ml.value * 2),
                .parts = .{ .po = try m.buf(dp * ml.kv_lora * 4), .pm = try m.buf(dp * 4), .pl = try m.buf(dp * 4) },
            };
            for (&m.fr) |*r| r.* = .{ .g = try m.buf(rows * inter / 2 * 2), .u = try m.buf(rows * inter / 2 * 2), .a = try m.buf(rows * inter / 2 * 2) };
        }
        if (c.layers > c.moe.dense_layers) try m.moeBufs(c, rows);
        m.row = try m.buf(hidden * 2);
        m.rown = try m.buf(hidden * 2);
        m.logits = try m.buf(@as(usize, c.vocab) * 4);
        m.tok_host = try gpa.alloc(i32, rows * width);
        m.cnt_host = try gpa.alloc(i32, rows);
        return m;
    }

    /// Whether this process runs rank i's half: both without a peer.
    fn mine(m: *const Model, i: usize) bool {
        return if (m.peer) |p| p.rank == i else true;
    }

    /// The other rank's partial into its slot of `parts` (fp32 [2][count]): an in-place all-gather; none alone.
    fn gather(m: *const Model, parts: u64, count: usize) !void {
        const p = m.peer orelse return;
        try p.lib.check(p.lib.api.ncclAllGather(parts + p.rank * count * 4, parts, count, .f32, p.comm, m.s.handle), "ncclAllGather");
    }

    /// The DSA layers' latent rows on a pool of `count` pages from here on (streams open after this; none before).
    pub fn page(m: *Model, count: usize) !void {
        if (m.paging != null) return error.Paged;
        const c = &m.w.config;
        var layers: usize = 0;
        for (m.plan.layers[0..c.layers]) |l| layers += @intFromBool(l.attention == .dsa);
        const row = (@as(usize, c.mla.kv_lora) + c.mla.rope) * 2;
        if (layers == 0) return error.NoDsaLayers;
        try window.checkPages(.{ .pt = 1, .rows = Paging.rows, .step = layers * Paging.rows }, count);
        var arena = try DeviceBuffer.alloc(m.d, count * layers * Paging.rows * row);
        errdefer arena.free();
        m.paging = .{ .pool = try kv.Pool.init(m.gpa, count, layers * Paging.rows * row), .arena = arena, .layers = layers, .row = row };
    }

    /// The pool's free pages in a seeded random order, taken in that order, so a stream's table is not a run.
    pub fn shufflePages(m: *Model, seed: u64) void {
        if (m.paging) |*pg| {
            var prng = std.Random.DefaultPrng.init(seed);
            prng.random().shuffle(u32, pg.pool.free[0..pg.pool.nfree]);
        }
    }

    pub fn deinit(m: *Model) void {
        if (m.paging) |*p| {
            p.pool.deinit();
            p.arena.free();
        }
        for (m.buffers.items) |*b| b.free();
        m.buffers.deinit(m.gpa);
        m.gpa.free(m.tok_host);
        m.gpa.free(m.cnt_host);
        m.gpa.free(m.moe_host);
        m.* = undefined;
    }

    /// The MoE half's rows for `rows` rows: every expert's plan, the owners' partials, the shared expert's halves.
    fn moeBufs(m: *Model, c: *const Config, rows: usize) !void {
        const mo = c.moe;
        const hidden: usize = c.hidden;
        const pairs = rows * mo.topk;
        const items = cuda.grouped.maxItems(pairs, mo.experts, cuda.experts.promptTile(.mxfp4));
        const ones = [2]f32{ 1, 1 };
        m.moe_host = try m.gpa.alloc(i32, 4 * pairs);
        const host = m.moe_host;
        const f: [*]f32 = @ptrCast(host.ptr);
        m.mb = .{
            .logits = try m.buf(rows * 2 * @as(usize, mo.experts) * 4),
            .ids = try m.buf(pairs * 4),
            .wts = try m.buf(pairs * 4),
            .own = try m.buf(pairs * 4),
            .wm = try m.buf(2 * pairs * 4),
            .lat = try m.buf(rows * @as(usize, mo.latent) * 2),
            .up = try m.buf(pairs * @as(usize, mo.inter) * 2),
            .y = try m.buf(pairs * @as(usize, mo.latent) * 4),
            .halves = try m.buf(2 * rows * @as(usize, mo.latent) * 4),
            .rsum = try m.buf(rows * @as(usize, mo.latent) * 2),
            .ln = try m.buf(rows * @as(usize, mo.latent) * 2),
            .pair = try m.buf(2 * rows * hidden * 2),
            .sg = try m.buf(rows * @as(usize, mo.inter) * 2),
            .su = try m.buf(rows * @as(usize, mo.inter) * 2),
            .sa = try m.buf(rows * @as(usize, mo.inter) * 2),
            .shalves = try m.buf(2 * rows * hidden * 4),
            .ones = try m.put(std.mem.sliceAsBytes(&ones)),
            .plan = .{ .members = try m.buf(pairs * 4), .items = try m.buf(items * 12), .counts = try m.buf(8), .rank = try m.buf(pairs * 4), .hist = try m.buf((pairs + 1023) / 1024 * mo.experts * 4) },
            .ids_host = host[0..pairs],
            .wts_host = f[pairs .. 2 * pairs],
            .wm_host = f[2 * pairs .. 4 * pairs],
        };
    }

    /// A stream's state for every layer, `store.positions` positions each (HCA's window keys and compressor on rings).
    pub fn open(m: *Model) !Stream {
        return m.openFor(m.store.positions);
    }

    /// A stream of up to `cap` positions (at most the model's): its DSA rows, on a pool that many positions' pages.
    pub fn openFor(m: *Model, cap: usize) !Stream {
        const c = &m.w.config;
        if (cap == 0 or cap > m.store.positions) return error.StoreFull;
        var st: Stream = .{ .layers = try m.gpa.alloc(LayerState, c.layers), .cap = cap };
        errdefer m.close(&st);
        const p = cap;
        if (m.paging) |*pg| {
            // the pages of every position the stream may hold, promised and taken now, their ids on the device
            const n = Paging.pages(p);
            try pg.pool.promise(&st.lease, n);
            st.table = try streamBuf(m, &st, n * 4);
            var up: Upload = .{ .d = m.d, .table = st.table };
            try pg.pool.cover(&st.lease, n, .{ .ctx = &up, .write = Upload.write });
        }
        var j: usize = 0; // DSA layers so far
        for (st.layers, m.plan.layers[0..c.layers]) |*l, kind| {
            l.* = switch (kind.attention) {
                .hca => .{ .hca = .{ .store = try streamBuf(m, &st, m.store.rows() * @as(usize, c.hca.head_dim) * 2), .st = try streamBuf(m, &st, m.store.stRing() * 2 * @as(usize, c.hca.head_dim) * 4) } },
                .dsa => blk: {
                    const cache = if (m.paging) |*pg| pg.base(j) else try streamBuf(m, &st, p * (@as(usize, c.mla.kv_lora) + c.mla.rope) * 2);
                    j += 1;
                    break :blk .{ .dsa = .{ .cache = cache, .ixk = try streamBuf(m, &st, p * @as(usize, c.index.dim) * 2) } };
                },
            };
        }
        return st;
    }

    pub fn close(m: *Model, st: *Stream) void {
        if (m.paging) |*pg| {
            // its pages go back once the work that reads them is done (a stream that cannot drain exits first)
            cuda.completion.drain(m.d, m.s, "ernie5_5: a closed stream did not drain");
            pg.pool.finish(&st.lease);
        }
        for (st.buffers.items) |*b| b.free();
        st.buffers.deinit(m.gpa);
        m.gpa.free(st.layers);
        st.* = undefined;
    }

    fn streamBuf(m: *Model, st: *Stream, len: usize) !u64 {
        const b = try DeviceBuffer.alloc(m.d, len);
        errdefer {
            var x = b;
            x.free();
        }
        try st.buffers.append(m.gpa, b);
        return b.ptr;
    }

    fn moeKernels(m: *const Model) forward.MoeKernels {
        const k = m.k;
        return .{ .moe = &k.moe, .glue = &k.glue, .ex = .{ .mxfp4 = &k.mx }, .plan = k.router };
    }

    fn kernels(m: *const Model) forward.Kernels {
        const k = m.k;
        return .{ .d = m.d, .lane = &k.lane, .norms = &k.norms, .mla = &k.mla, .attn = &k.attn, .hca = &k.hca, .act = &k.act, .mhc = &k.mhc, .part = m.part };
    }

    /// `ids` at the stream's next positions, `rows` at a time; the last row's MultiMax logits into `logits`.
    pub fn feed(m: *Model, st: *Stream, ids: []const u32) !void {
        if (ids.len == 0) return error.NoRows;
        if (st.len + ids.len > st.cap) return error.StoreFull;
        var at: usize = 0;
        while (at < ids.len) {
            const n = @min(m.rows, ids.len - at);
            try m.chunk(st, ids[at..][0..n], n == ids.len - at);
            at += n;
        }
    }

    fn chunk(m: *Model, st: *Stream, ids: []const u32, last: bool) !void {
        const c = &m.w.config;
        const k = m.kernels();
        const s = m.s;
        const n = ids.len;
        const p0 = st.len;
        const hidden: usize = c.hidden;
        const wide = hidden * c.hc.streams;
        // cc-defer: the embedding copied a row at a time (layer 0's broadcast fills the streams); a gather kernel later
        for (ids, 0..) |id, r| {
            if (id >= c.vocab) return error.TokenOutOfVocab;
            try copy(k, s, m.w.embed + id * hidden * 2, m.e + r * hidden * 2, hidden * 2);
        }
        // cc-defer: HCA lists built on the host (one for every HCA layer), so the last call's kernels finish first
        try s.synchronize();
        const width = m.store.width();
        try m.store.lists(p0, n, width, m.tok_host, m.cnt_host);
        const hb_tok = DeviceBuffer{ .d = m.d, .ptr = m.hb.tok, .len = n * width * 4, .borrowed = true };
        try hb_tok.upload(0, std.mem.sliceAsBytes(m.tok_host[0 .. n * width]));
        const hb_cnt = DeviceBuffer{ .d = m.d, .ptr = m.hb.cnt, .len = n * 4, .borrowed = true };
        try hb_cnt.upload(0, std.mem.sliceAsBytes(m.cnt_host[0..n]));
        const nch = (width + hca_cuda.hca.chunk - 1) / hca_cuda.hca.chunk;
        var cur: usize = 0;
        for (m.w.layers, st.layers, 0..) |*wl, ls, li| {
            if (li == 0) {
                try forward.mhcBroadcast(k, s, c, wl.hyper[0], m.mix, m.e, m.res[cur], m.h, n);
            } else {
                try forward.mhcPre(k, s, c, wl.hyper[0], m.mix, m.res[cur], m.h, n);
            }
            switch (ls) {
                .hca => |h| {
                    var b = m.hb;
                    b.store = h.store;
                    b.st = h.st;
                    b.pos = m.posv + p0 * 4;
                    b.block_pos = m.posv + state.blocks(p0, n).first * hca_cuda.hca.ratio * 4;
                    const l: forward.Lists = .{ .w = width, .nch = nch };
                    if (!m.split) {
                        try forward.hcaAttention(k, s, c, &wl.attention.hca, m.store, b, m.h, m.x, p0, n, l);
                    } else {
                        try forward.hcaShared(k, s, c, &wl.attention.hca, m.store, b, m.h, p0, n);
                        const zc = n * @as(usize, c.hca.head_dim) * hca_cuda.hca.vha_rank;
                        for (m.hr, 0..) |r, i| if (m.mine(i)) try forward.hcaRankFront(k, m.sk, s, c, &wl.attention.hca, b, r, m.sb, i, n, l);
                        try m.gather(m.sb.zparts, zc);
                        try forward.sumZ(k, s, m.sb, zc);
                        for (m.hr, 0..) |r, i| if (m.mine(i)) try forward.hcaRankBack(k, m.sk, s, c, &wl.attention.hca, b, r, m.sb, m.sb.zsum, i, n);
                        try m.gather(m.sb.halves, n * @as(usize, c.hidden));
                        try forward.addRanks(k, s, c, m.sb, m.x, n);
                    }
                },
                .dsa => |x| {
                    var b = m.db;
                    b.cache = x.cache;
                    b.ixk = x.ixk;
                    if (st.table != 0) { // a stream opened on the pool
                        const pg = &m.paging.?;
                        b.pages = .{ .pt = st.table, .rows = Paging.rows, .step = pg.step() };
                        b.ids = st.lease.ids.items;
                        b.pool_pages = pg.pool.total();
                    }
                    b.pos = m.posv + p0 * 4;
                    b.icnt = m.icnt + p0 * 4;
                    const kx: forward.DsaKernels = .{ .qk = &m.k.qk, .si = &m.k.si, .topk = &m.k.topk, .index = &m.k.index };
                    if (!m.split) {
                        try forward.dsaAttention(k, kx, s, c, &wl.attention.dsa, m.store.positions, b, m.h, m.x, p0, n);
                    } else {
                        try forward.dsaShared(k, kx, s, c, &wl.attention.dsa, m.store.positions, b, m.h, p0, n);
                        const zc = n * @as(usize, c.mla.value) * hca_cuda.hca.vha_rank;
                        for (m.dr, 0..) |r, i| if (m.mine(i)) try forward.dsaRankFront(k, m.sk, s, c, &wl.attention.dsa, b, r, m.sb, i, n);
                        try m.gather(m.sb.zparts, zc);
                        try forward.sumZ(k, s, m.sb, zc);
                        for (m.dr, 0..) |r, i| if (m.mine(i)) try forward.dsaRankBack(k, m.sk, s, c, &wl.attention.dsa, b, r, m.sb, m.sb.zsum, i, n);
                        try m.gather(m.sb.halves, n * @as(usize, c.hidden));
                        try forward.addRanks(k, s, c, m.sb, m.x, n);
                    }
                },
            }
            try forward.mhcPost(k, s, m.mix, m.x, m.res[cur], m.res[1 - cur], n);
            cur = 1 - cur;
            try forward.mhcPre(k, s, c, wl.hyper[1], m.mix, m.res[cur], m.h, n);
            switch (wl.ffn) {
                .dense => |*f| if (!m.split) {
                    try forward.denseFfn(k, s, c, f, m.fb, m.h, m.x, n);
                } else {
                    for (m.fr, 0..) |r, i| if (m.mine(i)) try forward.denseRank(k, s, c, f, r, m.sb, m.h, i, n);
                    try m.gather(m.sb.halves, n * @as(usize, c.hidden));
                    try forward.addRanks(k, s, c, m.sb, m.x, n);
                },
                .moe => |*f| if (!m.split) {
                    try forward.moeFfn(k, m.moeKernels(), s, c, f, m.mb, m.h, m.x, n);
                } else {
                    try forward.moeShared(k, m.moeKernels(), s, c, f, m.mb, m.h, n);
                    for (0..2) |i| if (m.mine(i)) try forward.moeRank(k, m.moeKernels(), s, c, f, m.mb, i, n);
                    try m.gather(m.mb.halves, n * @as(usize, c.moe.latent));
                    try forward.moeBack(k, s, c, f, m.mb, n);
                    for (0..2) |i| if (m.mine(i)) try forward.moeSharedRank(k, s, c, f, m.mb, m.h, i, n);
                    try m.gather(m.mb.shalves, n * @as(usize, c.hidden));
                    try forward.moeFinish(k, m.moeKernels(), s, c, m.mb, m.x, n);
                },
            }
            try forward.mhcPost(k, s, m.mix, m.x, m.res[cur], m.res[1 - cur], n);
            cur = 1 - cur;
        }
        st.len += n;
        if (!last) return;
        // the last row: the streams folded, normed, the head's fp32 logits, MultiMax in place
        const eps: f32 = @floatCast(c.eps);
        try m.k.mhc.head(s, m.res[cur] + (n - 1) * wide * 2, m.w.fold_fnw, m.fold_scale, m.w.fold_base, m.row, .{ .rows = 1 }, eps, @floatCast(c.hc.eps));
        try m.k.norms.rms(s, m.row, .bf16, m.w.norm, m.rown, .bf16, 1, hidden, eps);
        try m.k.lane.matmulOut(s, m.rown, hidden, 1, m.w.head, m.logits, .f32, m.part);
        try m.k.head.apply(s, m.logits, c.vocab, head_cuda.multimax.Coeffs.fromBf16(m.w.ranges, m.w.ts));
    }

    /// The last fed row's MultiMax logits, after the stream's work.
    pub fn readLogits(m: *Model, out: []f32) !void {
        try m.s.synchronize();
        const v = DeviceBuffer{ .d = m.d, .ptr = m.logits, .len = out.len * 4, .borrowed = true };
        try v.download(0, std.mem.sliceAsBytes(out));
    }
};

/// `len` bytes from src to dst on s.
fn copy(k: forward.Kernels, s: cuda.Stream, src: u64, dst: u64, len: usize) !void {
    try k.copy2d(s, src, len, dst, len, len, 1);
}
