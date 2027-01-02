//! ERNIE 5.5 on one GPU: a stream's rows through every layer, the fold, the norm, the head and MultiMax.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const Config = @import("config.zig").Config;
const forward = @import("forward.zig");
const weights = @import("weights.zig");
const hca_local = @import("hca_local.zig");
const dsa_local = @import("dsa_local.zig");
const HcaPlan = @import("hca_rows.zig").Plan;
const state = @import("state.zig");
const plan = @import("plan.zig");
const hca_cuda = @import("cuda_hca.zig");
const index_cuda = @import("cuda_index.zig");
const route = @import("route.zig");
const halves = @import("halves.zig");
const l2pf = @import("l2pf.zig");
const tp = @import("tp");

const DeviceBuffer = cuda.DeviceBuffer;
const window = index_cuda.window;
const kv = core.kv_pool;

pub const Kernels = @import("kernels.zig").Kernels;

/// A prompt chunk's rows, the store's grid for a call's HCA rings.
pub const prompt_rows: u32 = 2048;

/// A layer's attention state for one stream, by position.
const LayerState = union(plan.Attention) {
    hca: struct { store: u64, st: u64 },
    dsa: struct { cache: u64, ixk: u64 },
};

/// One stream's state on the device: every layer's keys by position, and the positions it holds.
pub const Stream = struct {
    layers: []LayerState,
    purpose: hca_local.Purpose = .serve,
    buffers: std.ArrayList(DeviceBuffer) = .empty,
    len: usize = 0,
    /// Positions it may hold: its DSA rows' (the HCA rows are the model's `store.positions`).
    cap: usize = 0,
    /// With a pool: its pages for the DSA layers' latent rows, and their ids on the device (i32 [pages]).
    lease: kv.Lease = .{},
    table: u64 = 0,
};

/// The DSA layers' latent rows on a pool's pages (pages.zig).
pub const Paging = @import("pages.zig").Paging;

/// A drafter's taps: its layers' averaged streams for a call's rows (taps.zig).
pub const Taps = @import("taps.zig").Taps;

/// A real rank of world 2: it runs its own half and gathers the other's fp32 partials before each sum.
pub const Peer = struct { comm: tp.Collective, rank: usize };

/// The most rows a verify window feeds at once: DSpark's 7 drafts after the pending token.
const Batch = @import("batch.zig");
pub const window_rows = Batch.width;

pub const Model = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    s: cuda.Stream,
    waiter: cuda.host_wait.Waiter = .{},
    w: *const weights.Weights,
    k: *const Kernels,
    plan: plan.Plan,
    /// The most rows a call takes, and the most positions a stream holds.
    rows: usize,
    batch_ffn: bool = false,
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
    bf16_prompt: ?cuda.qmmf.Lane = null,
    bulk: ?@import("qmmf_bulk.zig").Bulk = null,
    /// The real rank a split process is, meeting the other over NCCL; none runs both virtual ranks.
    peer: ?Peer = null,
    l2: ?l2pf.L2pf = null,
    /// The DSA layers' latent rows on a pool's pages (page); none: each stream's own buffer.
    paging: ?Paging = null,
    /// A drafter's taps (tap); none: no call writes them. The other rank writes a split chunk's rows alone.
    taps: ?Taps = null,
    sk: forward.SplitKernels = undefined,
    sb: forward.SplitBufs = undefined,
    hr: [2]forward.HcaRankBufs = undefined,
    dr: [2]forward.DsaRankBufs = undefined,
    fr: [2]forward.DenseRankBufs = undefined,
    mb: forward.MoeBufs = undefined, // set when a layer is MoE
    row: u64 = 0, // the rows folded, then normed
    rown: u64 = 0,
    logits: u64 = 0, // fp32 [heads][vocab]: the last row's MultiMax logits, or a window's rows'
    halves: ?[2]cuda.qmmf.Weight = null, // the vocabulary views also used by DSpark
    sampled_parts: u64 = 0, // gathered FP32 logits in rank order, only when both peers split verify heads
    hp: u64 = 0, // u32 [2][halves.words][window_rows]: the halves' tops, picks and faults, gathered
    prompt: ?*const @import("prompt_rows.zig").Pass = null, // rank 0's prompt_logprobs pass while its rows feed
    buffers: std.ArrayList(DeviceBuffer) = .empty,

    pub fn buf(m: *Model, len: usize) !u64 {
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
        if (w.half != null and !split) return error.HalfExperts; // a rank's half of the experts runs only its half
        // the router's kernel reads the release's rows, two logits for each of its 512 experts
        if (c.layers > c.moe.dense_layers and c.moe.experts != route.experts) return error.RouteShape;
        // TFQ v6 experts launch from Kernels.withTfq6's module, its batch room wide enough for a call's picks
        if (w.tfq6Layers() > 0 and (k.tfq == null or k.tfq.?.moe_batch_slots < rows * c.moe.topk)) return error.Tfq6Kernels;
        const hidden: usize = c.hidden;
        const wide = hidden * c.hc.streams;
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
        for (1..m.heads() + 1) |r| most = @max(most, k.lane.partBytes(r, w.head));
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
        m.mix = .{ .post = try m.buf(rows * c.hc.streams * 4), .comb = try m.buf(rows * c.hc.streams * c.hc.streams * 4), .mix_rows = m.heads(), .mixes = try m.buf(m.heads() * @import("cuda_mhc.zig").mix_words * 4) };
        try @import("work_rows.zig").init(&m);
        if (split) m.sk = try forward.splitKernels(&k.hca);
        if (c.layers > c.moe.dense_layers) try m.moeBufs(c, rows);
        m.row = try m.buf(m.heads() * hidden * 2);
        m.rown = try m.buf(m.heads() * hidden * 2);
        m.logits = try m.buf(m.heads() * @as(usize, c.vocab) * 4);
        if (split) try halves.init(&m);
        return m;
    }

    /// The most rows a call takes through the head: a verify window's.
    pub fn heads(m: *const Model) usize {
        return @min(window_rows, m.rows);
    }

    /// Whether this process runs rank i's half: both without a peer.
    pub fn mine(m: *const Model, i: usize) bool {
        return if (m.peer) |p| p.rank == i else true;
    }

    /// The other rank's partial into its slot of `parts` (fp32 [2][count]): an in-place all-gather; none alone.
    pub fn gather(m: *const Model, parts: u64, count: usize) !void {
        const p = m.peer orelse return;
        try p.comm.allGather(parts + p.rank * count * 4, parts, count, .f32, m.s.handle);
    }

    /// Keep the separate sum for decode and verify; the rank backs of a longer call read the gathered slots.
    fn prepareZ(m: *const Model, k: forward.Kernels, n: usize, count: usize) !hca_cuda.Mixed {
        if (n > m.heads()) return .slots;
        try forward.sumZ(k, m.s, m.sb, count);
        return .{ .sum = m.sb.zsum };
    }

    /// The other rank's i32 words into its slot of `words` (i32 [2][count]): an in-place all-gather; none alone.
    pub fn gatherInts(m: *const Model, words: u64, count: usize) !void {
        const p = m.peer orelse return;
        try p.comm.allGather(words + p.rank * count * 4, words, count, .i32, m.s.handle);
    }

    /// After a synchronize: a failure of the peer's collectives so far (the transport's, not the stream's), none alone.
    pub fn checkPeer(m: *const Model) !void {
        if (m.peer) |p| try p.comm.check();
    }

    /// The DSA layers' latent rows on a pool of `count` pages from here on (streams open after this; none before).
    pub fn page(m: *Model, count: usize) !void {
        if (m.paging != null) return error.Paged;
        const c = &m.w.config;
        var layers: usize = 0;
        for (m.plan.layers[0..c.layers]) |l| layers += @intFromBool(l.attention == .dsa);
        m.paging = try Paging.init(m.gpa, m.d, layers, (@as(usize, c.mla.kv_lora) + c.mla.rope) * 2, count);
    }

    /// From here on each call writes `layers`' averaged streams for its rows, in that order (Taps); once a model.
    pub fn tap(m: *Model, layers: []const u32) !void {
        if (m.taps) |t| return if (t.same(layers)) {} else error.Tapped;
        var t = try Taps.init(layers, m.w.config.layers, m.w.config.hidden, 0);
        t.buf = try m.buf(m.rows * t.rowBytes());
        m.taps = t;
    }

    /// A stream's memory as a pool admits it (pages.layout): fixed at the model's positions, DSA rows on pages.
    pub fn layout(m: *const Model) core.kv_pool.Layout {
        return @import("pages.zig").layout(&m.w.config, &m.plan, m.store);
    }

    /// The pool's free pages shuffled (Paging.shuffle), so a stream's table is not a run.
    pub fn shufflePages(m: *Model, seed: u64) void {
        if (m.paging) |*pg| pg.shuffle(seed);
    }

    pub fn deinit(m: *Model) void {
        m.waiter.deinit();
        if (m.l2) |*p| p.deinit();
        if (m.paging) |*p| p.deinit();
        for (m.buffers.items) |*b| b.free();
        m.buffers.deinit(m.gpa);
        m.* = undefined;
    }

    /// The MoE half's rows for `rows` rows: every expert's plan, the owners' partials, the shared expert's halves.
    fn moeBufs(m: *Model, c: *const Config, rows: usize) !void {
        const mo = c.moe;
        const hidden: usize = c.hidden;
        const pairs = rows * mo.topk;
        const items = cuda.grouped.maxItems(pairs, mo.experts, cuda.experts.promptTile(.mxfp4));
        const ones = [2]f32{ 1, 1 };
        m.mb = .{
            .logits = try m.buf(rows * 2 * @as(usize, mo.experts) * 4),
            .ids = try m.buf(pairs * 4),
            .wts = try m.buf(pairs * 4),
            .own = try m.buf(pairs * 4),
            .wm = try m.buf(2 * pairs * 4),
            .lat = try m.buf(rows * @as(usize, mo.latent) * 2),
            .up = try m.buf(pairs * @as(usize, mo.inter) * (if (forward.routed_act_fp32) 4 else 2)),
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
        };
    }

    /// A stream's state for every layer, `store.positions` positions each (HCA's window keys and compressor on rings).
    pub fn open(m: *Model) !Stream {
        return m.openFor(m.store.positions);
    }

    /// A stream of up to `cap` positions (at most the model's): DSA rows on pool pages, the HCA ring rows it reaches.
    pub fn openFor(m: *Model, cap: usize) !Stream {
        const c = &m.w.config;
        if (cap == 0 or cap > m.store.positions) return error.StoreFull;
        var st: Stream = .{ .layers = try m.gpa.alloc(LayerState, c.layers), .cap = cap };
        errdefer m.close(&st);
        const p = cap;
        if (m.paging) |*pg| { // the pages of every position the stream may hold, their ids on the device
            st.table = try streamBuf(m, &st, Paging.pages(p) * 4);
            try pg.take(m.d, &st.lease, st.table, Paging.pages(p));
        }
        var j: usize = 0; // DSA layers so far
        for (st.layers, m.plan.layers[0..c.layers]) |*l, kind| {
            l.* = switch (kind.attention) {
                .hca => .{ .hca = .{ .store = try streamBuf(m, &st, (m.store.compressed() + m.store.windowRows(p)) * @as(usize, c.hca.head_dim) * 2), .st = try streamBuf(m, &st, m.store.stRows(p) * 2 * @as(usize, c.hca.head_dim) * 4) } },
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

    pub fn moeKernels(m: *const Model) forward.MoeKernels {
        const k = m.k;
        return .{ .moe = &k.moe, .glue = &k.glue, .ex = .{ .mxfp4 = &k.mx }, .plan = k.router, .tfq = if (k.tfq) |*t| t else null };
    }

    pub fn kernels(m: *const Model) forward.Kernels {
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
            try m.chunk(st, ids[at..][0..n], @intFromBool(n == ids.len - at), .prompt);
            at += n;
        }
    }

    /// A verify window's `ids` (at most `heads()`) in one call at the stream's next positions: each row's logits.
    pub fn feedWindow(m: *Model, st: *Stream, ids: []const u32) !void {
        return m.verifyRows(st, ids, false);
    }

    pub fn verifyRows(m: *Model, st: *Stream, ids: []const u32, half: bool) !void {
        if (ids.len == 0) return error.NoRows;
        if (ids.len > m.heads()) return error.WindowRows;
        if (st.len + ids.len > st.cap) return error.StoreFull;
        try m.chunk(st, ids, ids.len, halves.window(st, half));
    }

    /// The stream back to its first `len` positions: the next feed writes every row past them again.
    pub fn rewind(_: *const Model, st: *Stream, len: usize) !void {
        if (len > st.len) return error.RewindPast;
        st.len = len;
    }

    const Span = struct { st: *Stream, ids: []const u32, offset: usize = 0 };

    fn chunk(m: *Model, st: *Stream, ids: []const u32, logit_rows: usize, call: hca_local.Call) !void {
        const p0 = st.len;
        const local = try hca_local.choose(&m.w.config, ids.len, m.rows, m.store.width(), call, m.split, if (m.peer) |p| p.rank else null);
        try m.body(&.{.{ .st = st, .ids = ids }}, ids.len, local);
        if (m.prompt) |p| try p.rows(m, m.res[0], p0, ids.len);
        if (logit_rows != 0) try m.headFor(ids.len - logit_rows, logit_rows, call);
    }

    /// Both ranks check the complete set before either changes a stream or enters a layer.
    pub fn accepts(m: *const Model, group: *const Batch, streams: []const *Stream) bool {
        if (!m.batch_ffn or !m.split or m.prompt != null or group.len < 2 or group.len != streams.len or group.rows > m.rows) return false;
        for (group.parts(), streams) |p, st| {
            if (p.pos != st.len or p.n > m.heads() or p.n > st.cap -| st.len or (p.half and m.halves == null)) return false;
            for (group.tokens(p)) |id| if (id >= m.w.config.vocab) return false;
        }
        return true;
    }

    /// Run the layers together, leaving each window's residual rows for its own head.
    pub fn batchBody(m: *Model, group: *const Batch, streams: []const *Stream) !void {
        var spans: [Batch.max_windows]Span = undefined;
        for (group.parts(), streams, 0..) |p, st, i| spans[i] = .{ .st = st, .ids = group.tokens(p), .offset = p.offset };
        // Row splits belong to prompts. Each window keeps its own attention and head.
        try m.body(spans[0..group.len], group.rows, null);
    }

    fn body(m: *Model, spans: []const Span, n: usize, local: ?HcaPlan) !void {
        const c = &m.w.config;
        var k = m.kernels();
        if (m.split and n >= cuda.qmmf.prompt_rows) {
            if (m.bf16_prompt) |*lane| k.bf16_prompt = lane;
            if (m.bulk) |*b| k.bulk = b;
        }
        const s = m.s;
        const hidden: usize = c.hidden;
        const wide = hidden * c.hc.streams;
        if (m.w.half) |r| if (m.peer == null or m.peer.?.rank != r) return error.HalfExperts;
        try m.checkPeer();
        const ahead = if (m.l2 != null and l2pf.rowsPrefetch(n, m.heads())) &m.l2.? else null;
        const stride = hidden * 2;
        for (spans) |v| {
            for (v.ids, 0..) |id, r| {
                if (id >= c.vocab) return error.TokenOutOfVocab;
                try k.copy2d(s, m.w.embed + id * stride, stride, m.e + (v.offset + r) * stride, stride, stride, 1);
            }
            try m.k.index.hcaLists(s, m.store, v.st.len, v.ids.len, m.hb.tok + v.offset * m.store.width() * 4, m.hb.cnt + v.offset * 4);
        }
        for (0..m.w.layers.len) |li| {
            // Prefetch each site once per call, even when several windows fit in eight rows.
            for (spans) |v| try m.attend(k, v, li, local, if (v.offset == 0) ahead else null);
            try m.ffn(k, li, n, local, ahead);
            for (spans) |v| try m.leave(k, m.res[1], m.res[0], v, local);
            if (local != null or m.mine(0)) if (m.taps) |t| if (t.slot(li)) |j| {
                const r = hca_local.side(0, n, local);
                try m.k.dsp.tap(s, m.res[0] + r.first * wide * 2, wide * 2, t.buf + r.first * t.rowBytes() + j * hidden * 2, t.rowBytes(), r.count, hidden, c.hc.streams);
            };
        }
        if (local) |p| {
            // Rank 0 alone knows whether prompt_logprobs or its drafter reads them: both ranks always share every row.
            const comm = m.peer.?.comm;
            try hca_local.gather(comm, s.handle, m.res[0], wide * 2, p);
            if (m.taps) |t| try hca_local.gather(comm, s.handle, t.buf, t.rowBytes(), p);
        }
        if (ahead) |p| try p.join(s);
        if (m.taps) |*t| {
            // For a batch the caller distributes the taps by row offset, not by absolute position.
            t.start, t.rows = .{ if (spans.len == 1) spans[0].st.len else 0, n };
        }
        for (spans) |v| v.st.len += v.ids.len;
    }

    /// A sublayer's input rows from the streams `res`: the span's, with the other rank's gathered.
    fn enter(m: *Model, k: forward.Kernels, hy: weights.Hyper, res: u64, v: Span, local: ?HcaPlan) !void {
        const c = &m.w.config;
        const row = @as(usize, c.hidden) * 2;
        const r = hca_local.side(v.offset, v.ids.len, local);
        const at = r.first * row;
        try forward.mhcPre(k, m.s, c, hy, m.mixAt(r.first), res + at * c.hc.streams, m.h + at, r.count);
        if (local) |p| try hca_local.gather(m.peer.?.comm, m.s.handle, m.h, row, p);
    }

    /// The streams `res` after a sublayer's output, into `out`.
    fn leave(m: *Model, k: forward.Kernels, res: u64, out: u64, v: Span, local: ?HcaPlan) !void {
        const streams: usize = m.w.config.hc.streams;
        const r = hca_local.side(v.offset, v.ids.len, local);
        const at = r.first * m.w.config.hidden * 2;
        try forward.mhcPost(k, m.s, m.mixAt(r.first), m.x + at, res + at * streams, out + at * streams, r.count);
    }

    fn mixAt(m: *Model, offset: usize) forward.MhcBufs {
        var mix = m.mix;
        const streams: usize = m.w.config.hc.streams;
        mix.post += offset * streams * 4;
        mix.comb += offset * streams * streams * 4;
        return mix;
    }

    fn attend(m: *Model, k: forward.Kernels, v: Span, li: usize, local: ?HcaPlan, ahead: ?*const l2pf.L2pf) !void {
        const wl = &m.w.layers[li];
        const st = v.st;
        const ls = st.layers[li];
        const p0 = st.len;
        const n = v.ids.len;
        const offset = v.offset;
        const c = &m.w.config;
        const s = m.s;
        const hidden: usize = c.hidden;
        const start = offset * hidden * 2;
        const input = m.h + start;
        const output = m.x + start;
        const width = m.store.width();
        if (li == 0) {
            try forward.mhcBroadcast(k, s, c, wl.hyper[0], m.mixAt(offset), m.e + start, m.res[0] + start * c.hc.streams, input, n);
        } else {
            try m.enter(k, wl.hyper[0], m.res[0], v, local);
        }
        switch (ls) {
            .hca => |h| {
                var b = m.hb;
                b.tok += offset * width * 4;
                b.cnt += offset * 4;
                b.store = h.store;
                b.st = h.st;
                b.pos = m.posv + p0 * 4;
                b.block_pos = m.posv + state.blocks(p0, n).first * hca_cuda.hca.ratio * 4;
                const l: forward.Lists = .{ .w = width, .nch = hca_cuda.hca.chunks(@min(width, hca_cuda.hca.keys(p0 + n - 1))) };
                if (!m.split) {
                    try forward.hcaAttention(k, s, c, &wl.attention.hca, m.store, b, input, output, p0, n, l);
                } else split_hca: {
                    try forward.hcaShared(k, s, c, &wl.attention.hca, m.store, b, input, p0, n);
                    if (local) |p| {
                        try hca_local.finish(k, m.sk, s, c, &wl.attention.hca, b, m.hr[m.peer.?.rank], m.sb, output, l, p, null);
                        break :split_hca;
                    }
                    const zc = n * @as(usize, c.hca.head_dim) * hca_cuda.hca.vha_rank;
                    for (m.hr, 0..) |r, i| if (m.mine(i)) try forward.hcaRankFront(k, m.sk, s, c, &wl.attention.hca, b, r, m.sb, i, n, l);
                    if (ahead) |p| try p.fork(s, li, .a);
                    try m.gather(m.sb.zparts, zc);
                    const z = try m.prepareZ(k, n, zc);
                    for (m.hr, 0..) |r, i| if (m.mine(i)) try forward.hcaRankBack(k, m.sk, s, c, &wl.attention.hca, b, r, m.sb, z, i, n);
                    if (ahead) |p| try p.fork(s, li, .b);
                    try m.gather(m.sb.halves, n * @as(usize, c.hidden));
                    try forward.addRanks(k, s, c, m.sb, output, n);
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
                    try forward.dsaAttention(k, kx, s, c, &wl.attention.dsa, m.store.positions, b, input, output, p0, n);
                } else split_dsa: {
                    const own = forward.indexRows(n, if (m.peer) |p| p.rank else null, m.heads());
                    try forward.dsaShared(k, kx, s, c, &wl.attention.dsa, m.store.positions, b, input, p0, n, own);
                    if (dsa_local.choose(local, p0)) |p| {
                        try dsa_local.finish(k, kx, m.sk, s, c, &wl.attention.dsa, b, m.dr[m.peer.?.rank], m.sb, output, p);
                        break :split_dsa;
                    }
                    if (own.count < n) try m.gatherInts(b.picks, (n + 1) / 2 * window.topk);
                    if (own.count < n) try m.gatherInts(b.picked, (n + 1) / 2);
                    try forward.dsaLists(kx, s, b, n);
                    const zc = n * @as(usize, c.mla.value) * hca_cuda.hca.vha_rank;
                    for (m.dr, 0..) |r, i| if (m.mine(i)) try forward.dsaRankFront(k, m.sk, s, c, &wl.attention.dsa, b, r, m.sb, i, n);
                    if (ahead) |p| try p.fork(s, li, .a);
                    try m.gather(m.sb.zparts, zc);
                    const z = try m.prepareZ(k, n, zc);
                    for (m.dr, 0..) |r, i| if (m.mine(i)) try forward.dsaRankBack(k, m.sk, s, c, &wl.attention.dsa, b, r, m.sb, z, i, n);
                    if (ahead) |p| try p.fork(s, li, .b);
                    try m.gather(m.sb.halves, n * @as(usize, c.hidden));
                    try forward.addRanks(k, s, c, m.sb, output, n);
                }
            },
        }
        try m.leave(k, m.res[0], m.res[1], v, local);
        try m.enter(k, wl.hyper[1], m.res[1], v, local);
    }

    pub const ffn = @import("ffn.zig").run;

    /// The head buffers hold one window. Consume its logits or halves before the next head.
    pub fn head(m: *Model, st: *const Stream, offset: usize, logit_rows: usize, half: bool) !void {
        try m.headFor(offset, logit_rows, halves.window(st, half));
    }

    fn headFor(m: *Model, offset: usize, logit_rows: usize, call: hca_local.Call) !void {
        const c = &m.w.config;
        const s = m.s;
        const hidden: usize = c.hidden;
        const wide = hidden * c.hc.streams;
        // the rows' streams folded, normed, the head's fp32 logits, MultiMax in place
        const eps: f32 = @floatCast(c.eps);
        try m.k.mhc.head(s, m.res[0] + offset * wide * 2, m.w.fold_fnw, m.fold_scale, m.w.fold_base, m.row, .{ .rows = logit_rows }, eps, @floatCast(c.hc.eps));
        try m.k.norms.rms(s, m.row, .bf16, m.w.norm, m.rown, .bf16, logit_rows, hidden, eps);
        try halves.run(m, logit_rows, call);
    }

    /// The last fed row's MultiMax logits (a window's: its rows'), after the stream's work.
    pub fn readLogits(m: *Model, out: []f32) !void {
        try m.waiter.synchronize(m.s);
        try m.checkPeer();
        const v = DeviceBuffer{ .d = m.d, .ptr = m.logits, .len = out.len * 4, .borrowed = true };
        try v.download(0, std.mem.sliceAsBytes(out));
    }
};
