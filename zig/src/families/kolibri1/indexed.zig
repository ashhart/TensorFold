//! Kolibri 1.1's indexed layers past the capacity: every indexed layer scores, picks and attends its own list.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const fwd = @import("forward.zig");
const config = @import("config.zig");
const sparse = @import("sparse.zig");
const audit = @import("audit.zig");
const pool_ = @import("pool.zig");

const sr = cuda.sparse_rows;
const Entry = core.sparse_topology.Entry;

/// Query rows a scoring or attention launch takes: a prompt chunk goes through in tiles of these.
pub const tile_rows = 512;

/// Whether a model of `context` positions needs selection: past the capacity some row attends fewer than all keys.
pub fn wanted(c: config.Config, context: usize) bool {
    return c.v11 and context > sparse.capacity(c);
}

/// Whether a row at `p0` sees more keys than the indexed capacity (no index: never).
pub fn pastCap(m: *const fwd.Model, p0: usize) bool {
    return if (m.ix) |x| p0 + 1 > x.cap else false;
}

/// Batch rows [from, to) whose positions see more keys than the capacity: they attend their owner's list.
pub const Range = struct { from: usize, to: usize };

/// A call's rows: `dense` when a row sees at most the capacity (slice A's every-key attention); the rows past it.
pub const Split = struct {
    dense: bool = true,
    past: [fwd.round_rows]Range = undefined,
    ranges: usize = 0,

    /// A graph replays one split: every row under the capacity, every row past it, or (mixed) no graph.
    pub const Mode = enum(u8) { dense, past, mixed };

    pub fn mode(p: *const Split) Mode {
        if (p.ranges == 0) return .dense;
        return if (p.dense) .mixed else .past;
    }

    /// One row, as a step graph holds it: under the capacity or past it.
    pub fn lone(past: bool) Split {
        var p: Split = .{ .dense = !past };
        if (past) p.add(0, 1);
        return p;
    }

    fn add(p: *Split, from: usize, to: usize) void {
        if (p.ranges > 0 and p.past[p.ranges - 1].to == from) { // one range when every row is past: a graph's shape
            p.past[p.ranges - 1].to = to;
            return;
        }
        p.past[p.ranges] = .{ .from = from, .to = to };
        p.ranges += 1;
    }

    /// Row j of a chain sits at p0 + j and sees p0 + j + 1 keys: past the capacity from j = cap - p0 on.
    pub fn of(cap: usize, chains: []const fwd.Chain) !Split {
        if (chains.len > fwd.round_rows) return error.TooManyStreams;
        var p: Split = .{ .dense = false };
        var at: usize = 0;
        for (chains) |ch| {
            const n = ch.tokens.len;
            const under = if (cap > ch.p0) @min(cap - ch.p0, n) else 0;
            if (under > 0) p.dense = true;
            if (under < n) p.add(at + under, at + n);
            at += n;
        }
        return p;
    }
};

/// Whether layer i scores and picks: an indexer, or a reindexer rescoring its indexer's pool (pool reuse).
pub fn scores(e: Entry, i: usize) bool {
    return e.select_owner != null and (e.select_owner.? == i or e.pool_owner != null);
}

/// The pool layer i reads past index_pool_size, and whether it selects that pool itself; an unset owner is refused.
pub fn poolRead(e: Entry, i: usize) error{UnsettledPoolOwner}!struct { owner: u32, selects: bool } {
    const owner = e.pool_owner orelse return error.UnsettledPoolOwner;
    return .{ .owner = owner, .selects = owner == i };
}

/// Checks that read a forward's picks afterwards (every row, every scoring layer) set this before the model opens.
pub var keep_picks = false;

pub const Indexed = struct {
    roles: []Entry,
    p: core.sparse_index.Policy,
    heads: usize,
    cap: usize,
    rows: sr.SparseRows,
    topk: cuda.topk_rows.TopkRows,
    att: cuda.sparse_attention.SparseAttention,
    top: [config.max_layers]u64 = @splat(0), // a scoring layer's picks, i32 [rows, topk] (positions past sinks)
    picked: [config.max_layers]u64 = @splat(0), // a scoring layer's pick counts, i32 [rows]
    // its picks kept for every row (max_rows), else a tile's (tile_rows)
    whole: [config.max_layers]bool = @splat(false),
    scores: u64 = 0, // a tile's scores, f32 [tile_rows, context], then their counts i32 [tile_rows]
    counts: u64 = 0,
    list: u64 = 0, // a tile's lists, i32 [tile_rows, hk, cap], and counts i32 [tile_rows, hk]
    lcounts: u64 = 0,
    now: Split = .{}, // the staged call's rows: set by `stage`, or by a step graph's capture
    pool: ?pool_.Pool = null, // past index_pool_size: block summaries and each indexer's pool of blocks

    /// Roles from the config, the kernels, and buffers through `alloc` (a plan counts them, nothing allocated).
    pub fn init(m: *fwd.Model) !Indexed {
        const c = m.c;
        const roles = try sparse.roles(m.gpa, c);
        errdefer m.gpa.free(roles);
        var x: Indexed = .{ .roles = roles, .p = sparse.policy(c), .heads = try sparse.indexHeads(c), .cap = sparse.capacity(c), .rows = undefined, .topk = undefined, .att = undefined };
        const rows = m.max_rows;
        const t: usize = @min(rows, tile_rows); // usize: @min with a comptime 512 is a u10, and t * 4 wrapped
        // a layer's picks live until its lists: a tile within its own layer, or every row when a later layer lists them
        var shared: ?[2]u64 = null; // layers that score and list tile by tile share one tile's pair
        for (roles, 0..) |e, i| if (scores(e, i)) {
            var read = keep_picks;
            for (roles[i + 1 ..], i + 1..) |f, j| read = read or (f.select_owner != null and f.select_owner.? == i and !scores(f, j));
            if (!read) {
                if (shared == null) shared = .{ try m.alloc(t * x.p.topk * 4), try m.alloc(t * 4) };
                x.top[i] = shared.?[0];
                x.picked[i] = shared.?[1];
                continue;
            }
            x.whole[i] = true;
            x.top[i] = try m.alloc(rows * x.p.topk * 4);
            x.picked[i] = try m.alloc(rows * 4);
        };
        const blocks = (m.context + c.index.compression - 1) / c.index.compression; // a slot's summaries (pool.zig)
        // with the pool a tile scores blocks or the pool's tokens (pool.select, pool.fine), else every key
        const width = if (pool_.wanted(c, m.context)) @max(blocks, pool_.keptBlocks(c) * c.index.compression) else m.context;
        x.scores = try m.alloc(t * width * 4);
        x.counts = try m.alloc(t * 4);
        x.list = try m.alloc(t * c.kv_heads * x.cap * 4);
        x.lcounts = try m.alloc(t * c.kv_heads * 4);
        if (pool_.wanted(c, m.context)) x.pool = try pool_.Pool.init(m, roles);
        errdefer if (x.pool) |*p| p.deinit(m);
        if (m.planned != null) return x;
        x.rows = try sr.SparseRows.load(m.d);
        errdefer x.rows.unload();
        x.topk = try cuda.topk_rows.TopkRows.load(m.d);
        errdefer x.topk.unload();
        x.att = try cuda.sparse_attention.SparseAttention.load(m.d);
        return x;
    }

    pub fn deinit(x: *Indexed, m: *const fwd.Model) void {
        if (m.planned == null) {
            x.att.unload();
            x.topk.unload();
            x.rows.unload();
        }
        if (x.pool) |*p| p.deinit(m);
        m.gpa.free(x.roles);
    }

    /// Layer `layer`'s cache as the row kernels read it: linear [slots, context, hk, d] or the paged arena.
    fn cache(m: *const fwd.Model, layer: usize) sr.Cache {
        const ks = m.c.kv_heads * m.c.head_dim;
        if (!m.paged) return .{ .k = m.k[layer], .ks = ks, .ctx = m.context };
        return .{ .k = m.k[layer], .ks = ks, .ctx = m.context, .table = m.table, .stride = m.perSlot(), .tokens = fwd.page_tokens };
    }

    /// Rows a full layer's K holds: the arena's pages, or every slot's context.
    fn cacheRows(m: *const fwd.Model) usize {
        return if (m.paged) m.pages * fwd.page_tokens else m.slots * m.context;
    }

    /// Indexed layer i's rows past the capacity (K and V cached): it scores and picks; its lists attend into m.s.att.
    pub fn attend(x: *const Indexed, s: cuda.Stream, m: *const fwd.Model, i: usize, scale: f32) !void {
        for (x.now.past[0..x.now.ranges]) |r| try x.range(s, m, i, r, scale);
    }

    /// Rows [r.from, r.to), scratch a tile: to index_pool_size one stage, past it two (pick).
    fn range(x: *const Indexed, s: cuda.Stream, m: *const fwd.Model, i: usize, r: Range, scale: f32) !void {
        const e = x.roles[i];
        const own = e.select_owner orelse return error.UnsettledSelectOwner;
        const k = x.p.topk;
        var r0: usize = r.from;
        const from = if (scores(e, i)) i else own;
        if (from == i and !x.whole[i]) { // a tile at a time: its picks go from top-k to its lists while still in L2
            while (r0 < r.to) : (r0 += tile_rows) try x.tile(s, m, i, r0, @min(tile_rows, r.to - r0), 0, scale);
            return;
        }
        if (from == i) while (r0 < r.to) : (r0 += tile_rows) {
            const t: usize = @min(tile_rows, r.to - r0);
            try x.pick(s, m, i, r0, t, x.top[i] + r0 * k * 4, x.picked[i] + r0 * 4);
        };
        r0 = r.from;
        while (r0 < r.to) : (r0 += tile_rows) try x.tile(s, m, i, r0, @min(tile_rows, r.to - r0), r0, scale);
    }

    /// Rows [r0, r0 + t) of scoring layer i into top, picked: one stage over every key, or past index_pool_size two.
    fn pick(x: *const Indexed, s: cuda.Stream, m: *const fwd.Model, i: usize, r0: usize, t: usize, top: u64, picked: u64) !void {
        const c = m.c;
        const e = x.roles[i];
        const keys = e.index_key_owner orelse return error.UnsettledKeyOwner;
        if (x.pool) |*p| {
            const read = try poolRead(e, i);
            if (read.selects) try p.select(s, m, x, i, keys, r0, t); // its own pool (T2 L184-185)
            try p.fine(s, m, x, read.owner, cache(m, keys), top, picked, r0, t);
        } else {
            // round_q: routing queries as NVFP4, as the reference (kolibri1_1 L162 @3df5bbbfa2)
            const sh: sr.Scores = .{ .rows = t, .h = x.heads, .qs = c.heads * c.head_dim, .ld = m.context, .sink = x.p.sink, .local = x.p.local, .scale = @floatCast(x.p.scale), .round_q = true };
            try x.rows.runScores(s, m.s.q + r0 * c.heads * c.head_dim * 2, cache(m, keys), m.s.pos + r0 * 4, m.s.slot + r0 * 4, x.scores, x.counts, sh);
            try x.topk.run(s, x.scores, x.counts, top, picked, .{ .rows = t, .ld = m.context, .k = x.p.topk });
        }
        audit.note(.index_scores, t);
    }

    /// Rows [r0, r0 + t): picked here when its layer picks a tile at a time, listed from picks row `at`, attended.
    fn tile(x: *const Indexed, s: cuda.Stream, m: *const fwd.Model, i: usize, r0: usize, t: usize, at: usize, scale: f32) !void {
        const c = m.c;
        const e = x.roles[i];
        const own = e.select_owner orelse return error.UnsettledSelectOwner;
        const from = if (scores(e, i)) i else own;
        const h = c.heads;
        const hk = c.kv_heads;
        const qrow = h * c.head_dim * 2;
        const k = x.p.topk;
        if (from == i and !x.whole[i]) try x.pick(s, m, i, r0, t, x.top[i], x.picked[i]);
        const l: sr.Lists = .{ .rows = t, .k = k, .sink = x.p.sink, .local = x.p.local, .hk = hk, .cap = x.cap };
        try x.rows.runLists(s, m.s.pos + r0 * 4, m.s.slot + r0 * 4, x.top[from] + at * k * 4, x.picked[from] + at * 4, cache(m, e.kv_owner), x.list, x.lcounts, l);
        const sh: cuda.sparse_attention.Shape = .{ .rows = t, .h = h, .hk = hk, .cap = x.cap, .keys = cacheRows(m), .stride = hk * c.head_dim, .scale = scale };
        try x.att.run(s, m.s.q + r0 * qrow, m.k[e.kv_owner], m.v[e.kv_owner], x.list, x.lcounts, m.s.att + r0 * qrow, sh);
        audit.note(.attn_sparse, t);
    }
};

test "kolibri1_1 indexed: a 512-row tile's buffers and the pool's are counted in full at 8,192 rows and 17,408 positions" {
    var why: config.Why = .{};
    var m: fwd.Model = undefined;
    m.c = try config.parse(std.testing.allocator, config.kolibri11.pinned, &why);
    m.gpa = std.testing.allocator;
    m.max_rows = 8192;
    m.context = 17408;
    m.planned = 0;
    m.paged = false;
    m.slots = 1;
    const x = try Indexed.init(&m);
    defer m.gpa.free(x.roles);
    // every indexed layer scores and lists its own picks a tile at a time: one tile's pick buffers for all ten
    const t: usize = tile_rows;
    // past 16,384: a 32-row ring and 1,088 summaries for key owners 4, 19, 29; 1,024 blocks a row for 4, 14, 19, 29
    const pool = 3 * (32 * 128 * 2 + 1088 * 128 * 2) + 4 * (8192 * 1024 * 4 + 8192 * 4) + 8192 * 4;
    const want = (t * 2048 * 4 + t * 4) + t * 16384 * 4 + t * 4 + t * 4 * 2184 * 4 + t * 4 * 4 + pool; // 16,384 wide
    try std.testing.expectEqual(want, m.planned.?);
    for (0..m.c.layers) |i| try std.testing.expect(!x.whole[i]);
    keep_picks = true; // a check reading every row's picks afterwards: each scoring layer keeps its own
    defer keep_picks = false;
    m.planned = 0;
    const y = try Indexed.init(&m);
    defer m.gpa.free(y.roles);
    try std.testing.expectEqual(10 * (8192 * 2048 * 4 + 8192 * 4) + want - (t * 2048 * 4 + t * 4), m.planned.?);
}

test "kolibri1_1 split: rows under 2,184 keys attend every key, rows past it their lists, by position" {
    const cap = 2184;
    const ids: [2184]u32 = @splat(0);
    const straddle = try Split.of(cap, &.{.{ .slot = 0, .p0 = 2000, .tokens = ids[0..300] }});
    try std.testing.expect(straddle.dense and straddle.ranges == 1 and straddle.mode() == .mixed);
    try std.testing.expectEqual(Range{ .from = 184, .to = 300 }, straddle.past[0]); // row 184 sits at 2,184: 2,185 keys
    const under = try Split.of(cap, &.{.{ .slot = 0, .p0 = 0, .tokens = ids[0..cap] }}); // the last row sees 2,184
    try std.testing.expect(under.mode() == .dense);
    const round = try Split.of(cap, &.{
        .{ .slot = 0, .p0 = 0, .tokens = ids[0..5] },
        .{ .slot = 1, .p0 = 3000, .tokens = ids[0..2] },
        .{ .slot = 2, .p0 = 2183, .tokens = ids[0..3] },
    });
    try std.testing.expect(round.mode() == .mixed and round.ranges == 2);
    try std.testing.expectEqual(Range{ .from = 5, .to = 7 }, round.past[0]);
    try std.testing.expectEqual(Range{ .from = 8, .to = 10 }, round.past[1]);
    const past = try Split.of(cap, &.{ .{ .slot = 0, .p0 = 3000, .tokens = ids[0..2] }, .{ .slot = 1, .p0 = cap, .tokens = ids[0..3] } });
    try std.testing.expect(past.mode() == .past and past.ranges == 1);
    try std.testing.expectEqual(Range{ .from = 0, .to = 5 }, past.past[0]); // one range: any chain lengths
    try std.testing.expect(Split.lone(true).mode() == .past and Split.lone(false).mode() == .dense);
}

test "kolibri1_1 indexed: a scoring layer with no pool owner is refused by name, not unwrapped" {
    try std.testing.expectError(error.UnsettledPoolOwner, poolRead(.{ .kv_owner = 4, .select_owner = 4, .index_key_owner = 4 }, 4));
    const own = try poolRead(.{ .kv_owner = 4, .select_owner = 4, .pool_owner = 4, .index_key_owner = 4 }, 4);
    try std.testing.expect(own.selects and own.owner == 4);
    const reuse = try poolRead(.{ .kv_owner = 14, .select_owner = 4, .pool_owner = 4, .index_key_owner = 4 }, 14);
    try std.testing.expect(!reuse.selects and reuse.owner == 4);
}
