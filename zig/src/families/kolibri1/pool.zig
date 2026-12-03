//! Kolibri 1.1 past index_pool_size: block summaries per key owner, each indexer's pool of 1,024 blocks (T2 L124-149).
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const fwd = @import("forward.zig");
const config = @import("config.zig");

const sp = cuda.sparse_pool;
const sr = cuda.sparse_rows;

/// A ring row's or a summary's bytes: sparse_pool's dim in bf16, the width the kernels and kept states use.
pub const row_bytes = sp.dim * 2;
const Entry = core.sparse_topology.Entry;

/// Ring rows a stream keeps of a key owner's newest keys as written (a test may keep every position).
pub var ring_rows_override: ?usize = null;

/// The open block plus a verify window's rows, in whole blocks: rejected rows never overwrite a kept open-block key.
pub fn ringRows(block: usize) usize {
    return (block + @import("context.zig").reserve + block - 1) / block * block;
}

/// Whether a model of `context` positions has queries past one scoring stage: index_pool_size (config, T2 L130).
pub fn wanted(c: config.Config, context: usize) bool {
    return c.v11 and context > c.index.pool;
}

/// Blocks a first stage keeps: index_pool_size / index_compression (T2 L146), 1,024 for Kolibri 1.1.
pub fn keptBlocks(c: config.Config) usize {
    return c.index.pool / c.index.compression;
}

pub const Pool = struct {
    kernels: sp.SparsePool = undefined,
    block: usize,
    kb: usize,
    ring_rows: usize,
    blocks_a_slot: usize,
    owned: [config.max_layers]bool = @splat(false), // a key owner whose keys some indexer summarises
    ring: [config.max_layers]u64 = @splat(0), // a key owner's newest keys as written, bf16 [slots, ring_rows, 128]
    sums: [config.max_layers]u64 = @splat(0), // its summaries, bf16 [slots, blocks_a_slot, 128] (NVFP4 values)
    picks: [config.max_layers]u64 = @splat(0), // an indexer's blocks a row, i32 [max_rows, kb], then counts [max_rows]
    counts: [config.max_layers]u64 = @splat(0),
    last: u64 = 0, // each row's last complete block, i32 [max_rows] (written with the summaries)

    /// Stores for every key owner an indexer reads, picks for every indexer (index_layers), counted when planned.
    pub fn init(m: *fwd.Model, roles: []const Entry) !Pool {
        const c = m.c;
        const block = c.index.compression;
        if (c.head_dim != sp.dim) return error.UnsupportedPool; // config refuses a partial block by name
        var x: Pool = .{ .block = block, .kb = keptBlocks(c), .ring_rows = ring_rows_override orelse ringRows(block), .blocks_a_slot = (m.context + block - 1) / block };
        const slots = m.slotCap();
        for (roles, 0..) |e, i| if (e.pool_owner != null and e.pool_owner.? == i) {
            const o = e.index_key_owner orelse return error.UnsettledKeyOwner;
            if (!x.owned[o]) {
                x.owned[o] = true;
                x.ring[o] = try m.alloc(slots * x.ring_rows * row_bytes);
                x.sums[o] = try m.alloc(slots * x.blocks_a_slot * row_bytes);
            }
            x.picks[i] = try m.alloc(m.max_rows * x.kb * 4);
            x.counts[i] = try m.alloc(m.max_rows * 4);
        };
        x.last = try m.alloc(m.max_rows * 4);
        if (m.planned == null) x.kernels = try sp.SparsePool.load(m.d);
        return x;
    }

    pub fn deinit(x: *Pool, m: *const fwd.Model) void {
        if (m.planned == null) x.kernels.unload();
    }

    fn store(x: *const Pool, owner: usize) sp.Store {
        return .{ .ring = x.ring[owner], .sums = x.sums[owner], .ring_rows = x.ring_rows, .blocks = x.blocks_a_slot, .block = x.block };
    }

    /// Layer i's n new rows kn (normed K before NVFP4: T2 L134 averages the keys the indexer gets, L332 rounds later).
    pub fn write(x: *const Pool, s: cuda.Stream, m: *const fwd.Model, i: usize, n: usize, kn: u64) !void {
        if (!x.owned[i]) return;
        try x.kernels.write(s, .{ .k = kn, .ks = m.c.kv_heads * m.c.head_dim, .pos = m.s.pos, .slots = m.s.slot, .rows = n, .last = x.last }, x.store(i));
    }

    /// Indexer i's rows: its best kb closed blocks of owner o (T2 L138-146; the open block never wins, is local).
    pub fn select(x: *const Pool, s: cuda.Stream, m: *const fwd.Model, ix: anytype, i: usize, o: usize, r0: usize, t: usize) !void {
        const c = m.c;
        const qrow = c.heads * c.head_dim * 2;
        const cache: sr.Cache = .{ .k = x.sums[o], .ks = sp.dim, .ctx = x.blocks_a_slot };
        const sh: sr.Scores = .{ .rows = t, .h = ix.heads, .qs = c.heads * c.head_dim, .ld = x.blocks_a_slot, .sink = 0, .local = 0, .scale = @floatCast(ix.p.scale), .round_q = true };
        try ix.rows.runScores(s, m.s.q + r0 * qrow, cache, x.last + r0 * 4, m.s.slot + r0 * 4, ix.scores, ix.counts, sh);
        try ix.topk.run(s, ix.scores, ix.counts, x.picks[i] + r0 * x.kb * 4, x.counts[i] + r0 * 4, .{ .rows = t, .ld = x.blocks_a_slot, .k = x.kb });
    }

    /// Layer i's rows: pool `from`'s tokens scored on `keys`, top-k as positions - sink (T2 L160-170, tf_index_lists).
    pub fn fine(x: *const Pool, s: cuda.Stream, m: *const fwd.Model, ix: anytype, from: usize, keys: sr.Cache, top: u64, picked: u64, r0: usize, t: usize) !void {
        const c = m.c;
        const qrow = c.heads * c.head_dim * 2;
        const P = x.kb * x.block;
        const pool: sp.Pool = .{ .blocks = x.picks[from] + r0 * x.kb * 4, .picked = x.counts[from] + r0 * 4, .kb = x.kb, .block = x.block, .sink = ix.p.sink, .local = ix.p.local };
        const sh: sr.Scores = .{ .rows = t, .h = ix.heads, .qs = c.heads * c.head_dim, .ld = P, .sink = ix.p.sink, .local = ix.p.local, .scale = @floatCast(ix.p.scale), .round_q = true };
        try x.kernels.runScores(s, m.s.q + r0 * qrow, keys, m.s.pos + r0 * 4, m.s.slot + r0 * 4, pool, ix.scores, ix.counts, sh);
        try ix.topk.run(s, ix.scores, ix.counts, top, picked, .{ .rows = t, .ld = P, .k = ix.p.topk });
        try x.kernels.runPositions(s, top, picked, ix.p.topk, pool, t);
    }
};

test "kolibri1_1 pool ring: 32 rows; a verify from 16,389 keeping one row leaves the open block's 16,384..16,389 intact" {
    const r = ringRows(16);
    try std.testing.expectEqual(@as(usize, 32), r);
    for (16390..16390 + @import("context.zig").reserve) |rejected| for (16384..16390) |kept| {
        try std.testing.expect(rejected % r != kept % r);
    };
}
