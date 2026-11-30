//! Kolibri 1.1 past the capacity on Metal (CUDA's indexed.zig): each indexed layer scores, picks, lists, attends.
const std = @import("std");
const mtl = @import("metal");
const core = @import("core");
const blocks = @import("metal_blocks");
const config = @import("config.zig");
const sparse = @import("sparse.zig");

const sr = blocks.sparse_rows_metal;

/// Query rows one scores launch takes (CUDA's prompt tile): the scores scratch holds one tile.
pub const tile_rows = 512;

/// Checks reading a forward's scores afterwards (every row) set this before the model opens: no tile scratch then.
pub var keep_scores = false;

/// Whether a model of `context` positions selects: past the capacity some row attends fewer than all its keys.
pub fn wanted(c: config.Config, context: usize) bool {
    return c.v11 and context > sparse.capacity(c);
}

pub const Sel = struct {
    roles: []core.sparse_topology.Entry,
    p: core.sparse_index.Policy,
    heads: usize,
    cap: usize,
    pipes: sr.Pipes,
    scores: mtl.Buffer, // a tile's scores f32 [tile, context] and counts i32 [tile] (keep_scores: every row's)
    counts: mtl.Buffer,
    top: mtl.Buffer, // a call's picks i32 [rows, topk] (positions past the sinks) and counts i32 [rows]
    picked: mtl.Buffer,
    list: mtl.Buffer, // a tile's lists i32 [tile, cap] and counts i32 [tile]; the mask rows are what attention reads
    lcounts: mtl.Buffer,

    /// From the config; ctl: a kernel control; policy: 1 a local key short, 2 a sink short, 3 local and sink swapped.
    pub fn init(m: anytype, ctl: u8, policy: u8) !Sel {
        const c = m.c;
        const roles = try sparse.roles(m.gpa, c);
        errdefer m.gpa.free(roles);
        var p = sparse.policy(c);
        switch (policy) {
            0 => {},
            1 => p.local -= 1,
            2 => p.sink -= 1,
            else => std.mem.swap(usize, &p.local, &p.sink),
        }
        const t: usize = @min(m.max_rows, tile_rows); // usize: @min with a comptime 512 is a u10
        const cap = sparse.capacity(c);
        const sr_rows = if (keep_scores) m.max_rows else t;
        var x: Sel = .{ .roles = roles, .p = p, .heads = try sparse.indexHeads(c), .cap = cap, .pipes = undefined, .scores = try m.buffer(sr_rows * m.context * 4), .counts = try m.buffer(sr_rows * 4), .top = try m.buffer(m.max_rows * p.topk * 4), .picked = try m.buffer(m.max_rows * 4), .list = try m.buffer(t * cap * 4), .lcounts = try m.buffer(t * 4) };
        x.pipes = try sr.Pipes.init(m.gpa, m.device, ctl);
        return x;
    }

    pub fn deinit(x: *Sel, gpa: std.mem.Allocator) void {
        x.pipes.deinit();
        gpa.free(x.roles);
    }

    /// The first of a call's n rows from p0 past the capacity (n: none).
    pub fn first(x: *const Sel, p0: usize, n: usize) usize {
        return @min(n, x.cap -| p0);
    }

    /// Layer i's rows past the capacity, a tile at a time; each list rewrites its row of the full layers' mask.
    pub fn rows(x: *const Sel, e: mtl.ComputeEncoder, m: anytype, i: usize, n: usize, mask: sr.Ref, keys: usize) !void {
        const from = x.first(m.p, n);
        if (from == n) return;
        const r = x.roles[i];
        const own = r.select_owner orelse return error.UnsettledSelectOwner;
        if (own != i and r.pool_owner == null) return error.SelectsOthersPicks; // reads another's picks: not wired
        const c = m.c;
        const qd = c.heads * c.head_dim;
        const k = x.p.topk;
        const sa: sr.ScoresArgs = .{ .ld = @intCast(m.context), .heads = @intCast(x.heads), .qs = @intCast(qd), .ks = @intCast(c.kv_heads * c.head_dim), .sink = @intCast(x.p.sink), .local = @intCast(x.p.local), .round_q = 1, .scale = @floatCast(x.p.scale) };
        const la: sr.ListArgs = .{ .k = @intCast(k), .sink = @intCast(x.p.sink), .local = @intCast(x.p.local), .cap = @intCast(x.cap), .keys = @intCast(keys) };
        var r0 = from;
        while (r0 < n) : (r0 += tile_rows) {
            const t = @min(tile_rows, n - r0);
            const pos: sr.Ref = .{ .buf = m.s.pos, .off = r0 * 4 };
            const top: sr.Ref = .{ .buf = x.top, .off = r0 * k * 4 };
            const picked: sr.Ref = .{ .buf = x.picked, .off = r0 * 4 };
            const at: usize = if (keep_scores) r0 else 0; // the scores' row: the call's, or the tile scratch's first
            const scores: sr.Ref = .{ .buf = x.scores, .off = at * m.context * 4 };
            const counts: sr.Ref = .{ .buf = x.counts, .off = at * 4 };
            try x.pipes.scores(e, .{ .buf = m.s.q, .off = r0 * qd * 2 }, .{ .buf = m.k[r.index_key_owner.?] }, pos, scores, counts, t, sa);
            e.barrier();
            try x.pipes.topk(e, scores, counts, top, picked, t, .{ .ld = @intCast(m.context), .k = @intCast(k) });
            e.barrier();
            try x.pipes.lists(e, pos, top, picked, .{ .buf = x.list }, .{ .buf = x.lcounts }, .{ .buf = mask.buf, .off = mask.off + r0 * keys }, t, la);
            e.barrier();
        }
    }
};
