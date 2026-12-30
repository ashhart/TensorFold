//! TF_GLM_KV4=tfq4.5: latent rows as TFQ v6 tiles over the ranks, the newest `reach` a row sees in bf16, all turned.
const std = @import("std");
const cuda = @import("cuda");
const dsa_block = @import("cuda_dsa_block.zig");
const fw = @import("cuda_forward.zig");
const glue = @import("cuda_glue.zig");
const key_ranks = @import("cuda_key_ranks.zig");
const kv_ranks = @import("cuda_kv_ranks.zig");
const kvt = @import("cuda_kvt.zig");
const latent = @import("cuda_latent.zig");
const Config = @import("config.zig").Config;
const Use = kv_ranks.Use;
const mla = cuda.mla;

/// Keys a row reads in bf16, itself the last: by distance alone, so no window's cut or draft changes what it reads.
pub const reach = 64;
/// Positions a layer's ring of bf16 rows holds: those the next window reads, and a window.
const ring_rows = reach + fw.window_rows;
const row_bytes = kvt.width * 2;
/// Rows one attention takes: its partials fit the room of the calls this one stands for (state.partialRows).
const prompt_rows = 512;
const window_part = 16;

const cint = kv_ranks.cint;
const launch = kv_ranks.launch;

/// A Buffers' part, in kv_ranks.Room.
pub const Room = struct {
    keys: key_ranks.Room,
    buf: cuda.DeviceBuffer,
    ring: cuda.DeviceBuffer, // bf16 [layers][ring_rows][row], position p at p % ring_rows: the prompt buffers' own, lent to a decode's
    far: u64, // i32 [rows]: a row's keys past its reach
    near: u64, // i32 [rows][reach]
    near_counts: u64, // i32 [rows]
    own_counts: u64, // i32 [rows]: the second cycle's own keys
    sent: u64, // a prompt's: the ranks' stored rows [world][a share][kvt.row_bytes]
    stage: u64, // a prompt's: bf16 [1 + looped layers][reach + rows][row], the rows before the chunk and its own
    caches: ?cuda.HostBuffer, // a decode's: u64 [layers], where each layer's stored rows lie

    pub fn init(d: *const cuda.Driver, c: *const Config, rows: usize, prefill: bool, capacity: usize, world: usize) !?Room {
        if (!c.kvt) return null;
        const lists = std.mem.alignForward(usize, rows * (3 + reach) * 4, 256);
        const shares = if (prefill) std.mem.alignForward(usize, world * shareRows(rows, world) * kvt.row_bytes, 256) else 0;
        const stage = if (prefill) (1 + @as(usize, c.loop.body)) * (reach + rows) * row_bytes else 0;
        var buf = try cuda.DeviceBuffer.alloc(d, lists + shares + stage);
        errdefer buf.free();
        var ring: cuda.DeviceBuffer = if (prefill) try .alloc(d, @as(usize, c.layers) * ring_rows * row_bytes) else .{ .d = d, .ptr = 0, .len = 0, .borrowed = true };
        errdefer ring.free();
        var caches: ?cuda.HostBuffer = null;
        if (!prefill) {
            caches = try cuda.HostBuffer.allocMapped(d, @as(usize, c.layers) * 8);
            @memset(caches.?.slice(u64), 0);
        }
        errdefer if (caches) |*x| x.free();
        const p = buf.ptr;
        return .{ .keys = try .init(d, rows, capacity, world), .buf = buf, .ring = ring, .far = p, .near_counts = p + rows * 4, .own_counts = p + rows * 8, .near = p + rows * 12, .sent = p + lists, .stage = p + lists + shares, .caches = caches };
    }

    pub fn lend(from: *const Room, to: *Room) void {
        to.ring = .{ .d = from.ring.d, .ptr = from.ring.ptr, .len = from.ring.len, .borrowed = true };
    }

    pub fn free(r: *Room) void {
        if (r.caches) |*x| x.free();
        r.keys.buf.free();
        r.ring.free();
        r.buf.free();
    }

    fn prompt(r: *const Room) bool {
        return r.caches == null;
    }

    fn part(r: *const Room) usize {
        return if (r.prompt()) prompt_rows else window_part;
    }

    /// Where layer `u.layer`'s newest bf16 rows lie: a chunk's stage, or the ring.
    fn newest(r: *const Room, u: *const Use) u64 {
        if (r.prompt()) return r.stage + u.slot * (reach + u.room.rows) * row_bytes;
        return r.ring.ptr + u.layer * ring_rows * row_bytes;
    }
};

/// Rows of a chunk of `rows` a rank has room for: the most any stores, whole 16 bytes of them.
fn shareRows(rows: usize, world: usize) usize {
    return std.mem.alignForward(usize, (rows + world - 1) / world, 2);
}

/// Positions [at, at + n) as the ring's runs: its rows from `row` on, `len` of them.
fn ringRuns(at: usize, n: usize) [2]struct { row: usize, len: usize } {
    const row = at % ring_rows;
    const len = @min(n, ring_rows - row);
    return .{ .{ .row = row, .len = len }, .{ .row = 0, .len = n - len } };
}

/// The window's latent rows, turned already (s.lat): into the ring, and a prompt chunk's into the cache as stored.
pub fn write(u: *const Use, set: glue.Set, stream: cuda.Stream, l: dsa_block.Layer, c: dsa_block.Caches, s: dsa_block.Scratch, pos: u64, rows: usize) !void {
    const room = &u.room.kvt.?;
    if (!l.turned or l.row() != kvt.width or room.ring.len == 0) return error.BadWindow;
    try dsa_block.ropeKeys(set, stream, l, s, pos, rows);
    const ring = room.ring.ptr + u.layer * ring_rows * row_bytes;
    var kept: usize = rows; // into the ring: the newest
    if (room.prompt()) {
        const stage = room.newest(u);
        const back: usize = @min(reach, u.at); // its own type would be as narrow as reach
        var to = stage + (reach - back) * row_bytes;
        for (ringRuns(u.at - back, back)) |x| {
            try kv_ranks.copy(stream, to, ring + x.row * row_bytes, x.len * row_bytes);
            to += x.len * row_bytes;
        }
        try kv_ranks.copy(stream, to, s.lat, rows * row_bytes);
        const k = set.kvt.?;
        const each = shareRows(rows, u.world);
        for (0..u.world) |r| if ((u.from == .local or r == u.rank) and r < rows) // rows r, r + world, .. are rank r's to store
            try k.store(stream, .{ .src = stage, .ring = reach + rows, .first = reach + r, .step = u.world, .each = (rows - r + u.world - 1) / u.world }, 1, room.sent + r * each * u.row, 0, 0);
        if (u.from == .nccl) try u.exchange(stream, room.sent, each * u.row);
        try launch(k.weave, stream, rows, 64, .{ room.sent, u.win, cint(each), cint(u.world) });
        try launch(u.k.store, stream, rows, 64, .{ u.win, c.lc, pos, cint(u.row / 4), cint(u.rank), cint(u.world), cint(kv_ranks.head) });
        kept = @min(rows, ring_rows);
    }
    var from = s.lat + (rows - kept) * row_bytes;
    for (ringRuns(u.at + rows - kept, kept)) |x| {
        try kv_ranks.copy(stream, ring + x.row * row_bytes, from, x.len * row_bytes);
        from += x.len * row_bytes;
    }
}

/// A run of a window's rows this rank stores: from position `at`, `step` apart, `n`, in its cache from `row` on.
const Run = struct { at: usize, step: usize, n: usize, row: usize };
fn ownRuns(at: usize, rows: usize, rank: usize, world: usize) [2]Run {
    const end = at + rows;
    const first = @max(at, kv_ranks.head);
    const p = first + (rank + world - (first - kv_ranks.head) % world) % world;
    return .{
        .{ .at = at, .step = 1, .n = @min(end, kv_ranks.head) -| at, .row = at },
        .{ .at = p, .step = world, .n = if (p < end) (end - 1 - p) / world + 1 else 0, .row = kv_ranks.head + (p - kv_ranks.head) / world },
    };
}

/// A decode window's rows of every layer from the ring into this rank's caches, after its last layer.
pub fn finish(f: *const fw.Forward, r: fw.Rank, rows: usize) !void {
    if (r.b.prefill) return;
    const room = &r.b.kv_ranks.?.kvt.?;
    const caches = r.st.caches;
    const table = room.caches.?.slice(u64)[0..caches.len];
    for (table, caches) |at, x| if (at != x.lc) {
        try f.stream.synchronize(); // an earlier window's launches read it
        for (table, caches) |*to, y| to.* = y.lc;
        break;
    };
    for (ownRuns(r.st.pos, rows, r.w.share.rank, r.w.share.world)) |x| if (x.n > 0)
        try f.m.kvt.?.store(f.stream, .{ .src = room.ring.ptr, .ring = ring_rows, .first = x.at, .step = x.step, .each = x.n }, caches.len, 0, try room.caches.?.device(), x.row);
}

/// dsa_block.attend's attention once the rows are written and the queries roped: `v` at the window's first row.
pub fn attend(u: *const Use, k: dsa_block.Kernels, stream: cuda.Stream, l: dsa_block.Layer, c: dsa_block.Caches, v: dsa_block.Scratch, rows: usize, pos: u64, host_pos: usize) !void {
    const room = &u.room.kvt.?;
    const dense = dsa_block.denseRows(l, host_pos, rows);
    var r0: usize = 0;
    while (r0 < dense) : (r0 += room.part()) { // every key a row sees, none of them listed
        const p: Parts = .init(l, v, r0, @min(room.part(), dense - r0));
        const nch = latent.chunksFor(host_pos + r0 + p.n);
        try key_ranks.shifted(k, stream, pos, @as(i64, @intCast(r0)) - reach, v.at);
        try k.set.kvt.?.chunks(stream, p.qa, c.lc, v.at, .{}, p.at(0), p.n, l.heads, nch, l.scale());
        try key_ranks.shifted(k, stream, pos, @intCast(r0), v.at);
        try split(u, k, stream, 0, 0, 0, v.at, p.n);
        try nearest(u, k, stream, l, p, nch, 0, false);
        try p.merge(k, stream, l, v.dummy, nch + 1, false);
    }
    if (!dsa_block.sparseRows(l, host_pos, rows)) return;
    if (l.index.own) try key_ranks.select(u, k, stream, l, c, v, pos, host_pos, rows);
    try listed(u, k, stream, l, c.lc, v, .{ .tokens = v.tokens, .counts = v.counts, .w = l.index.geom.width() }, rows, pos, l.index.own, null);
}

/// A looped layer's second cycle, fp32 softmax weights: the first's picks or every key, and its own bf16 rows at `own`.
pub fn second(k: dsa_block.Kernels, stream: cuda.Stream, l: dsa_block.Layer, lc: u64, own: u64, lists: @import("cuda_loop.zig").Lists, v: dsa_block.Scratch, rows: usize) !void {
    const u = &k.ranks.?;
    if (lists.window == 0 or lists.window > 512) return error.BadWindow; // one chunk's keys
    var stored = lists;
    stored.window = 0;
    try stored.write(k.ops, stream, rows);
    const on: mla.On = .{ .tokens = lists.tokens + rows * lists.w * 4, .counts = u.room.kvt.?.own_counts, .w = lists.window, .sparse = true, .fp32_weights = true };
    try k.set.kvt.?.newest(stream, lists.pos, on.w, on.tokens, on.counts, rows);
    try listed(u, k, stream, l, lc, v, .{ .tokens = lists.tokens, .counts = lists.counts, .w = lists.w, .fp32_weights = true }, rows, lists.pos, false, .{ own, on });
}

/// Attention over ascending lists of positions (i32 [rows][w]; an empty row is left alone), and over `own`'s bf16 rows.
fn listed(u: *const Use, k: dsa_block.Kernels, stream: cuda.Stream, l: dsa_block.Layer, lc: u64, v: dsa_block.Scratch, on: mla.On, rows: usize, pos: u64, fresh: bool, own: ?struct { u64, mla.On }) !void {
    const room = &u.room.kvt.?;
    try split(u, k, stream, on.tokens, on.counts, on.w, pos, rows);
    try u.gather(stream, lc, on.tokens, room.far, rows, on.w, fresh);
    const nch = latent.chunksFor(on.w);
    var r0: usize = 0;
    while (r0 < rows) : (r0 += room.part()) {
        const p: Parts = .init(l, v, r0, @min(room.part(), rows - r0));
        try k.set.kvt.?.chunks(stream, p.qa, lc, 0, rowsFrom(.{ .tokens = u.room.mapped, .counts = room.far, .w = on.w, .sparse = true, .fp32_weights = on.fp32_weights }, r0), p.at(0), p.n, l.heads, nch, l.scale());
        try nearest(u, k, stream, l, p, nch, r0, on.fp32_weights);
        if (own) |x| try k.set.mla.?.chunksOn(stream, p.qa, x[0], 0, rowsFrom(x[1], r0), p.at(nch + 1), p.n, l.heads, 1, l.scale());
        try p.merge(k, stream, l, on.counts + r0 * 4, nch + 1 + @intFromBool(own != null), true);
    }
}

/// `on`'s lists from row r0 on.
fn rowsFrom(on: mla.On, r0: usize) mla.On {
    var x = on;
    x.tokens += r0 * on.w * 4;
    x.counts += r0 * 4;
    return x;
}

/// One call's rows, `n` from r0 on: where its queries and sums lie, and its partials by chunk.
const Parts = struct {
    qa: u64,
    ol: u64,
    p: latent.Partials,
    n: usize,
    heads: usize,

    fn init(l: dsa_block.Layer, v: dsa_block.Scratch, r0: usize, n: usize) Parts {
        return .{ .qa = v.qa + r0 * l.heads * row_bytes, .ol = v.ol + r0 * l.heads * l.lw * 2, .p = v.partials, .n = n, .heads = l.heads };
    }
    fn at(x: Parts, chunk: usize) mla.Partials {
        const by = chunk * x.n * x.heads * 4;
        return .{ .po = x.p.po + by * mla.latent_width, .pm = x.p.pm + by, .pl = x.p.pl + by };
    }
    fn merge(x: Parts, k: dsa_block.Kernels, stream: cuda.Stream, l: dsa_block.Layer, counts: u64, nch: usize, sparse: bool) !void {
        try latent.merge(k.set, stream, x.p, x.ol, counts, x.n, l.heads, l.row(), nch, sparse);
    }
};

/// The rows' keys apart at `reach` (tf_glm_kvt_split); without lists each row sees all before it.
fn split(u: *const Use, k: dsa_block.Kernels, stream: cuda.Stream, tokens: u64, counts: u64, w: usize, pos: u64, rows: usize) !void {
    const room = &u.room.kvt.?;
    const base = std.math.cast(c_int, @as(i64, @intCast(u.at)) - reach) orelse return error.BadWindow; // the stage's first row
    try launch(k.set.kvt.?.split, stream, rows, 64, .{ tokens, counts, pos, cint(w), @as(c_int, reach), @as(c_int, if (room.prompt()) 0 else ring_rows), base, room.far, room.near, room.near_counts });
}

/// The bf16 keys split() named for its rows from r0 on, as chunk `chunk` of the call.
fn nearest(u: *const Use, k: dsa_block.Kernels, stream: cuda.Stream, l: dsa_block.Layer, p: Parts, chunk: usize, r0: usize, fp32_weights: bool) !void {
    const room = &u.room.kvt.?;
    try k.set.kvt.?.near(stream, p.qa, room.newest(u), rowsFrom(.{ .tokens = room.near, .counts = room.near_counts, .w = reach, .sparse = true, .fp32_weights = fp32_weights }, r0), p.at(chunk), p.n, l.heads, l.scale());
}

const t = std.testing;

test "GLM TFQ rows: a window lies within a row's bf16 reach and the ring, and one chunk's first tiles hold the reach" {
    try t.expect(fw.window_rows <= reach and reach <= 64 and ring_rows == 96);
    for ([_]usize{ 0, 1, 63, 64, 95, 96, 100, 5000 }) |at| for ([_]usize{ 0, 1, 32, 64, 96 }) |n| {
        var seen: [ring_rows]bool = @splat(false);
        var p = at;
        for (ringRuns(at, n)) |x| for (x.row..x.row + x.len) |row| {
            try t.expect(row == p % ring_rows and !seen[row]);
            seen[row] = true;
            p += 1;
        };
        try t.expectEqual(at + n, p);
    };
}

test "GLM TFQ rows: the ranks' runs store a window's rows once each past the head, and every rank the head's" {
    for ([_]usize{ 1, 2, 3 }) |world| for ([_]usize{ 0, 5, 2040, 2046, 2048, 2049, 2050, 5003 }) |at| for ([_]usize{ 1, 2, 4, 9, 32 }) |rows| {
        var seen: [32]usize = @splat(0);
        for (0..world) |rank| for (ownRuns(at, rows, rank, world)) |x| for (0..x.n) |i| {
            const p = x.at + i * x.step;
            seen[p - at] += 1;
            try t.expectEqual(x.row + i, if (p < kv_ranks.head) p else kv_ranks.head + (p - kv_ranks.head) / world);
            try t.expect(p < kv_ranks.head or (p - kv_ranks.head) % world == rank);
        };
        for (seen[0..rows], at..) |n, p| try t.expectEqual(if (p < kv_ranks.head) world else 1, n);
    };
    try t.expectEqual(@as(usize, 684), shareRows(2048, 3));
}
