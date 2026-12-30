//! TF_GLM_KV_RANKS=1: one sequence's latent rows over full GLM's ranks, a layer's gathered before its sparse attention.
const std = @import("std");
const cuda = @import("cuda");
const tp = @import("tp");
const dsa_block = @import("cuda_dsa_block.zig");
const fw = @import("cuda_forward.zig");
const glue = @import("cuda_glue.zig");
const kvt_ranks = @import("cuda_kvt_ranks.zig");
const config = @import("config.zig");
const Config = config.Config;

const available = @import("kernel_options").with_kernels;

fn Blob(comptime name: []const u8) type {
    return struct {
        pub const bytes align(16) = @embedFile(name).*;
    };
}

/// The embedded glm_kv_ranks fatbin, outside the pinned cuda/kernels.zig; empty in host-only builds.
pub const image: []const u8 = if (available) &Blob("fatbin_glm_kv_ranks").bytes else &.{};

/// Every rank keeps the first `head` positions, where a row there finds all it sees. Past them p is one rank's.
pub const head = 2048;
pub const most_ranks = 3;

/// The settings a cache over the ranks goes with, or an error naming why not.
pub fn admit(c: *Config, s: @import("cuda_ranks.zig").Settings) !void {
    if (!s.kv_ranks) return;
    if (!c.dsa or c.kpool != 1 or c.keyWidth() > head or c.latentRow() != 576) return error.KvRanksNeedFullGlm;
    if (s.kv8 or s.pages or s.kv_split or s.kv_host != 0 or s.graphs or s.pair) return error.KvRanksAlone;
    c.kv_ranks = true;
    std.log.info("glm: TF_GLM_KV_RANKS=1, latent rows past {d} on one rank each", .{head});
}

/// The streams a server opens with such a cache: one. The default count is cut to it, --parallel's own past it refused.
pub fn streams(on: bool, count: u32, fixed: bool) error{KvRanksOneStream}!u32 {
    if (!on or count <= 1) return count;
    return if (fixed) error.KvRanksOneStream else 1;
}

/// The streams this server opens: one with TF_GLM_KV_RANKS=1, else as asked.
pub fn requestedLanes(count: u32, fixed: bool) error{KvRanksOneStream}!u32 {
    return streams(std.mem.eql(u8, @import("cuda_ranks.zig").environment("TF_GLM_KV_RANKS") orelse "0", "1"), count, fixed);
}

/// A step over several streams is refused at its entry, before another rank hears of it or a sequence is bound.
pub fn refuseShared(c: *const Config) error{KvRanksOneStream}!void {
    if (c.kv_ranks) return error.KvRanksOneStream;
}

/// And any such pass before it touches a sequence: its writers place every position in every cache.
pub fn alone(r: fw.Rank) error{KvRanksOneStream}!void {
    if (r.segs.len > 0) try refuseShared(&r.w.config);
}

/// Rows a rank's cache holds of a sequence of up to `capacity`.
pub fn localRows(capacity: usize, world: usize) usize {
    return if (capacity <= head) capacity else head + perRank(capacity, world);
}

/// Bytes of one latent row as stored: bf16 values, or TF_GLM_KV4's.
pub fn rowBytes(c: *const Config) usize {
    return if (c.kvt) config.kvt_row_bytes else @as(usize, c.latentRow()) * 2;
}

/// The most rows of positions [head, n) one rank owns: what each sends, a later rank perhaps one short of it.
fn perRank(n: usize, world: usize) usize {
    return if (n <= head) 0 else (n - head + world - 1) / world;
}

pub const Kernels = struct {
    mod: cuda.Module,
    store: cuda.Function,
    mark: cuda.Function,
    count: cuda.Function,
    pack: cuda.Function,
    map: cuda.Function,
    hide: cuda.Function, // the index keys' (cuda_key_ranks.zig)
    send: cuda.Function,
    join: cuda.Function,
    name: cuda.Function,
    poison: bool, // the checks': NaN bytes under every gather

    pub fn load(d: *const cuda.Driver, poison: bool) !Kernels {
        if (image.len == 0) return error.BuiltWithoutKernels;
        var mod = try cuda.Module.load(d, image);
        errdefer mod.unload();
        var k: Kernels = undefined;
        k.mod = mod;
        k.poison = poison;
        inline for (.{ "store", "mark", "count", "pack", "map", "hide", "send", "join", "name" }) |name| @field(k, name) = try mod.function("tf_glm_kvr_" ++ name);
        return k;
    }

    pub fn unload(k: *Kernels) void {
        k.mod.unload();
    }
};

/// The most lists a pass keeps apart: the last indexed layer's, and each looped one's until its second cycle.
const most_lists = 16;

/// Lists a pass of `c` keeps apart, and the one layer `j` attends.
fn listsOf(c: *const Config) usize {
    return if (c.loop.body == 0) 1 else 2 + @import("cuda_loop.zig").group(c, c.loop.prelude + c.loop.body - 1);
}
fn listOf(c: *const Config, j: usize) usize {
    const looped = j >= c.loop.prelude and j < c.loop.prelude + c.loop.body;
    return if (looped) 1 + @import("cuda_loop.zig").group(c, @intCast(j)) else 0;
}
/// Of the first `layers`, how many from `j` on attend its list in one cycle.
fn runOf(c: *const Config, j: usize, layers: usize) usize {
    var k = j + 1;
    while (k < layers and c.shared.isSet(k) and listOf(c, k) == listOf(c, j)) k += 1;
    return k - j;
}

/// A layer's picked rows as its list's first layer brought them: `step` bytes a rank, `reads` calls left.
const Held = struct { from: u64 = 0, step: usize = 0, reads: u8 = 0 };

/// A decode window's picked positions, a list a slot: a bit each, then each rank's marked ones ahead of each word.
const Picks = struct {
    buf: cuda.DeviceBuffer,
    seen: cuda.HostBuffer, // i32 in mapped host memory: the most rows one rank sends
    seen_dev: u64,
    bytes: usize, // a list's
    most: [most_lists]usize = @splat(0),
    at: [most_lists]usize = @splat(std.math.maxInt(usize)), // the window each slot's list was marked for
    held: [config.max_layers]Held = @splat(.{}),
    next: usize = 0, // bytes of the bank's far part kept for the pass's second cycle
    runs: usize = 0, // exchanges that brought several layers' rows, or one's for both cycles

    fn init(d: *const cuda.Driver, lists: usize, capacity: usize, world: usize) !Picks {
        if (lists > most_lists) return error.KvRanksNeedFullGlm;
        const bytes = std.mem.alignForward(usize, (1 + world) * wordsOf(capacity) * 4 + 16, 256); // a list's bits read in fours
        var buf = try cuda.DeviceBuffer.alloc(d, lists * bytes);
        errdefer buf.free();
        var seen = try cuda.HostBuffer.allocMapped(d, 16);
        errdefer seen.free();
        return .{ .buf = buf, .seen = seen, .seen_dev = try seen.device(), .bytes = bytes };
    }

    fn free(p: *Picks) void {
        p.seen.free();
        p.buf.free();
    }
};

/// Words of bits for the positions [head, n).
fn wordsOf(n: usize) usize {
    return if (n <= head) 0 else (n - head + 31) / 32;
}

/// A Buffers' part: the window's rows as stored, the lists as cache rows, and the bank gathered rows come into.
pub const Room = struct {
    buf: cuda.DeviceBuffer,
    bank: cuda.DeviceBuffer,
    mapped: u64, // i32 [rows][head]
    win: u64, // [1 + looped layers][rows][row]: a looped layer's rows stay for its second cycle
    rows: usize,
    kvt: ?kvt_ranks.Room = null, // TF_GLM_KV4's
    picks: ?Picks = null, // a decode's: it gathers the rows its lists name; a prompt chunk every row before it

    pub fn init(d: *const cuda.Driver, c: *const Config, rows: usize, prefill: bool, capacity: usize, world: usize) !?Room {
        if (!c.kv_ranks) return null;
        const row = rowBytes(c);
        var buf = try cuda.DeviceBuffer.alloc(d, rows * head * 4 + (1 + @as(usize, c.loop.body)) * rows * row);
        errdefer buf.free();
        var picks: ?Picks = if (prefill) null else try .init(d, listsOf(c), capacity, world);
        errdefer if (picks) |*p| p.free();
        var bank: cuda.DeviceBuffer = if (prefill) try .alloc(d, (world * (perRank(capacity, world) + 1) + rows + 1) * row) else .{ .d = d, .ptr = 0, .len = 0, .borrowed = true };
        errdefer bank.free();
        return .{ .kvt = try kvt_ranks.Room.init(d, c, rows, prefill, capacity, world), .buf = buf, .bank = bank, .mapped = buf.ptr, .win = buf.ptr + rows * head * 4, .rows = rows, .picks = picks };
    }

    /// The prompt buffers' bank for a decode's windows: one stream runs both, a pass at a time.
    pub fn lend(from: *const Room, to: *Room) void {
        to.bank = .{ .d = from.bank.d, .ptr = from.bank.ptr, .len = from.bank.len, .borrowed = true };
        if (from.kvt) |*x| x.lend(&to.kvt.?);
    }

    pub fn free(r: *Room) void {
        if (r.picks) |*p| p.free();
        if (r.kvt) |*x| x.free();
        r.buf.free();
        r.bank.free();
    }
};

/// Whether a window of `rows` at `at` gathers its lists' rows alone: past twice the most they can name.
fn picksAlone(at: usize, rows: usize) bool {
    return at > head + 2 * rows * head;
}

/// The first address from `bank` on that lies whole rows from `lc`, so one list reaches both.
fn beside(bank: u64, lc: u64, row: usize) struct { u64, i64 } {
    const apart = @as(i64, @intCast(bank)) - @as(i64, @intCast(lc));
    const past: u64 = @intCast(@mod(apart, @as(i64, @intCast(row))));
    const to = if (past == 0) bank else bank + (row - past);
    return .{ to, @divExact(@as(i64, @intCast(to)) - @as(i64, @intCast(lc)), @as(i64, @intCast(row))) };
}

/// One rank's part in one layer's call.
pub const Use = struct {
    k: *const Kernels,
    room: *Room,
    rank: usize,
    world: usize,
    row: usize, // bytes a stored row takes
    at: usize, // the window's first position
    win: u64, // this layer's window rows
    list: usize, // Picks' slot of the lists this layer attends
    layer: usize,
    slot: usize, // its window rows' place: 0, or a looped layer's own
    run: usize, // layers from this one on that attend its list in this cycle
    looped: bool,
    caches: [most_ranks][]const dsa_block.Caches = @splat(&.{}), // a rank's, by layer: this process's own, or in one process every rank's
    pk: [most_ranks]u64 = @splat(0), // TF_GLM_KV4: its layer's index keys, of the same ranks
    from: union(enum) { nccl: struct { lib: *const cuda.nccl.Library, comm: cuda.nccl.Comm, collective: ?tp.Collective }, local },

    /// The window's latent rows as stored: kept whole here, and the head's and this rank's own into its cache.
    pub fn write(u: *const Use, set: glue.Set, stream: cuda.Stream, l: dsa_block.Layer, c: dsa_block.Caches, s: dsa_block.Scratch, pos: u64, rows: usize) !void {
        if (rows > u.room.rows or l.dense_limit > head) return error.BadWindow;
        if (u.room.kvt != null) return kvt_ranks.write(u, set, stream, l, c, s, pos, rows);
        const kept: dsa_block.Caches = .{ .lc = u.win -% u.at *% u.row, .ik = 0, .ig = 0, .pk = 0, .pk_rows = 0 };
        try dsa_block.writeLatent(set, stream, l, kept, s, .{}, pos, rows);
        try launch(u.k.store, stream, rows, 64, .{ u.win, c.lc, pos, cint(u.row / 4), cint(u.rank), cint(u.world), cint(head) });
    }

    /// The rows the lists [rows][w] name, or all before a prompt chunk; `fresh` lists are marked and counted.
    pub fn gather(u: *const Use, stream: cuda.Stream, lc: u64, tokens: u64, counts: u64, rows: usize, w: usize, fresh: bool) !void {
        const d = stream.d;
        const room = u.room;
        const words = wordsOf(u.at);
        var m = perRank(u.at, u.world);
        var bits: u64 = 0;
        var before: u64 = 0;
        if (w > head or rows > room.rows) return error.BadWindow;
        if (room.picks) |*p| if (picksAlone(u.at, rows) or (u.k.poison and u.at > head and u.at % 2 == 1)) { // the checks take both ways
            bits = p.buf.ptr + u.list * p.bytes;
            before = bits + std.mem.alignForward(usize, words, 4) * 4;
            if (fresh) {
                try d.check(d.api.cuMemsetD32Async(bits, 0, words, stream.handle), "cuMemsetD32Async");
                try launch(u.k.mark, stream, rows, 256, .{ tokens, counts, bits, cint(w), cint(u.at), cint(head) });
                try launch(u.k.count, stream, 1, 512, .{ bits, before, p.seen_dev, cint(words), cint(u.world) });
                try stream.synchronize();
                p.most[u.list] = std.mem.alignForward(usize, @intCast(p.seen.slice(i32)[0]), 2); // in whole 16 bytes
                p.at[u.list] = u.at;
            }
            if (p.at[u.list] != u.at) return error.KvRanksLists; // another window's
            m = p.most[u.list];
        };
        const to, const shift = beside(room.bank.ptr, lc, u.row);
        const each = m * u.row;
        if (to - room.bank.ptr + u.world * each + rows * u.row > room.bank.len) return error.BadWindow;
        const whole = bits == 0 or fresh and u.layer == 0; // else the far part holds rows
        if (u.k.poison) try d.check(d.api.cuMemsetD8Async(room.bank.ptr, 0xff, if (whole) room.bank.len else u.near(rows), stream.handle), "cuMemsetD8Async");
        if (bits != 0 and m > 0 and try u.ahead(stream, bits, before, words, m, rows, fresh)) {
            const h = &room.picks.?.held[u.layer];
            h.reads -= 1;
            const cp: cuda.abi.Memcpy2D = .{ .src = h.from, .src_pitch = h.step, .dst = to, .dst_pitch = each, .width = each, .height = u.world };
            try d.check(d.api.cuMemcpy2DAsync_v2(&cp, stream.handle), "cuMemcpy2DAsync");
        } else if (m > 0) switch (u.from) {
            .nccl => |x| {
                const mine = if (bits != 0) to + u.rank * each else lc + head * u.row;
                if (bits != 0) try u.pack(stream, bits, before, words, lc, mine, u.rank);
                try x.lib.check(x.lib.api.ncclAllGather(mine, to, each, .u8, x.comm, stream.handle), "ncclAllGather");
            },
            .local => for (u.caches[0..u.world], 0..) |of_rank, r| {
                const from = of_rank[u.layer].lc;
                if (bits != 0) try u.pack(stream, bits, before, words, from, to + r * each, r) else try copy(stream, to + r * each, from + head * u.row, each);
            },
        };
        try copy(stream, to + u.world * each, u.win, rows * u.row);
        try launch(u.k.map, stream, rows, 256, .{ tokens, counts, room.mapped, cint(w), cint(u.at), cint(m), cint(u.world), cint(head), std.math.cast(c_int, shift) orelse return error.KvRanksTooFar, bits, before, cint(words) });
    }

    /// Bytes of the bank any layer's own gather for this window may take: what lies past them stays through the pass.
    fn near(u: *const Use, rows: usize) usize {
        return @min(u.room.bank.len, (u.world * (@min(perRank(u.at, u.world), rows * head) + 1) + rows + 2) * u.row);
    }

    /// Every rank's `bytes` (whole 16) at `all`, this one's there already, by the layer sums' own route.
    pub fn exchange(u: *const Use, stream: cuda.Stream, all: u64, bytes: usize) !void {
        const x = u.from.nccl;
        const mine = all + u.rank * bytes;
        if (x.collective) |coll| return coll.allGather(mine, all, @divExact(bytes, 4), .f32, stream.handle) catch |e| return tp.group.underlying(coll, e);
        try x.lib.check(x.lib.api.ncclAllGather(mine, all, bytes, .u8, x.comm, stream.handle), "ncclAllGather");
    }

    /// Whether this layer's picks lie in the bank's far part: one exchange brings them for a list's every layer.
    fn ahead(u: *const Use, stream: cuda.Stream, bits: u64, before: u64, words: usize, m: usize, rows: usize, fresh: bool) !bool {
        const room = u.room;
        const p = &room.picks.?;
        const held = p.held[u.layer..][0..u.run];
        if (!fresh and held[0].reads > 0) return true;
        for (held) |*h| h.reads = 0; // an earlier pass's
        if (fresh and u.layer == 0) p.next = 0;
        const each = m * u.row;
        const bytes = u.run * u.world * each;
        const at = std.mem.alignForward(usize, room.bank.ptr + u.near(rows), 256) - room.bank.ptr + p.next;
        const left = room.bank.len -| at;
        const keep = fresh and u.looped and 2 * bytes <= left;
        if (bytes > left) return false;
        const to = room.bank.ptr + at;
        for (u.caches[0..u.world], 0..) |of_rank, r| if (of_rank.len > 0) for (0..u.run) |i|
            try u.pack(stream, bits, before, words, of_rank[u.layer + i].lc, to + (r * u.run + i) * each, r);
        switch (u.from) {
            .nccl => try u.exchange(stream, to, u.run * each),
            .local => {},
        }
        for (held, 0..) |*h, i| h.* = .{ .from = to + i * each, .step = u.run * each, .reads = if (keep) 2 else 1 };
        if (keep) p.next += bytes;
        p.runs += 1;
        return true;
    }

    fn pack(u: *const Use, stream: cuda.Stream, bits: u64, before: u64, words: usize, cache: u64, out: u64, rank: usize) !void {
        try launch(u.k.pack, stream, (words + 15) / 16, 64, .{ bits, before, cache, out, cint(words), cint(u.row / 8), cint(rank), cint(u.world), cint(head) });
    }
};

pub fn cint(n: usize) c_int {
    return @intCast(n);
}

pub fn launch(f: cuda.Function, stream: cuda.Stream, blocks: usize, threads: usize, args: anytype) !void {
    var a: cuda.Args = .{};
    inline for (args) |v| a.add(v);
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(blocks) }, .block = .{ .x = @intCast(threads) } }, stream, &a);
}

pub fn copy(stream: cuda.Stream, to: u64, from: u64, bytes: usize) !void {
    if (bytes == 0) return;
    try stream.d.check(stream.d.api.cuMemcpyDtoDAsync_v2(to, from, bytes, stream.handle), "cuMemcpyDtoDAsync");
}

/// Rank `r`'s part in layer `j`'s call of this pass; null where every rank holds every row.
pub fn of(f: *const fw.Forward, r: fw.Rank, j: usize) !?Use {
    const c = &r.w.config;
    if (!c.kv_ranks) return null;
    try alone(r);
    const share = &r.w.share;
    const room = if (r.b.kv_ranks) |*x| x else return error.KvRanksOneStream;
    if (room.bank.len == 0 or share.world > most_ranks) return error.KvRanksOneStream;
    const row = rowBytes(c);
    const looped = j >= c.loop.prelude and j < c.loop.prelude + c.loop.body;
    const slot = if (looped) j - c.loop.prelude + 1 else 0;
    var u: Use = .{ .k = if (f.m.kv_ranks) |*k| k else return error.BuiltWithoutKernels, .room = room, .rank = share.rank, .world = share.world, .row = row, .at = r.st.pos, .win = room.win + slot * room.rows * row, .slot = slot, .list = listOf(c, j), .layer = j, .run = runOf(c, j, @min(c.layers, r.w.layers.len)), .looped = looped, .from = undefined };
    switch (f.exchange) {
        .nccl => |x| {
            u.from = .{ .nccl = .{ .lib = x.lib, .comm = x.comm, .collective = x.collective } };
            u.caches[share.rank] = r.st.caches;
            if (c.kvt) u.pk[share.rank] = r.st.caches[j].pk;
        },
        .local => {
            u.from = .local;
            if (f.ranks.len != share.world) return error.KvRanksOneStream;
            for (f.ranks) |o| {
                u.caches[o.w.share.rank] = o.st.caches;
                if (c.kvt) u.pk[o.w.share.rank] = o.st.caches[j].pk;
            }
        },
    }
    return u;
}

const t = std.testing;

/// tf_glm_kvr_store's rule on the host, and tf_glm_kvr_map's for a gather of every row.
fn ownRow(p: usize, rank: usize, world: usize) ?usize {
    if (p < head) return p;
    return if ((p - head) % world == rank) head + (p - head) / world else null;
}
fn bankRow(p: usize, p0: usize, world: usize) ?usize { // from the bank's first; null: the head's, where it lies
    const m = perRank(p0, world);
    if (p >= p0) return world * m + (p - p0);
    return if (p < head) null else (p - head) % world * m + (p - head) / world;
}

test "GLM KV thirds: every position lies on one rank past the head, packed, and a bank of any window names each row once" {
    for ([_]usize{ 1, 2, 3 }) |world| for ([_]usize{ 1, 2047, 2048, 2049, 2050, 2051, 5000, 6144 }) |capacity| {
        const seen = try t.allocator.alloc(u8, capacity);
        defer t.allocator.free(seen);
        @memset(seen, 0);
        for (0..world) |rank| {
            var next: usize = 0;
            for (0..capacity) |p| if (ownRow(p, rank, world)) |row| {
                try t.expectEqual(next, row); // no gap in a rank's rows
                next += 1;
                seen[p] += 1;
            };
            try t.expect(next <= localRows(capacity, world) and next + 1 >= localRows(capacity, world));
        }
        for (seen, 0..) |n, p| try t.expectEqual(if (p < head) world else 1, n);
    };
    for ([_]usize{ 0, 1, 2040, 2048, 2049, 2050, 2051, 4096, 5003 }) |p0| for ([_]usize{ 1, 9, 2048 }) |rows| {
        const world = 3;
        const m = perRank(p0, world);
        const names = try t.allocator.alloc(?usize, world * m + rows);
        defer t.allocator.free(names);
        @memset(names, null);
        for (0..p0 + rows) |p| if (bankRow(p, p0, world)) |at| {
            try t.expect(at < names.len and names[at] == null);
            names[at] = p;
        } else try t.expect(p < head and p < p0);
        for (0..world) |rank| for (0..m) |i| if (names[rank * m + i]) |p| try t.expectEqual(head + i, ownRow(p, rank, world).?); // what each rank sends lands where the lists look
    };
}

test "GLM KV thirds: the bank starts whole rows from any cache, either side, within a row of its own first" {
    for ([_]usize{ 1152, config.kvt_row_bytes }) |row| for ([_]u64{ 0x100, 0x500100, 0x6ffff00, 0x8000000, 0x9000100 }) |lc| {
        const to, const shift = beside(0x7000000, lc, row);
        try t.expect(to >= 0x7000000 and to < 0x7000000 + row);
        try t.expectEqual(@as(i64, @intCast(to)), @as(i64, @intCast(lc)) + shift * @as(i64, @intCast(row)));
    };
    try t.expect(!picksAlone(6144, 1) and picksAlone(6145, 1) and !picksAlone(6145, 2));
}

test "GLM KV thirds: each looped indexed layer's lists have their own slot, the layers outside share one" {
    var c: Config = .{ .layers = 78, .loop = .{ .prelude = 26, .body = 28, .coda = 24 } };
    for (0..78) |i| if (i > 2 and (i < 6 or (i - 6) % 4 != 0)) c.shared.set(i);
    try t.expectEqual(@as(usize, 8), listsOf(&c));
    for ([_][2]usize{ .{ 0, 0 }, .{ 25, 0 }, .{ 26, 1 }, .{ 29, 1 }, .{ 30, 2 }, .{ 53, 7 }, .{ 54, 0 }, .{ 77, 0 } }) |x| try t.expectEqual(x[1], listOf(&c, x[0]));
    for ([_][2]usize{ .{ 0, 1 }, .{ 2, 4 }, .{ 3, 3 }, .{ 22, 4 }, .{ 25, 1 }, .{ 26, 4 }, .{ 50, 4 }, .{ 53, 1 }, .{ 54, 4 }, .{ 74, 4 }, .{ 77, 1 } }) |x| try t.expectEqual(x[1], runOf(&c, x[0], 78));
    try t.expectEqual(@as(usize, 2), runOf(&c, 26, 28)); // a cut load's
    c.loop = .{};
    try t.expect(listsOf(&c) == 1 and listOf(&c, 40) == 0);
}

test "GLM KV thirds: refused beside other cache forms and on GLM-5.3-Flash, and off unless asked" {
    var full: Config = .{ .dsa = true, .rope = 64, .kpool = 1 };
    try admit(&full, .{ .pair = false });
    try t.expect(!full.kv_ranks);
    for ([_]@import("cuda_ranks.zig").Settings{ .{ .kv_ranks = true, .kv8 = true, .pair = false }, .{ .kv_ranks = true, .pages = true, .pair = false }, .{ .kv_ranks = true, .kv_host = 1, .pair = false }, .{ .kv_ranks = true, .graphs = true, .pair = false }, .{ .kv_ranks = true, .pair = true } }) |s|
        try t.expectError(error.KvRanksAlone, admit(&full, s));
    var flash: Config = .{};
    try t.expectError(error.KvRanksNeedFullGlm, admit(&flash, .{ .kv_ranks = true, .pair = false }));
    try admit(&full, .{ .kv_ranks = true, .pair = false });
    try t.expect(full.kv_ranks);
}

test "GLM KV thirds: a pass of several sequences is refused before a state changes or a launch, verify and prompt alike" {
    var w: @import("cuda_weights.zig").Weights = .{ .gpa = t.allocator, .config = .{ .dsa = true, .rope = 64, .kpool = 1, .kv_ranks = true }, .share = undefined };
    var st: [2]fw.State = undefined;
    for (&st) |*s| {
        s.pos = 5000; // past the shared head: a full position here lies outside a rank's own rows
        s.pending = 0;
    }
    var b: fw.Buffers = undefined;
    b.rows = 32;
    var segs = [_]fw.Seg{ .{ .st = &st[0], .row0 = 1, .rows = 2 }, .{ .st = &st[1], .row0 = 2, .rows = 2 } }; // the first starts a row late
    var one = [_]fw.Rank{.{ .w = &w, .st = &st[0], .b = &b, .segs = &segs }};
    var f: fw.Forward = undefined; // no driver: a launch or a copy would fault
    f.ranks = &one;
    for ([_]bool{ false, true }) |prefill| {
        b.prefill = prefill;
        w.config.kv_ranks = true;
        for ([_]usize{ 1, 2 }) |n| {
            one[0].segs = segs[0..n];
            try t.expectError(error.KvRanksOneStream, f.run(&.{ 1, 2, 3, 4 }));
        }
        w.config.kv_ranks = false;
        try t.expectError(error.BadWindow, f.run(&.{ 1, 2, 3, 4 })); // the same pass goes on to its segments' own checks
        for (st) |s| try t.expectEqual(0, s.pending);
    }
}

test "GLM KV thirds: every step over several streams is refused at its entry, rank 0's before the others hear of it" {
    const engine = @import("cuda_engine.zig");
    const pieces_mod = @import("cuda_prompt_pieces.zig");
    var e: engine.Engine = undefined; // no link, driver or sequence: a send, a bind or a launch would fault
    e.c = .{ .dsa = true, .kv_ranks = true };
    e.seqs = .empty;
    e.local = &.{};
    e.bs = null;
    e.capacity = 4096;
    e.slot = 9;
    e.pass_len = 77;
    const x: @import("cuda_follow.zig").Leader = .{ .e = &e, .link = undefined };
    var out: [2][1]u32 = undefined;
    var first: [2]?u32 = undefined;
    var tokens: [2]u32 = undefined;
    const ids = [_]u32{ 1, 2 };
    const windows = [_]engine.Part{ .{ .slot = 0, .ids = ids[0..1], .out = &out[0] }, .{ .slot = 1, .ids = ids[1..], .out = &out[1] } };
    const prompts = [_]engine.Prompt{ .{ .slot = 0, .ids = &ids }, .{ .slot = 1, .ids = &ids } };
    const pieces = [_]pieces_mod.Piece{ .{ .slot = 0, .start = 0, .rows = 2, .len = 2, .part = &ids, .mark = true }, .{ .slot = 1, .start = 0, .rows = 2, .len = 2, .part = &ids } };
    const drafts = [_]engine.DraftPart{ .{ .slot = 0, .kept = 0, .from_prompt = true, .follow = ids[0..1], .depth = 1, .out = &out[0] }, .{ .slot = 1, .kept = 0, .from_prompt = true, .follow = ids[1..], .depth = 1, .out = &out[1] } };
    const E = error.KvRanksOneStream;
    try t.expectError(E, x.verifyShared(&windows));
    try t.expectError(E, e.verifyShared(&windows));
    try t.expectError(E, x.prefillMany(&prompts, &tokens));
    try t.expectError(E, e.prefillMany(&prompts, &tokens));
    try t.expectError(E, x.prefillPieces(&pieces, &.{ null, null }, &first));
    try t.expectError(E, pieces_mod.run(&e, &pieces, null, &first));
    try t.expectError(E, x.draftShared(&drafts));
    try t.expectError(E, e.draftShared(&drafts));
    try t.expectEqual(.{ 9, 77, 0 }, .{ e.slot, e.pass_len, e.seqs.items.len });
    e.c.kv_ranks = false; // each goes on to its own checks
    try t.expectError(error.WindowTooWide, x.verifyShared(&.{}));
    try t.expectError(error.NoSharedWindows, e.verifyShared(&windows));
    try t.expectError(error.BadPrompts, x.prefillMany(&.{}, &.{}));
    try t.expectError(error.BadPrompts, e.prefillMany(&prompts, &tokens));
    try t.expectError(error.BadPrompts, x.prefillPieces(&.{}, &.{}, &.{}));
    try t.expectError(error.BadPrompts, pieces_mod.run(&e, &pieces, null, &first));
}

test "GLM KV thirds: a server opens one stream, whatever its default, and refuses a larger --parallel by name" {
    for ([_]bool{ false, true }) |fixed| {
        try t.expectEqual(@as(u32, 1), try streams(true, 1, fixed));
        try t.expectEqual(@as(u32, 8), try streams(false, 8, fixed));
    }
    try t.expectEqual(@as(u32, 1), try streams(true, 4, false));
    try t.expectError(error.KvRanksOneStream, streams(true, 2, true));
    try t.expect(@import("cuda_native.zig").explain(null, error.KvRanksOneStream) != null);
}
