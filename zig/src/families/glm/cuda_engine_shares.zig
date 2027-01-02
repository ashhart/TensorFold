//! Shares on fewer ranks (full GLM-5.3 at TP=1): a process runs each share it holds as an in-process rank, same bits.
const std = @import("std");
const cuda = @import("cuda");
const cuda_pdl = @import("cuda_pdl.zig");
const fw = @import("cuda_forward.zig");
const weights = @import("cuda_weights.zig");
const shard = @import("cuda_shard.zig");
const sampler = @import("cuda_sampler.zig");
const chance = @import("cuda_mtp_chance.zig");
const config = @import("config.zig");
const Seq = @import("cuda_engine_types.zig").Seq;

/// The most shares one process holds: full GLM-5.3's three at TP=1, or GLM-5.4's four in the checks.
pub const max_held = 4;
const pair_bytes = 16;

/// A share past the process's first: its weights and buffers (each sequence's state for it is in Seq.more).
pub const Local = struct { w: weights.Weights, bp: fw.Buffers, bd: fw.Buffers, bm: ?fw.Buffers = null };

/// Shares [first, first + count) of `total` that rank `rank` of `world` holds.
pub const Held = struct { first: usize, count: usize, total: usize };

/// Config.shares on a lone process or one a rank; 0 shares, or a looped model on four ranks: each world's own cut.
pub fn held(c: *const config.Config, rank: usize, world: usize) !Held {
    const total: usize = if (c.shares == 0 or (world == 4 and c.loop.body > 0)) world else c.shares;
    // only a lone process joins several shares: ranks of two would each sum their own alone (Engine.exchange)
    if (world == 0 or (world > 1 and total != world) or total / world > max_held) return error.SharesNotOnRanks;
    if (c.kv_ranks and total > @import("cuda_kv_ranks.zig").most_ranks) return error.KvRanksThree;
    const n = total / world;
    return .{ .first = rank * n, .count = n, .total = total };
}

/// The settings an in-process share cannot take yet: each keeps or pairs one sequence's rows of one rank.
pub fn refused(e: anytype, drafter: bool, vision_or_packs: bool) !void {
    if (e.settings.pages or drafter or vision_or_packs) return error.SharesOneRankEach;
}

/// The other shares' weights (`how`: the engine's tiler, checkpoint, layers, MTP) and buffers, in share order.
pub fn load(e: anytype, h: Held, how: anytype) !void {
    if (h.count <= 1) return;
    const out = try e.gpa.alloc(Local, h.count - 1);
    var made: usize = 0;
    errdefer {
        for (out[0..made]) |*l| deinitOne(l);
        e.gpa.free(out);
    }
    for (out, 1..) |*l, j| {
        const s = try shard.Share.of(&e.c, h.first + j, h.total);
        const w = try weights.load(e.gpa, e.io, e.d, e.stream, e.m.tools(), how.checkpoint, e.c, s, how.layers, how.mtp);
        l.w = try @import("cuda_load_owner.zig").finish(w, how.tiler, @TypeOf(how.tiler).apply);
        errdefer l.w.deinit();
        l.bp = try fw.Buffers.init(e.d, &l.w, e.bp.rows, true, e.capacity, e.m.mla_ovn);
        errdefer l.bp.deinit();
        l.bd = try fw.Buffers.init(e.d, &l.w, fw.window_rows, false, e.capacity, e.m.mla_ovn);
        errdefer l.bd.deinit();
        if (l.bd.kv_ranks) |*x| l.bp.kv_ranks.?.lend(x);
        l.bm = if (e.mtpHead()) try fw.Buffers.init(e.d, &l.w, fw.window_rows, false, e.capacity, e.m.mla_ovn) else null;
        made += 1;
    }
    e.local = out;
}

fn deinitOne(l: *Local) void {
    if (l.bm) |*b| b.deinit();
    l.bd.deinit();
    l.bp.deinit();
    l.w.deinit();
}

pub fn deinit(e: anytype) void {
    for (e.local) |*l| deinitOne(l);
    e.gpa.free(e.local);
    e.local = &.{};
}

/// A new sequence's state for each other share.
pub fn states(e: anytype) ![]fw.State {
    const out = try e.gpa.alloc(fw.State, e.local.len);
    var made: usize = 0;
    errdefer {
        for (out[0..made]) |*s| s.deinit();
        e.gpa.free(out);
    }
    const head = if (@hasField(@TypeOf(e.*), "has_drafter")) (e.mtp and !e.has_drafter) else e.mtp;
    for (out, e.local) |*s, *l| {
        s.* = try fw.State.make(e.gpa, e.d, &l.w, e.capacity, e.settings.kv8, null, head);
        made += 1;
    }
    return out;
}

/// Each sequence made before the shares loaded gets its state for each of them.
pub fn fill(e: anytype) !void {
    for (e.seqs.items) |q| if (q) |x| if (x.more.len < e.local.len) {
        x.more = try states(e);
    };
}

/// A new sequence: its state on the engine's own share, and at TP=1 each other share's.
pub fn seq(e: anytype) !Seq {
    const head = if (@hasField(@TypeOf(e.*), "has_drafter")) (e.mtp and !e.has_drafter) else e.mtp;
    var st = try fw.State.make(e.gpa, e.d, &e.w, e.capacity, e.settings.kv8, null, head);
    errdefer st.deinit();
    return .{ .st = st, .more = if (e.local.len > 0) try states(e) else &.{} };
}

/// Bytes sequence `q` takes on this rank: its state and each other share's.
pub fn seqBytes(q: *const Seq) u64 {
    var n: u64 = q.st.arena.buf.len;
    for (q.more) |*st| n += st.arena.buf.len;
    return n;
}

pub fn freeStates(gpa: std.mem.Allocator, more: []fw.State) void {
    for (more) |*s| s.deinit();
    gpa.free(more);
}

/// The other shares' buffers of the kind `b` is (the prompt's, a window's or the MTP head's).
fn peer(e: anytype, b: *const fw.Buffers, l: *Local) !*fw.Buffers {
    if (b == &e.bp) return &l.bp;
    if (b == &e.bd) return &l.bd;
    if (e.bm) |*bm| if (b == bm) return if (l.bm) |*o| o else error.SharesOneRankEach;
    return error.SharesOneRankEach; // a paired, shared or prompt-head pass's buffers
}

/// Every held share as a rank of the forward on `b`: the engine's own first, the others in share order.
pub fn ranks(e: anytype, b: *fw.Buffers) []const fw.Rank {
    e.rank_buf[0] = .{ .w = &e.w, .st = &e.cur.st, .b = b };
    for (e.local, e.cur.more, 1..) |*l, *st, j| e.rank_buf[j] = .{ .w = &l.w, .st = st, .b = peer(e, b, l) catch @panic("a pass on buffers only rank 0 holds") };
    return e.rank_buf[0 .. e.local.len + 1];
}

/// Every share's MTP row count (State.setMtpLen), the engine's own included.
pub fn setMtpLen(e: anytype, n: usize) !void {
    try e.cur.st.setMtpLen(e.stream, n);
    for (e.cur.more) |*st| try st.setMtpLen(e.stream, n);
}

/// Every share's state reset (State.reset).
pub fn reset(e: anytype) !void {
    try e.cur.st.reset(e.stream);
    for (e.cur.more) |*st| try st.reset(e.stream);
}

/// The logits rows at `logits` (in one of the engine's own buffers) as each held share's: row offsets by its vocab.
fn mine(e: anytype, logits: u64, out: *[max_held]sampler.Local) ![]const sampler.Local {
    out[0] = .{ .rank = e.share.rank, .logits = logits };
    const v0 = e.share.vocab.len() * 2;
    for (e.local, 1..) |*l, j| {
        const own, const other = for ([_]struct { ?*const fw.Buffers, ?*const fw.Buffers }{
            .{ &e.bp, &l.bp },
            .{ &e.bd, &l.bd },
            .{ if (e.bm) |*b| b else null, if (l.bm) |*o| o else null },
        }) |pair| {
            const b = pair[0] orelse continue;
            const o = pair[1] orelse continue;
            const rows = if (b == &e.bp) @import("cuda_state.zig").prompt_heads else b.rows; // its logits rows alone
            if (logits >= b.logits and (logits - b.logits) % v0 == 0 and logits - b.logits < rows * v0) break .{ b, o };
        } else return error.SharesOneRankEach;
        out[j] = .{ .rank = l.w.share.rank, .logits = other.logits + (logits - own.logits) / v0 * l.w.share.vocab.len() * 2 };
    }
    return out[0 .. e.local.len + 1];
}

/// Engine.draw over the held shares: sampled through the sampler's local placement, greedy by every share's top-1.
pub fn draw(e: anytype, logits: u64, rows: usize, first: u64, out: []u32) !void {
    var buf: [max_held]sampler.Local = undefined;
    const ls = try mine(e, logits, &buf);
    if (e.cur.sampling) |s| return e.smp.draw(e.stream, .local, e.spans, ls, rows, first, sampler.rule(s), out);
    var shares: [max_held]shard.Share = undefined;
    shares[0] = e.share;
    for (e.local, 1..) |*l, j| shares[j] = l.w.share;
    for (0..rows) |r| {
        for (ls, shares[0..ls.len]) |l, share| {
            var a: cuda.Args = .{};
            a.add(l.logits + r * share.vocab.len() * 2);
            a.add(@as(i64, @intCast(share.vocab.len())));
            a.add(@as(u32, @intCast(share.vocab.lo)));
            a.add(e.pairs.ptr + (r * share.world + share.rank) * pair_bytes);
            try cuda_pdl.launch(e.m.glue.top1, .{ .grid = .{ .x = 1 }, .block = .{ .x = 1024 } }, e.stream, &a);
        }
    }
    try e.stream.synchronize();
    const world = e.share.world;
    var all: [max_held * fw.window_rows][4]u32 = undefined;
    try cuda.memory.download(e.d, e.pairs.ptr, std.mem.asBytes(&all)[0 .. rows * world * pair_bytes]);
    for (0..rows) |r| out[r] = chance.pick(all[r * world ..][0..world], false).token;
}

test "full GLM-5.3's three shares: all on one rank, one each on three; two ranks and GLM-5.3-Flash's own cut" {
    const dsa: config.Config = .{ .shares = 3 };
    try std.testing.expectEqual(Held{ .first = 0, .count = 3, .total = 3 }, try held(&dsa, 0, 1));
    try std.testing.expectEqual(Held{ .first = 2, .count = 1, .total = 3 }, try held(&dsa, 2, 3));
    try std.testing.expectError(error.SharesNotOnRanks, held(&dsa, 0, 2));
    try std.testing.expectEqual(Held{ .first = 1, .count = 1, .total = 2 }, try held(&config.Config{}, 1, 2));
}

test "GLM-5.4 config: four ranks take a share each, one and three the three they had; full GLM-5.3 stays off four" {
    const dsa: config.Config = .{ .shares = 3 };
    var c = dsa;
    c.loop = .{ .prelude = 26, .body = 28, .coda = 24 };
    for (0..4) |r| {
        try std.testing.expectEqual(Held{ .first = r, .count = 1, .total = 4 }, try held(&c, r, 4));
        try std.testing.expectError(error.SharesNotOnRanks, held(&dsa, r, 4));
    }
    try std.testing.expectEqual(Held{ .first = 0, .count = 3, .total = 3 }, try held(&c, 0, 1));
    try std.testing.expectEqual(Held{ .first = 1, .count = 1, .total = 3 }, try held(&c, 1, 3));
    for ([_]usize{ 0, 2, 5, 6 }) |world| try std.testing.expectError(error.SharesNotOnRanks, held(&c, 0, world));
    c.shares = 4; // the checks' lone process of four
    try std.testing.expectEqual(Held{ .first = 0, .count = 4, .total = 4 }, try held(&c, 0, 1));
    try std.testing.expectError(error.SharesNotOnRanks, held(&c, 0, 2));
    c.shares = 3;
    c.kv_ranks = true;
    try std.testing.expectError(error.KvRanksThree, held(&c, 0, 4));
    try std.testing.expectEqual(Held{ .first = 2, .count = 1, .total = 3 }, try held(&c, 2, 3));
}

test "GLM-5.4 config: a fourth of every axis, 16 heads and 512 expert rows in every layer, the vocabulary in 128s" {
    var c: config.Config = .{ .dsa = true, .shares = 3, .hidden = 6144, .layers = 78, .vocab = 154880, .dense_layers = 3, .dense_inter = 12288, .moe_inter = 2048, .shared_inter = 2048, .kda_heads = 0, .mla_heads = 64, .loop = .{ .prelude = 26, .body = 28, .coda = 24 } };
    c.enableTfqAlign();
    var next: usize = 0;
    for (0..4) |r| {
        const s = try shard.Share.of(&c, r, 4);
        try std.testing.expectEqual([_]usize{ 16, 3072, 512 }, [_]usize{ s.mla.len(), s.dense.len(), s.shared.len() });
        for (0..c.layers) |i| try std.testing.expectEqual(@as(usize, 512), (try s.moeAt(&c, i)).len());
        try std.testing.expectEqual(next, s.vocab.lo);
        try std.testing.expectEqual(@as(usize, if (r < 2) 303 * 128 else 302 * 128), s.vocab.len());
        next = s.vocab.hi;
    }
    try std.testing.expectEqual(@as(usize, 154880), next);
}

test "held_shares.seq omits the MTP head cache when has_drafter is true" {
    const Fake = struct {
        var next: u64 = 1 << 30;
        fn alloc(out: *u64, n: usize) callconv(.c) cuda.abi.Result {
            out.* = next;
            next += std.mem.alignForward(u64, n + 1, 1 << 20);
            return 0;
        }
        fn free(_: u64) callconv(.c) cuda.abi.Result {
            return 0;
        }
        fn clear(_: u64, _: u8, _: usize) callconv(.c) cuda.abi.Result {
            return 0;
        }
    };
    var d: cuda.Driver = undefined;
    d.api.cuMemAlloc_v2 = Fake.alloc;
    d.api.cuMemFree_v2 = Fake.free;
    d.api.cuMemsetD8_v2 = Fake.clear;
    var layers: [3]weights.Layer = undefined;
    for (&layers, [_]bool{ false, true, false }) |*l, mla| l.mixer = if (mla) .{ .mla = undefined } else .{ .kda = undefined };
    const c: config.Config = .{};
    var e: @import("cuda_engine.zig").Engine = undefined;
    e.gpa = std.testing.allocator;
    e.d = &d;
    e.capacity = 4096;
    e.local = &.{};
    e.settings = .{ .kv8 = true };
    e.w = .{ .gpa = std.testing.allocator, .config = c, .share = try shard.Share.of(&c, 0, 2), .layers = &layers };
    e.mtp = true;
    e.has_drafter = false;
    var with_mtp = try seq(&e);
    defer with_mtp.st.deinit();
    e.has_drafter = true;
    var with_drafter = try seq(&e);
    defer with_drafter.st.deinit();
    try std.testing.expect(with_mtp.st.head and with_mtp.st.mtp_caches.pk_rows > 0 and with_mtp.st.mtp_caches.ls != 0);
    try std.testing.expect(!with_drafter.st.head);
    try std.testing.expectEqual(@as(usize, 0), with_drafter.st.mtp_caches.pk_rows);
    try std.testing.expectEqual(@as(u64, 0), with_drafter.st.mtp_caches.ls);
    try std.testing.expect(with_drafter.st.arena.buf.len < with_mtp.st.arena.buf.len);
}

test "GLM-5.4 config: a stream is charged every byte its state takes, its second key sets too" {
    const Fake = struct {
        var next: u64 = 1 << 30;
        var taken: u64 = 0;
        fn alloc(out: *u64, n: usize) callconv(.c) cuda.abi.Result {
            out.* = next;
            taken += n;
            next += std.mem.alignForward(u64, n + 1, 1 << 20);
            return 0;
        }
        fn free(_: u64) callconv(.c) cuda.abi.Result {
            return 0;
        }
        fn clear(_: u64, _: u8, _: usize) callconv(.c) cuda.abi.Result {
            return 0;
        }
    };
    var d: cuda.Driver = undefined;
    d.api.cuMemAlloc_v2 = Fake.alloc;
    d.api.cuMemFree_v2 = Fake.free;
    d.api.cuMemsetD8_v2 = Fake.clear;
    var layers: [3]weights.Layer = undefined;
    for (&layers) |*l| l.mixer = .{ .mla = undefined };
    var e: @import("cuda_engine.zig").Engine = undefined;
    e.gpa = std.testing.allocator;
    e.d = &d;
    e.capacity = 4096;
    e.local = &.{};
    e.settings = .{};
    e.mtp = false;
    e.has_drafter = false;
    for ([_]u32{ 0, 2 }) |body| {
        const c: config.Config = .{ .layers = layers.len, .loop = .{ .prelude = 1, .body = body } };
        e.w = .{ .gpa = std.testing.allocator, .config = c, .share = try shard.Share.of(&c, 0, 2), .layers = &layers };
        Fake.taken = 0;
        var q = try seq(&e);
        defer q.st.deinit();
        try std.testing.expectEqual(body > 0, q.st.loop != null);
        try std.testing.expectEqual(Fake.taken, seqBytes(&q));
        // the keys: in the arena, before the last words, which a kept state copies through to its end
        if (q.st.loop) |k| try std.testing.expect(k.buf.ptr >= q.st.arena.buf.ptr and k.buf.ptr + k.buf.len <= q.st.mtp_pos_dev);
    }
}
