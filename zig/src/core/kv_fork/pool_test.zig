//! Forks over a real page pool: the pages they keep, what their branches cost, and each way a fork ends.
const std = @import("std");
const kv = @import("kv_pool");
const api = @import("engine_api");
const radix = api.prompt_radix;
const forks = api.kv_fork.forks;
const Id = api.kv_fork.contract.Id;
const Pool = kv.Pool;
const testing = std.testing;
const gpa = testing.allocator;
const expect = testing.expect;
const expectEqual = testing.expectEqual;
const expectError = testing.expectError;

const page = 4;
const page_bytes = 100;
/// The largest pool and the longest prompt here.
const most = 144;
const longest = 40;

/// A family whose kept state is a copy on `blob` pool pages of its own, as those of the ring families are.
const Family = struct {
    pool: *Pool,
    blob: usize,
    fail_restore: bool = false,
    live: usize = 0,

    const State = struct { ids: [4]u32, n: usize };
    const VTable = radix.Snapshots.VTable;
    const listed: VTable = .{ .bytes = bytes, .save = save, .restore = restore, .drop = drop, .reclaimable = lent, .pool_pages = own };
    const silent: VTable = .{ .bytes = bytes, .save = save, .restore = restore, .drop = drop };
    const lending: VTable = .{ .bytes = bytes, .save = save, .restore = restore, .drop = drop, .reclaimable = lent };

    fn of(ptr: *anyopaque) *Family {
        return @ptrCast(@alignCast(ptr));
    }
    fn state(saved: radix.Saved) *State {
        return @ptrCast(@alignCast(saved));
    }
    fn bytes(ptr: *anyopaque, _: u32) u64 {
        return of(ptr).blob * page_bytes -| 30; // short of whole pages, which a fork must round up
    }
    fn save(ptr: *anyopaque, _: ?*anyopaque, _: u32) anyerror!radix.Saved {
        const f = of(ptr);
        const st = try gpa.create(State);
        errdefer gpa.destroy(st);
        st.n = f.blob;
        if (!f.pool.hold(st.ids[0..st.n])) return error.NoCachePages;
        f.live += 1;
        return st;
    }
    fn restore(ptr: *anyopaque, _: ?*anyopaque, _: radix.Saved) anyerror!void {
        if (of(ptr).fail_restore) return error.CopyFailed;
    }
    fn drop(ptr: *anyopaque, saved: radix.Saved) void {
        const f = of(ptr);
        for (own(ptr, saved)) |id| f.pool.release(id);
        gpa.destroy(state(saved));
        f.live -= 1;
    }
    fn own(_: *anyopaque, saved: radix.Saved) []const u32 {
        const st = state(saved);
        return st.ids[0..st.n];
    }
    fn lent(_: *anyopaque, _: radix.Saved) bool {
        return false;
    }
};

/// A stream in flight: its pages, the prompt it wrote to them, and the fork it named.
const Stream = struct { lease: kv.Lease, key: []const u32, fork: ?*forks.Fork = null };

/// A pool, the paged store over it with room for forks, the streams in flight and the words in each page's rows.
const World = struct {
    pool: Pool,
    family: Family,
    store: radix.Store,
    streams: std.ArrayList(Stream) = .empty,
    rows: [most][page]u32 = @splat(@splat(0)),
    now: i96 = 0,

    const Setup = struct { pages: usize, snaps: usize, forks: usize = 8, room: usize = most, blob: usize = 0, planned: bool = false, lookahead: u32 = 0, family: *const Family.VTable = &Family.listed };

    fn init(w: *World, o: Setup) !void {
        w.* = .{ .pool = try Pool.init(gpa, o.pages, page_bytes), .family = .{ .pool = &w.pool, .blob = o.blob }, .store = undefined };
        const rules: radix.Rules = .{ .page = page, .min_gap = 8, .min_prompt = 0, .planned = o.planned, .grid = if (o.planned) 8 else 0, .lookahead = o.lookahead };
        w.store = try radix.Store.init(gpa, .{ .ptr = &w.family, .vtable = o.family }, radix.pagesOf(Pool, &w.pool, page_bytes), rules);
        w.store.limit(.{ .pages = o.pages, .snaps = o.snaps });
        w.store.forks.limits = .{ .forks = o.forks, .pages = o.room };
        try w.pool.joinReclaim(.{ .ctx = &w.store, .call = reclaim });
    }

    fn reclaim(ctx: *anyopaque, want: usize) bool {
        const s: *radix.Store = @ptrCast(@alignCast(ctx));
        return s.reclaim(want);
    }

    /// A request as a backend admits one: it resumes, promises the rest of its pages, writes its rows and keeps.
    fn admit(w: *World, q: radix.Query, history: u32, need: usize) !u32 {
        var adopted: std.ArrayList(u32) = .empty;
        defer adopted.deinit(gpa);
        const plan = try w.store.begin(gpa, q, history, &.{}, null, &adopted);
        defer plan.deinit(gpa);
        var l: kv.Lease = .{};
        errdefer w.pool.finish(&l);
        try w.pool.adopt(&l, adopted.items);
        try w.pool.promise(&l, need - adopted.items.len);
        try w.pool.cover(&l, need, null);
        for (q.key[plan.from..], plan.from..) |t, at| {
            const id = l.ids.items[at / page];
            try expectEqual(@as(u32, 1), w.pool.holders(id)); // a page anybody else holds is never written
            w.rows[id][at % page] = t;
        }
        for (plan.marks) |m| {
            var path: [longest / page]u32 = undefined;
            const n = m / page;
            const kept = w.store.keep(q, m, null, l.ids.items[0..n], path[0..n]);
            for (path[0..kept.shared], 0..) |id, i| try w.pool.share(&l, i, id);
        }
        try w.streams.append(gpa, .{ .lease = l, .key = q.key });
        return plan.from;
    }

    /// A request that names fork `id`, as the host will admit one: it holds the fork from here until it ends.
    fn descend(w: *World, id: Id, q: radix.Query, history: u32, need: usize) !u32 {
        const x = try forks.attach(&w.store, id, null, q, w.now);
        errdefer forks.detach(&w.store, x, w.now);
        const from = try w.admit(q, history, need);
        forks.honoured(x, from) catch |e| {
            w.end(w.streams.items.len - 1);
            return e;
        };
        w.streams.items[w.streams.items.len - 1].fork = x;
        return from;
    }

    fn end(w: *World, i: usize) void {
        var x = w.streams.swapRemove(i);
        w.pool.finish(&x.lease);
        if (x.fork) |f| forks.detach(&w.store, f, w.now);
    }

    /// `key` sent once and answered: what the store keeps of it is all that stays.
    fn send(w: *World, key: []const u32, history: u32, need: usize) !void {
        _ = try w.admit(.of(key), history, need);
        w.end(w.streams.items.len - 1);
    }

    fn open(w: *World, id: u8, key: []const u32, base: u32) forks.Error!*forks.Fork {
        return forks.open(&w.store, .{ .id = @splat(id), .q = .of(key), .base = base, .ttl_ns = 10 }, w.now);
    }

    /// A page's holders are the streams mapping it, the tree, the state it is part of and the forks, each once.
    fn check(w: *World) !void {
        const n = w.pool.total();
        var refs: [most]u32 = @splat(0);
        var leased: [most]u32 = @splat(0);
        var names: [most]u32 = @splat(0);
        for (w.streams.items) |x| for (x.lease.ids.items) |id| {
            refs[id] += 1;
            leased[id] += 1;
        };
        try w.held(w.store.tree.root, &refs);
        for (w.store.forks.list.items) |x| for (x.pages) |id| {
            names[id] += 1;
        };
        for (names[0..n], 0..) |count, id| {
            try expectEqual(count, w.store.forks.holds.counts.get(@intCast(id)) orelse 0);
            if (count == 0) continue;
            try expect(refs[id] > leased[id]); // the tree or its state holds it too: it is not reclaimable
            refs[id] += 1;
        }
        try testing.expectEqualSlices(u32, refs[0..n], w.pool.refs);
        try testing.expectEqualSlices(u32, leased[0..n], w.pool.leased);
        for (w.streams.items) |x| for (x.key, 0..) |t, at| {
            try expectEqual(t, w.rows[x.lease.ids.items[at / page]][at % page]); // it reads its own prompt back
        };
    }

    fn held(w: *World, n: *radix.Node, refs: *[most]u32) anyerror!void {
        for (n.pages) |id| refs[id] += 1;
        if (n.entry) |e| for (Family.own(&w.family, e.saved.?)) |id| {
            refs[id] += 1;
        };
        var pins: u32 = 0;
        for (w.store.forks.list.items) |x| pins += @intFromBool(x.node == n);
        try expectEqual(pins, n.pins);
        for (n.kids.items) |k| try w.held(k, refs);
    }

    /// Every stream ends and the store closes with its forks: each page is free again and no state is left.
    fn close(w: *World) !void {
        while (w.streams.items.len > 0) w.end(0);
        w.streams.deinit(gpa);
        w.pool.leaveReclaim(&w.store);
        w.store.deinit();
        defer w.pool.deinit();
        try expectEqual(w.pool.total(), w.pool.nfree);
        try expectEqual(@as(usize, 0), w.family.live);
    }
};

/// `n` words of conversation `k`; no two conversations share one.
fn words(comptime n: usize, k: u32) [n]u32 {
    var out: [n]u32 = undefined;
    for (&out, 0..) |*t, i| t.* = 100 * k + @as(u32, @intCast(i));
    return out;
}

/// The first `n` words of conversation `k`, then five of branch `own`.
fn branch(comptime n: usize, k: u32, own: u32) [n + 5]u32 {
    var out: [n + 5]u32 = undefined;
    out[0..n].* = words(n, k);
    for (out[n..], 0..) |*t, i| t.* = 9000 + 100 * own + @as(u32, @intCast(i));
    return out;
}

test "a busy store evicts a trunk nobody forked, and keeps a forked one for its branches" {
    for ([_]bool{ false, true }) |forked| {
        var w: World = undefined;
        try w.init(.{ .pages = 16, .snaps = 2 });
        const trunk = words(17, 1);
        try w.send(&trunk, 16, 5);
        if (forked) try expectEqual(@as(u32, 16), (try w.open(1, &trunk, 16)).at);
        for (2..5) |k| {
            const other = words(17, @intCast(k));
            try w.send(&other, 16, 5);
        }
        const key = branch(16, 1, 0);
        try expectEqual(@as(u32, if (forked) 16 else 0), try w.admit(.of(&key), 16, 6));
        try w.check();
        try w.close();
    }
}

test "sixty-four branches share one trunk's pages and write only their own" {
    var w: World = undefined;
    try w.init(.{ .pages = 144, .snaps = 4 });
    const trunk = words(33, 1);
    try w.send(&trunk, 32, 9);
    const x = try w.open(1, &trunk, 32);
    try expectEqual(@as(usize, 8), x.pages.len);
    var keys: [64][37]u32 = undefined;
    for (&keys, 0..) |*key, b| {
        key.* = branch(32, 1, @intCast(b));
        try expectEqual(@as(u32, 32), try w.descend(@splat(1), .of(key), 32, 10));
    }
    try w.check();
    try expectEqual(@as(usize, 8), w.pool.nfree); // 8 shared pages and 2 a branch; 64 copies would take 640
    for (x.pages) |id| try expectEqual(@as(u32, 64 + 2), w.pool.holders(id)); // the streams, the tree, the forks
    try expectEqual(@as(u32, 64), try forks.close(&w.store, @splat(1), null, w.now)); // deleted while they all run
    while (w.streams.items.len > 0) {
        w.end(0);
        try w.check();
    }
    try expectEqual(@as(usize, 0), w.store.forks.list.items.len); // it went with its last branch
    try w.close();
}

test "the forks' room leaves a lone largest request its pages; four pages more would not" {
    for ([_]usize{ forks.room(32, 12, 8, 0), forks.room(32, 12, 8, 0) + 4 }, [_]bool{ true, false }) |cap, fits| {
        var w: World = undefined;
        try w.init(.{ .pages = 32, .snaps = 8, .room = cap });
        const trunks = [_][33]u32{ words(33, 1), words(33, 2), words(33, 3) };
        for (&trunks) |*t| try w.send(t, 32, 9);
        for (trunks[0..2], 1..) |*t, id| _ = try w.open(@intCast(id), t, 32);
        const third = w.open(3, &trunks[2], 32);
        if (fits) try expectError(error.ForkRoom, third) else _ = try third;
        try w.check();
        try expectEqual(@as(usize, if (fits) 16 else 24), w.store.forks.holds.count());
        try expectEqual(fits, w.pool.fits(12));
        const largest = words(33, 9);
        const alone = w.admit(.of(&largest), 32, 12);
        if (fits) try expectEqual(@as(u32, 0), try alone) else try expectError(error.LaneMemory, alone);
        try w.check();
        try w.close();
    }
}

test "the room counts the own pages of states kept below a fork, which no reclaim reaches" {
    for ([_]usize{ forks.room(32, 12, 4, 2), forks.room(32, 12, 4, 0) }, [_]bool{ true, false }) |cap, fits| {
        var w: World = undefined;
        try w.init(.{ .pages = 32, .snaps = 4, .blob = 2, .room = cap });
        const trunk = words(33, 1);
        try w.send(trunk[0..17], 16, 5);
        try w.send(trunk[0..25], 24, 7);
        try w.send(&trunk, 32, 9); // states at 16, 24 and 32, two pages each beside the path's
        const other = words(33, 2);
        try w.send(&other, 32, 9);
        _ = try w.open(1, &trunk, 32);
        const second = w.open(2, &other, 32);
        if (fits) try expectError(error.ForkRoom, second) else _ = try second;
        try w.check();
        const largest = words(33, 9);
        const alone = w.admit(.of(&largest), 32, 12);
        if (fits) try expectEqual(@as(u32, 0), try alone) else try expectError(error.LaneMemory, alone);
        try w.check();
        try w.close();
    }
}

test "a branch names its fork's key and salt, repeats every token, and has a chunk start at the fork" {
    var w: World = undefined;
    try w.init(.{ .pages = 32, .snaps = 4, .planned = true });
    const alice: forks.Owner = @as([32]u8, @splat(1));
    const bob: forks.Owner = @as([32]u8, @splat(2));
    const trunk = words(17, 1);
    for ([_]u32{ 8, 16 }) |at| {
        _ = try w.admit(.salted(trunk[0 .. at + 1], 7), at, at / page + 1);
        w.end(0);
    }
    const s = &w.store;
    const id: Id = @splat(1);
    _ = try forks.open(s, .{ .id = id, .owner = alice, .q = .salted(&trunk, 7), .base = 16, .ttl_ns = 10 }, 0);
    const key = branch(16, 1, 0);
    const q: radix.Query = .salted(&key, 7);
    try expectError(error.ForkNotFound, forks.attach(s, id, bob, q, 0)); // no different from an id that never was
    try expectError(error.ForkNotFound, forks.attach(s, id, null, q, 0));
    try expectError(error.ForkNotFound, forks.attach(s, @splat(2), alice, q, 0));
    try expectError(error.ForkNotFound, forks.close(s, id, bob, 0));
    var edited = key;
    edited[3] += 1;
    try expectError(error.ForkMismatch, forks.attach(s, id, alice, .salted(&edited, 7), 0));
    try expectError(error.ForkMismatch, forks.attach(s, id, alice, .of(&key), 0));
    try expectError(error.ForkMismatch, forks.attach(s, id, alice, .salted(key[0..16], 7), 0)); // it adds nothing
    var planned = q;
    for ([_][]const u32{ &.{12}, &.{ 8, 12 } }) |starts| { // a chunk from 12 runs across the fork
        planned.starts = starts;
        try expectError(error.ForkUnaligned, forks.attach(s, id, alice, planned, 0)); // nor will the state at 8 do
    }
    var partly = q;
    partly.prompt_len += 1; // a key that does not name every row resumes nothing
    try expectError(error.ForkUnaligned, forks.attach(s, id, alice, partly, 0));
    planned.starts = &.{ 12, 16 };
    forks.detach(s, try forks.attach(s, id, alice, planned, 0), 0);
    forks.detach(s, try forks.attach(s, id, alice, q, 0), 0);
    try expectEqual(@as(u32, 0), s.forks.list.items[0].users); // a refusal takes no hold
    try w.check();
    try w.close();
}

test "a fork in use outlives its time and its delete, and idle time starts over with each use" {
    var w: World = undefined;
    try w.init(.{ .pages = 16, .snaps = 2 });
    const s = &w.store;
    const trunk = words(17, 1);
    try w.send(&trunk, 16, 5);
    const key = branch(16, 1, 0);
    _ = try w.open(1, &trunk, 16);
    const x = try forks.attach(s, @splat(1), null, .of(&key), 9);
    forks.expire(s, 1000);
    try expectEqual(@as(usize, 1), s.forks.list.items.len);
    try expectEqual(@as(u32, 1), try forks.close(s, @splat(1), null, 1000));
    try expectError(error.ForkNotFound, forks.close(s, @splat(1), null, 1000));
    try expectError(error.ForkNotFound, forks.attach(s, @splat(1), null, .of(&key), 1000));
    try expectEqual(@as(usize, 4), s.forks.holds.count()); // the request that has it still resumes on its pages
    try w.check();
    forks.detach(s, x, 1001);
    try expectEqual(@as(usize, 0), s.forks.list.items.len + s.forks.holds.count() + s.forks.states);
    try w.check();
    w.now = 2000;
    _ = try w.open(2, &trunk, 16);
    for ([_]i96{ 2009, 2018 }) |now| forks.detach(s, try forks.attach(s, @splat(2), null, .of(&key), now), now);
    try expectError(error.ForkNotFound, forks.attach(s, @splat(2), null, .of(&key), 2028)); // ten idle
    try w.check();
    try w.close();
}

const Loss = enum { clear, flush_to_one, forget_prefix, forget, failed_restore };

test "a state dropped under its fork refuses the fork's branches by name, and no other fork's" {
    for (std.enums.values(Loss)) |how| {
        var w: World = undefined;
        try w.init(.{ .pages = 32, .snaps = 4 });
        const s = &w.store;
        const trunks = [_][17]u32{ words(17, 1), words(17, 2) };
        const keys = [_][21]u32{ branch(16, 1, 0), branch(16, 2, 0) };
        for (&trunks) |*t| try w.send(t, 16, 5);
        for (&trunks, 1..) |*t, id| _ = try w.open(@intCast(id), t, 16);
        const x = try forks.attach(s, @splat(1), null, .of(&keys[0]), 0);
        switch (how) {
            .clear => _ = s.clear(),
            .flush_to_one => _ = try s.flush(1),
            .forget_prefix => {
                _ = try s.forgetPrefix(trunks[0][0..3], 5);
                try expectEqual(@as(usize, 2), s.forks.states); // another salt's prefix
                _ = try s.forgetPrefix(trunks[0][0..3], null);
            },
            .forget => s.forget(.of(&keys[0]), 16),
            .failed_restore => {
                w.family.fail_restore = true;
                try expectError(error.ForkLost, w.descend(@splat(1), .of(&keys[0]), 16, 6));
                w.family.fail_restore = false;
            },
        }
        const all = how == .clear or how == .flush_to_one;
        try expect(x.node == null and x.users == 1); // the request that has it is told by name, not left dangling
        try expectError(error.ForkLost, forks.attach(s, @splat(1), null, .of(&keys[0]), 0));
        const other = forks.attach(s, @splat(2), null, .of(&keys[1]), 0);
        if (all) try expectError(error.ForkLost, other) else _ = try other;
        try expectEqual(@as(usize, if (all) 0 else 4), s.forks.holds.count());
        try w.check();
        try w.close();
    }
}

test "forks are few, off until given room, and leave one kept state to other prompts" {
    var w: World = undefined;
    try w.init(.{ .pages = 32, .snaps = 2, .forks = 3 });
    const first = words(17, 1);
    const second = words(17, 2);
    try w.send(&first, 16, 5);
    try w.send(&second, 16, 5);
    _ = try w.open(1, &first, 16);
    try expectError(error.ForkRoom, w.open(2, &second, 16));
    _ = try w.open(3, &first, 16);
    _ = try w.open(4, &first, 16);
    try expectError(error.TooManyForks, w.open(5, &first, 16));
    try expectEqual(@as(usize, 4), w.store.forks.holds.count()); // three forks of one state hold its pages once
    try expectEqual(@as(usize, 1), w.store.forks.states);
    try w.check();
    w.store.forks.limits = .{};
    try expectError(error.ForkUnsupported, w.open(6, &first, 16));
    try w.close();
}

test "a fork covers the whole base or says so, and never makes a state of its own" {
    var w: World = undefined;
    try w.init(.{ .pages = 32, .snaps = 4 });
    const trunk = words(33, 1);
    try w.send(&trunk, 16, 9); // kept at 16 alone
    try expectError(error.ForkNotCached, w.open(1, &trunk, 32));
    const x = try forks.open(&w.store, .{ .id = @splat(1), .q = .of(&trunk), .base = 32, .least = 16, .ttl_ns = 10 }, 0);
    try expectEqual(@as(u32, 16), x.at);
    try expectEqual(@as(u32, 16), (try w.open(2, &trunk, 19)).at); // 19 is inside a page: the edge below it
    try expectError(error.ForkNotCached, w.open(3, &trunk, 15));
    try expectEqual(@as(usize, 1), w.store.tree.snaps);
    try w.check();
    try w.close();
}

test "a fork pins no state that read past the shared text, so a branch may go on from there with any token" {
    for ([_]bool{ false, true }, [_]u32{ 12, 8 }) |planned, below| {
        var w: World = undefined;
        try w.init(.{ .pages = 32, .snaps = 4, .planned = planned, .lookahead = 1 });
        const trunk = words(18, 1);
        try w.send(&trunk, 16, 5); // its state at 16 read token 16, which only this prompt need have
        try expectError(error.ForkNotCached, w.open(1, &trunk, 16));
        try expectEqual(@as(u32, 16), (try w.open(1, &trunk, 17)).at); // one token further, every branch has it
        const longer = branch(17, 1, 0);
        try expectEqual(@as(u32, 16), try w.descend(@splat(1), .of(&longer), 17, 6));
        const early = branch(16, 1, 1);
        try expectError(error.ForkMismatch, w.descend(@splat(1), .of(&early), 16, 6)); // not what the state read
        const other = words(18, 2);
        try w.send(other[0..14], 12, 4);
        try w.send(&other, 16, 5);
        try expectEqual(below, (try w.open(2, &other, 16)).at); // not at 16, though a state is there
        const key = branch(16, 2, 0);
        try expectEqual(below, try w.descend(@splat(2), .of(&key), 16, 6));
        try w.check();
        try w.close();
    }
}

test "a state's own pages are held with it, or counted against the room when its family does not list them" {
    for ([_]bool{ true, false }) |lists| {
        var w: World = undefined;
        try w.init(.{ .pages = 16, .snaps = 2, .blob = 2, .family = if (lists) &Family.listed else &Family.silent });
        const trunk = words(17, 1);
        try w.send(&trunk, 16, 5);
        const x = try w.open(1, &trunk, 16);
        try expectEqual(@as(usize, if (lists) 6 else 4), x.pages.len);
        try expectEqual(@as(usize, if (lists) 0 else 2), w.store.forks.unlisted);
        try w.check();
        const claims = w.pool.available() + w.pool.reclaimable();
        try expectEqual(@as(usize, if (lists) 10 else 12), claims);
        try expectEqual(lists, w.store.reclaim(claims)); // unlisted, the pool promises two pages it cannot free
        w.store.forks.limits.pages = 5;
        try expectError(error.ForkRoom, w.open(2, &trunk, 16));
        try w.check();
        try w.close();
    }
    var w: World = undefined;
    try w.init(.{ .pages = 16, .snaps = 2, .family = &Family.lending });
    const trunk = words(17, 1);
    try w.send(&trunk, 16, 5);
    try expectError(error.ForkUnsupported, w.open(1, &trunk, 16)); // its states lend pages it does not list
    try w.close();
}

test "a fork that runs out of memory holds nothing" {
    var w: World = undefined;
    try w.init(.{ .pages = 16, .snaps = 2 });
    const trunk = words(17, 1);
    try w.send(&trunk, 16, 5);
    var failures: usize = 0;
    while (true) : (failures += 1) {
        var fa = testing.FailingAllocator.init(gpa, .{ .fail_index = failures });
        w.store.tree.gpa = fa.allocator();
        const got = w.open(1, &trunk, 16);
        w.store.tree.gpa = gpa;
        if (got) |_| break else |e| try expectEqual(error.OutOfMemory, e);
        try expectEqual(@as(usize, 0), w.store.forks.list.items.len + w.store.forks.states);
        try w.check();
        w.store.forks.list.clearAndFree(gpa); // each try allocates everything again
    }
    try expect(failures > 3); // the fork, its place in the list, its pages and their holds
    try w.check();
    try w.close();
}

/// What the random runs met.
const Met = struct { opened: usize = 0, branched: usize = 0, ahead: usize = 0, refused: usize = 0, lost: usize = 0, alone: usize = 0 };

/// One random run of prompts, forks, branches, deletes, flushes and failures, recounted after every step.
fn run(seed: usize, met: *Met) !void {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    const blob = seed % 3;
    const snaps = 3 + seed % 3;
    const pages = 11 + snaps * blob + 9 + seed % 13;
    const ahead: u32 = @intFromBool(seed % 2 == 1);
    var w: World = undefined;
    try w.init(.{ .pages = pages, .snaps = snaps, .forks = 4, .room = forks.room(pages, 11, snaps, blob), .blob = blob, .lookahead = ahead });
    for (0..80) |serial| {
        w.now += rnd.uintLessThan(u8, 3);
        w.family.fail_restore = rnd.uintLessThan(u8, 12) == 0;
        const k = rnd.uintLessThan(u8, 3);
        const history = 8 * (1 + rnd.uintLessThan(u32, 4));
        const key = try arena.allocator().alloc(u32, history + 1 + rnd.uintLessThan(u32, 7));
        // the first 8 words are every conversation's
        for (key, 0..) |*t, i| t.* = if (i < 8) @intCast(i) else 1000 * (@as(u32, k) + 1) + @as(u32, @intCast(i));
        const live = w.store.forks.list.items;
        switch (rnd.uintLessThan(u8, 14)) {
            0...3 => if (w.admit(.of(key), history, 11)) |_| {} else |e| if (e != error.LaneMemory) return e,
            4...5 => {
                const base = history + rnd.uintLessThan(u32, 2);
                var id: Id = @splat(k);
                id[1] = @intCast(serial);
                id[2] = @intCast(base);
                const o: forks.Open = .{ .id = id, .q = .of(key), .base = base, .least = if (rnd.boolean()) 1 else null, .ttl_ns = 12 };
                if (forks.open(&w.store, o, w.now)) |x| {
                    try expect(x.at + ahead <= base); // its state read only what every branch repeats
                    met.opened += 1;
                } else |e| if (e == error.OutOfMemory) return e;
            },
            6...9 => if (live.len > 0) {
                const x = live[rnd.uintLessThan(usize, live.len)];
                const at = x.at;
                const id = x.id; // attaching may free `x`, its time over
                const shared = rnd.intRangeAtMost(u32, at + ahead, id[2]); // how much of the base it repeats
                const mine = try arena.allocator().alloc(u32, shared + 1 + rnd.uintLessThan(u32, 7));
                for (mine, 0..) |*t, i| t.* = if (i < 8) @intCast(i) else 1000 * (@as(u32, id[0]) + 1) + @as(u32, @intCast(i));
                for (mine[shared..]) |*t| t.* = 9000 + @as(u32, @intCast(serial));
                if (w.descend(id, .of(mine), @intCast(mine.len - 1), 10 + rnd.uintLessThan(usize, 2))) |from| {
                    try expect(from >= at);
                    met.branched += 1;
                    met.ahead += ahead;
                } else |e| switch (e) {
                    error.ForkLost => met.lost += 1,
                    error.LaneMemory, error.ForkNotFound => met.refused += 1,
                    else => return e, // a branch that repeats its fork's words is never a mismatch, nor unaligned
                }
            },
            10...11 => if (w.streams.items.len > 0) w.end(rnd.uintLessThan(usize, w.streams.items.len)),
            12 => if (live.len > 0) {
                const id = live[0].id;
                _ = forks.close(&w.store, id, null, w.now) catch 0;
            },
            else => switch (rnd.uintLessThan(u8, 4)) {
                0 => _ = try w.store.flush(rnd.uintLessThan(u32, 3)),
                1 => _ = try w.store.forgetPrefix(key[0..@min(key.len, 9 + rnd.uintLessThan(usize, 8))], null),
                else => {
                    while (w.streams.items.len > 0) w.end(0);
                    _ = try w.admit(.of(key), history, 11); // alone, the largest request fits beside the forks
                    met.alone += w.store.forks.states;
                },
            },
        }
        try w.check();
    }
    try w.close();
}

test "random forks, branches, deletes, flushes and failed restores leave every count exact" {
    var met: Met = .{};
    for (0..200) |seed| try run(seed, &met);
    try expect(met.opened > 0 and met.branched > met.ahead and met.ahead > 0 and met.refused > 0 and met.lost > 0 and met.alone > 0);
}
