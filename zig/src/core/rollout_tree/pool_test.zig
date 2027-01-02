//! Rollout trees over a real page pool and its forks: branches on shared pages draw what each would draw alone.
const std = @import("std");
const kv = @import("kv_pool");
const api = @import("engine_api");
const lanes = @import("lanes");
const radix = api.prompt_radix;
const forks = api.kv_fork.forks;
const rollout = api.rollout_tree;
const tree = rollout.tree;
const rc = rollout.receipt;
const Pool = kv.Pool;
const Digest = rc.Digest;
const Id = tree.Id;
const testing = std.testing;
const gpa = testing.allocator;
const expect = testing.expect;
const expectEqual = testing.expectEqual;

const page = 4;
const most = 200;
const max_new = 5;
const spec: rc.Spec = .{ .model = @splat(1), .contract = @splat(2), .sampling = .{ .seed = 7 }, .max_new = max_new };

/// A family whose kept state is a byte beside the pages.
const Family = struct {
    live: usize = 0,
    fail: bool = false,
    byte: u8 = 0,

    fn of(p: *anyopaque) *Family {
        return @ptrCast(@alignCast(p));
    }
    fn bytes(_: *anyopaque, _: u32) u64 {
        return 1;
    }
    fn save(p: *anyopaque, _: ?*anyopaque, _: u32) anyerror!radix.Saved {
        of(p).live += 1;
        return @ptrCast(&of(p).byte);
    }
    fn restore(p: *anyopaque, _: ?*anyopaque, _: radix.Saved) anyerror!void {
        if (of(p).fail) return error.CopyFailed;
    }
    fn drop(p: *anyopaque, _: radix.Saved) void {
        of(p).live -= 1;
    }
    const vtable: radix.Snapshots.VTable = .{ .bytes = bytes, .save = save, .restore = restore, .drop = drop };
};

/// One request in flight: its pages, how many rows they hold, and the fork it named.
const Live = struct {
    step: tree.Step,
    lease: kv.Lease = .{},
    rows: usize,
    drawn: std.ArrayList(u32) = .empty,
    fork: ?*forks.Fork = null,
};

/// A server of one tree: a page pool, the paged store over it with its forks, and the words in each page's rows.
const World = struct {
    pool: Pool,
    family: Family = .{},
    store: radix.Store,
    pins: rollout.Pins,
    tree: tree.Tree,
    live: std.ArrayList(Live) = .empty,
    rows: [most][page]u32 = @splat(@splat(0)),
    now: i96 = 0,
    /// Forks the store gave no room, and trunks left without one.
    refused: u32 = 0,
    unpinned: u32 = 0,

    const Setup = struct { limits: tree.Limits, pages: usize = most, forks: usize = 8, room: usize = most };

    fn init(w: *World, o: Setup, trunk: []const u32) !void {
        w.* = .{ .pool = try Pool.init(gpa, o.pages, 100), .store = undefined, .pins = undefined, .tree = undefined };
        const family: radix.Snapshots = .{ .ptr = &w.family, .vtable = &Family.vtable };
        const rules: radix.Rules = .{ .page = page, .min_gap = 8, .min_prompt = 0 };
        w.store = try radix.Store.init(gpa, family, radix.pagesOf(Pool, &w.pool, 100), rules);
        w.store.limit(.{ .pages = o.pages, .snaps = 12 });
        w.store.forks.limits = .{ .forks = o.forks, .pages = o.room };
        try w.pool.joinReclaim(.{ .ctx = &w.store, .call = reclaim });
        w.pins = .{ .store = &w.store, .nonce = @splat(9), .ttl_ns = 50 };
        w.tree = try tree.Tree.init(gpa, spec, o.limits, trunk);
    }

    fn reclaim(ctx: *anyopaque, want: usize) bool {
        const s: *radix.Store = @ptrCast(@alignCast(ctx));
        return s.reclaim(want);
    }

    /// Does all the tree asks for now.
    fn starts(w: *World) !void {
        while (w.tree.next()) |step| switch (step) {
            .cancel => {}, // the request goes on and its answer comes too late
            .drop => |pin| w.pins.close(pin, w.now),
            .fill, .run => |s| w.send(step, s) catch |e| switch (e) {
                error.LaneMemory => return w.fails(step, null),
                error.ForkLost, error.ForkNotFound => try w.fails(step, s.from),
                else => return e,
            },
        };
    }

    /// One request, as a backend admits it: it holds its fork, takes the kept pages and writes the other rows.
    fn send(w: *World, step: tree.Step, s: tree.Start) !void {
        const words = try w.tree.text(gpa, s.id);
        defer gpa.free(words);
        const q: radix.Query = .of(words);
        var l: Live = .{ .step = step, .rows = words.len };
        if (s.from) |pin| l.fork = try w.pins.attach(pin, q, w.now);
        errdefer if (l.fork) |x| forks.detach(&w.store, x, w.now);
        var adopted: std.ArrayList(u32) = .empty;
        defer adopted.deinit(gpa);
        const plan = try w.store.begin(gpa, q, w.pins.history(q.prompt_len), &.{}, null, &adopted);
        defer plan.deinit(gpa);
        errdefer w.pool.finish(&l.lease);
        try w.pool.adopt(&l.lease, adopted.items);
        if (l.fork) |x| try forks.honoured(x, plan.from);
        const need = std.math.divCeil(usize, words.len + max_new, page) catch unreachable;
        try w.pool.promise(&l.lease, need - adopted.items.len);
        try w.pool.cover(&l.lease, need, null);
        for (words[plan.from..], plan.from..) |t, at| try w.write(&l, at, t);
        for (plan.marks) |m| {
            var path: [most]u32 = undefined;
            const n = m / page;
            const kept = w.store.keep(q, m, null, l.lease.ids.items[0..n], path[0..n]);
            for (path[0..kept.shared], 0..) |id, i| w.pool.share(&l.lease, i, id);
        }
        try w.live.append(gpa, l);
        w.tree.resumed(plan.from);
    }

    fn write(w: *World, l: *const Live, at: usize, t: u32) !void {
        const id = l.lease.ids.items[at / page];
        try expectEqual(@as(u32, 1), w.pool.holders(id)); // a page anybody else holds is never written
        w.rows[id][at % page] = t;
    }

    fn fails(w: *World, step: tree.Step, lost: ?tree.Pin) !void {
        if (lost) |pin| w.tree.lost(pin);
        if (step == .run) w.tree.failed(step.run.id) else try w.tree.unfilled(step.fill.id, true);
    }

    /// One token of request `i`, drawn from the rows its pages hold; whether it was the last.
    fn draws(w: *World, i: usize) !bool {
        const l = &w.live.items[i];
        if (l.step == .fill) return true;
        var history: std.ArrayList(u32) = .empty;
        defer history.deinit(gpa);
        for (0..l.rows) |at| try history.append(gpa, w.rows[l.lease.ids.items[at / page]][at % page]);
        const t = lanes.fake.next(history.items, w.tree.sampling(l.step.run.id), l.rows);
        try w.write(l, l.rows, t);
        l.rows += 1;
        try l.drawn.append(gpa, t);
        return t % 5 == 0 or l.drawn.items.len == max_new;
    }

    /// Request `i` ends: its pages go back, and a fill's text is forked.
    fn ends(w: *World, i: usize) !void {
        var l = w.live.swapRemove(i);
        defer l.drawn.deinit(gpa);
        switch (l.step) {
            .fill => |s| {
                const words = try w.tree.text(gpa, s.id);
                defer gpa.free(words);
                const pin: tree.Pin = .{ .node = s.id, .fill = w.tree.nodes.items[s.id].fill };
                if (w.pins.open(pin, .of(words), w.now)) |_| w.tree.filled(s.id) else |e| {
                    w.refused += @intFromBool(e == error.ForkRoom or e == error.TooManyForks);
                    w.tree.unfilled(s.id, false) catch { // a flush came between: the next step tries once more
                        w.unpinned += 1;
                        try expect(w.unpinned < 20);
                    };
                }
            },
            .run => |s| try w.tree.ended(s.id, l.drawn.items, finishOf(l.drawn.items)),
            else => unreachable,
        }
        w.pool.finish(&l.lease);
        if (l.fork) |x| forks.detach(&w.store, x, w.now);
    }

    /// Closes the tree and the store: every fork is closed by name, and each page is free again.
    fn close(w: *World) !Digest {
        const got = try w.tree.head(gpa);
        w.tree.prune(tree.trunk);
        try w.starts();
        try expectEqual(@as(usize, 0), w.store.forks.list.items.len);
        w.tree.deinit();
        w.live.deinit(gpa);
        w.pool.leaveReclaim(&w.store);
        w.store.deinit();
        defer w.pool.deinit();
        try expectEqual(w.pool.total(), w.pool.nfree);
        try expectEqual(@as(usize, 0), w.family.live);
        return got;
    }
};

/// The end token of these tests is any multiple of five.
fn finishOf(drawn: []const u32) rc.Finish {
    return if (drawn[drawn.len - 1] % 5 == 0) .stop else .length;
}

test "a fork's name is its own: no other node, fill or tree gives it" {
    const one: rollout.Pins = .{ .store = undefined, .nonce = @splat(9) };
    const two: rollout.Pins = .{ .store = undefined, .nonce = @splat(8) };
    const first = one.name(.{ .node = 1, .fill = 2 });
    try expectEqual(first, one.name(.{ .node = 1, .fill = 2 }));
    for ([_]api.kv_fork.contract.Id{
        one.name(.{ .node = 2, .fill = 2 }),
        one.name(.{ .node = 1, .fill = 1 }),
        one.name(.{ .node = 2, .fill = 1 }),
        two.name(.{ .node = 1, .fill = 2 }),
    }) |other| try expect(!std.mem.eql(u8, &first, &other));
}

fn trunkOf(comptime n: usize) [n]u32 {
    var out: [n]u32 = undefined;
    for (&out, 0..) |*t, i| t.* = 100 + @as(u32, @intCast(i));
    return out;
}

test "sixteen rollouts share one trunk's pages, and prefill it once between them" {
    var w: World = undefined;
    const trunk = trunkOf(33);
    try w.init(.{ .limits = .{ .width = 16, .pins = 1 } }, &trunk);
    for (0..16) |i| _ = try w.tree.branch(tree.trunk, @intCast(i), &.{ @intCast(i), 1, 2, 3, 4 });
    try w.starts();
    try expectEqual(@as(usize, 1), w.live.items.len); // the fill, which all of them wait for
    try w.ends(0);
    try w.starts();
    try expectEqual(@as(usize, 16), w.live.items.len);
    try expectEqual(@as(usize, most - 8 - 16 * 3), w.pool.nfree); // 8 pages of trunk, and 3 of each one's own
    const prefilled = w.tree.stats.prompt_tokens - w.tree.stats.resumed_tokens;
    try expectEqual(@as(u64, 33 + 16 * 6), prefilled); // alone, they would prefill 16 * 38
    while (w.live.items.len > 0) if (try w.draws(0)) try w.ends(0);
    for (1..17) |id| try alone(&w.tree, @intCast(id));
    _ = try w.close();
}

/// Branch `id` drew what its prompt and its seed draw with no tree, no pool and nothing shared.
fn alone(t: *const tree.Tree, id: Id) !void {
    const words = try t.text(gpa, id);
    defer gpa.free(words);
    const record = try t.record(id);
    const s = t.sampling(id);
    for (record.prompt_len..words.len) |at| try expectEqual(lanes.fake.next(words[0..at], s, at), words[at]);
    try expectEqual(finishOf(words), record.finish);
    for (words[record.prompt_len .. words.len - 1]) |x| try expect(x % 5 != 0); // it ended at its first end token
}

/// A caller that answers a branch by what it drew: up to three branches of its own, three levels down.
fn answer(t: *tree.Tree, id: Id) !void {
    const n = &t.nodes.items[id];
    if (n.key.depth == 3) return;
    const drawn = n.drawn;
    for (0..drawn[0] % 4) |i| _ = try t.branch(id, @intCast(i), &.{ 1000 + drawn[drawn.len - 1], @intCast(i) });
}

/// One whole tree with every choice of time from `noise`, under flushes, failed restores and forks that run out.
fn grow(o: World.Setup, noise: u64) !Digest {
    var w: World = undefined;
    const trunk = trunkOf(18);
    try w.init(o, &trunk);
    var prng = std.Random.DefaultPrng.init(noise);
    const r = prng.random();
    for (0..4) |i| _ = try w.tree.branch(tree.trunk, @intCast(3 - i), &.{ 50, @intCast(3 - i) });
    var answered: usize = 1;
    var turn: usize = 0;
    while (true) : (turn += 1) {
        try expect(turn < 5000);
        w.now += 1;
        switch (r.uintLessThan(u32, 40)) {
            0 => _ = w.store.clear(),
            1 => w.now += 60, // past the forks' time to live
            else => {},
        }
        w.family.fail = r.uintLessThan(u32, 12) == 0;
        try w.starts();
        if (w.live.items.len == 0) {
            while (answered < w.tree.nodes.items.len) : (answered += 1) {
                if (w.tree.state(@intCast(answered)) != .done) break;
                try answer(&w.tree, @intCast(answered));
            }
            if (w.tree.head(gpa)) |_| break else |_| continue;
        }
        const i = r.uintLessThan(usize, w.live.items.len);
        if (try w.draws(i)) try w.ends(i);
    }
    for (1..w.tree.nodes.items.len) |id| try alone(&w.tree, @intCast(id));
    return w.close();
}

test "flushes, failed restores, forks that run out and a pool too small change no receipt" {
    const want = try grow(.{ .limits = .{ .width = 1, .pins = 0 } }, 1);
    const setups = [_]World.Setup{
        .{ .limits = .{ .width = 8, .pins = 4 } },
        .{ .limits = .{ .width = 3, .pins = 2 }, .pages = 24, .room = 12 },
        .{ .limits = .{ .width = 6, .pins = 6 }, .forks = 2 },
        .{ .limits = .{ .width = 5, .pins = 1 } },
    };
    for (setups, 2..) |o, noise| try expectEqual(want, try grow(o, noise));
}

test "a fork past the store's room is refused, and its branches start from the trunk's" {
    var w: World = undefined;
    const trunk = trunkOf(17);
    try w.init(.{ .limits = .{ .width = 4, .pins = 4 }, .room = 5 }, &trunk); // the trunk's pages and its state
    const a = try w.tree.branch(tree.trunk, 0, &.{ 1, 2, 3 });
    try w.starts();
    try w.ends(0);
    try w.starts();
    while (!try w.draws(0)) {}
    try w.ends(0);
    for (0..3) |i| _ = try w.tree.branch(a, @intCast(i), &.{@intCast(i)});
    try w.starts();
    try expectEqual(a, w.live.items[0].step.fill.id);
    try w.ends(0);
    try expectEqual(@as(u32, 1), w.refused);
    try w.starts();
    for (w.live.items) |l| try expectEqual(tree.trunk, l.step.run.from.?.node);
    while (w.live.items.len > 0) if (try w.draws(0)) try w.ends(0);
    for (1..5) |id| try alone(&w.tree, @intCast(id));
    _ = try w.close();
}
