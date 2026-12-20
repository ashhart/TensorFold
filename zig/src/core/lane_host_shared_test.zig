//! TF_KV_SHARE's store on a lane host (no host cache): moved weights and a flush drop its states, asks read it.
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const radix = @import("prompt_radix.zig");
const learn = @import("lane_host_learn.zig");
const rows = @import("lane_host_rows.zig");
const LaneHost = api.LaneHost;
const t = std.testing;
const gpa = t.allocator;

/// A state is a byte; `live` counts the saved ones not yet dropped.
const Family = struct {
    live: usize = 0,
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
    fn restore(_: *anyopaque, _: ?*anyopaque, _: radix.Saved) anyerror!void {}
    fn drop(p: *anyopaque, _: radix.Saved) void {
        of(p).live -= 1;
    }
    fn snapshots(f: *Family) radix.Snapshots {
        return .{ .ptr = f, .vtable = &.{ .bytes = bytes, .save = save, .restore = restore, .drop = drop } };
    }
};

/// Eight one-byte pages, each with its holders (a stand-in for the core pool: engine_api cannot import it).
const Pool = struct {
    refs: [8]u32 = @splat(0),

    fn of(p: *anyopaque) *Pool {
        return @ptrCast(@alignCast(p));
    }
    fn retain(p: *anyopaque, id: u32) void {
        of(p).refs[id] += 1;
    }
    fn release(p: *anyopaque, id: u32) void {
        of(p).refs[id] -= 1;
    }
    fn holders(p: *anyopaque, id: u32) u32 {
        return of(p).refs[id];
    }
    fn available(p: *anyopaque) usize {
        var n: usize = 0;
        for (of(p).refs) |r| n += @intFromBool(r == 0);
        return n;
    }
    fn pages(p: *Pool) radix.Pages {
        return .{ .ptr = p, .bytes = 1, .vtable = &.{ .retain = retain, .release = release, .holders = holders, .available = available } };
    }
};

/// A learner whose one step ends its lesson, reporting `changed` weights or not.
const Learner = struct {
    changed: bool,
    sink: ?api.LearnSink = null,

    fn begin(ctx: *anyopaque, _: *const api.LearnRequest, sink: api.LearnSink) anyerror!void {
        const l: *Learner = @ptrCast(@alignCast(ctx));
        l.sink = sink;
    }
    fn step(ctx: *anyopaque) api.Learner.Step {
        const l: *Learner = @ptrCast(@alignCast(ctx));
        l.sink.?.event(l.sink.?.ctx, &.{ .done = .{} });
        return .{ .done = true, .changed = l.changed };
    }
    fn abort(_: *anyopaque) void {}
    fn ignore(_: *anyopaque, _: *const api.LearnEvent) void {}
};

/// A host that never starts (its engine-thread calls made here), over a pool of 8 four-token pages.
const Fixture = struct {
    cfg: lanes.Config,
    target: lanes.fake.Fake = .{ .gpa = gpa },
    clock: lanes.fake.FixedClock = .{},
    core: lanes.Engine,
    host: LaneHost,
    pool: Pool = .{},
    family: Family = .{},
    store: radix.Store,

    fn init(f: *Fixture) !void {
        f.* = .{ .cfg = undefined, .core = undefined, .host = undefined, .store = undefined };
        f.cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
        f.core = lanes.Engine.init(gpa, &f.cfg, f.target.backend(), f.clock.clock());
        f.host = LaneHost.init(gpa, t.io, &f.core, .{ .lanes = 2 });
        f.store = try radix.Store.init(gpa, f.family.snapshots(), f.pool.pages(), .{ .page = 4 });
        f.store.limit(.{ .pages = 8, .snaps = 4 });
        f.host.disk.shared = &f.store;
    }

    fn deinit(f: *Fixture) void {
        f.host.stop(); // never started: its lists freed, its asks closed
        f.store.deinit();
        f.core.deinit();
        f.target.deinit();
        f.cfg.deinit(gpa);
    }

    /// The store keeps `words`' first 8 tokens: two pages, and a state.
    fn keep(f: *Fixture, words: []const u32) !void {
        const ids = [2]u32{ 0, 1 }; // the stream's pages
        for (ids) |id| Pool.retain(&f.pool, id);
        var path: [2]u32 = undefined;
        var owner: u8 = 0;
        try t.expect(f.store.keep(.of(words), 8, &owner, &ids, &path).held);
        for (ids) |id| Pool.release(&f.pool, id); // the stream ends: the store's holds remain
        try t.expectEqual(@as(usize, 6), Pool.available(&f.pool));
        try t.expectEqual(@as(usize, 1), f.family.live);
    }

    /// One lesson stepped to its end by a learner reporting `changed`.
    fn lesson(f: *Fixture, changed: bool) !void {
        var l: Learner = .{ .changed = changed };
        f.host.learner = .{ .ctx = &l, .begin = Learner.begin, .step = Learner.step, .abort = Learner.abort };
        defer f.host.learner = null;
        const request: api.LearnRequest = .{};
        try f.host.lessons.append(gpa, .{ .request = &request, .sink = .{ .ctx = &l, .event = Learner.ignore } });
        learn.step(&f.host);
        try t.expect(!f.host.lesson_open);
    }

    /// Where `words` would resume, as GET /v1/imprint asks it.
    fn where(f: *Fixture, words: []const u32) !u32 {
        return f.whereFrom(words, &.{});
    }

    /// `where` for a request whose rendered conversation names its own chunk `starts`.
    fn whereFrom(f: *Fixture, words: []const u32, starts: []const u32) !u32 {
        var a: api.ImprintAsk = .{ .op = .where, .prompt = words, .starts = starts };
        try t.expect(rows.ask(&f.host, &a));
        rows.answer(&f.host);
        try t.expect(a.done.load(.acquire));
        try t.expectEqual(@as(u32, @intCast(words.len)), a.out.tokens);
        return a.out.ram;
    }
};

const prompt = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };

test "TF_KV_SHARE lane host: a learn step that moves weights drops the store's kept pages and states" {
    var f: Fixture = undefined;
    try f.init();
    defer f.deinit();
    try f.keep(&prompt);
    try t.expectEqual(@as(u32, 8), try f.where(&prompt));
    try f.lesson(false); // control: weights that did not move keep the state
    try t.expect(f.store.find(.of(&prompt)) != null);
    try t.expectEqual(@as(usize, 1), f.family.live);
    try f.lesson(true);
    try t.expect(f.store.find(.of(&prompt)) == null); // a later taught request prefills cold, on the new weights
    try t.expectEqual(@as(usize, 0), f.family.live);
    try t.expectEqual(@as(usize, 0), f.store.tree.heldPages());
    try t.expectEqual(@as(usize, 8), Pool.available(&f.pool));
    try t.expectEqual(@as(u32, 0), try f.where(&prompt));
    try f.keep(&prompt); // the cleared store keeps again
    try t.expectEqual(@as(u32, 8), try f.where(&prompt));
}

test "TF_KV_SHARE lane host: a flush is taken without a host cache and drops the store's kept pages and states" {
    var f: Fixture = undefined;
    try f.init();
    defer f.deinit();
    try f.keep(&prompt);
    var flush: api.ImprintAsk = .{ .op = .flush };
    try t.expect(rows.ask(&f.host, &flush)); // not 501: the store keeps states
    rows.answer(&f.host);
    try t.expect(flush.done.load(.acquire));
    try t.expectEqual(@as(u32, 1), flush.dropped);
    try t.expectEqual(@as(u64, 2 + 1), flush.ram_freed); // two one-byte pages and the state's byte
    try t.expect(!flush.disk);
    try t.expectEqual(@as(usize, 0), f.family.live);
    try t.expectEqual(@as(usize, 8), Pool.available(&f.pool));
    try t.expectEqual(@as(u32, 0), try f.where(&prompt));
    // control: with neither store the flush is refused (501), as before
    f.host.disk.shared = null;
    var none: api.ImprintAsk = .{ .op = .flush };
    try t.expect(!rows.ask(&f.host, &none));
}

test "TF_KV_SHARE without a family query preserves its legacy key and chunk-start lookup" {
    var f: Fixture = undefined;
    try f.init();
    defer f.deinit();
    const transformed = [_]u32{ 91, 3, 5, 7, 11, 13, 17, 19, 23, 29 };
    const starts = [_]u32{4};
    const image = [_]radix.Identity{.{ .at = 3, .tokens = 1, .gh = 2, .gw = 3, .hash = 0x123456789abcdef0 }};
    const query: radix.Query = .{
        .key = &transformed,
        .prompt_len = @intCast(transformed.len),
        .starts = &starts,
    };
    const ids = [_]u32{ 0, 1 };
    for (ids) |id| Pool.retain(&f.pool, id);
    var path: [2]u32 = undefined;
    var owner: u8 = 0;
    try t.expect(f.store.keep(query, 8, &owner, &ids, &path).held);
    for (ids) |id| Pool.release(&f.pool, id);

    var ask: api.ImprintAsk = .{
        .op = .where,
        .prompt = &transformed,
        .raw_prompt = &prompt,
        .images = &image,
        .image_frame = 3,
        .salt = 0x9988,
        .starts = &starts,
        .message_starts = &.{4},
        .spans = &.{.{ 1, 2 }}, // generic stores historically ignore decoded-row metadata
    };
    try t.expect(ask.answerShared(&f.store, 77, null));
    try t.expectEqual(@as(u32, 8), ask.out.ram);
}

fn testFamilyQuery(ctx: *anyopaque, ask: *const api.ImprintAsk, namespace: u64) ?radix.Query {
    _ = ctx;
    if (ask.prompt_logprobs) return null;
    const prompt_rows = if (ask.raw_prompt.len == 0) ask.prompt else ask.raw_prompt;
    return .{
        .key = ask.prompt,
        .prompt_len = @intCast(prompt_rows.len),
        .images = ask.images,
        .frame = ask.image_frame,
        .salt = ask.salt,
        .namespace = namespace,
        .starts = ask.starts,
        .message_starts = ask.message_starts,
        .prefilled = @intCast(prompt_rows.len),
    };
}

test "a family query owns extra identity and can suppress a shared-store hit" {
    var f: Fixture = undefined;
    try f.init();
    defer f.deinit();
    const transformed = [_]u32{ 91, 3, 5, 7, 11, 13, 17, 19, 23, 29 };
    const starts = [_]u32{4};
    const messages = [_]u32{4};
    const image = [_]radix.Identity{.{ .at = 3, .tokens = 1, .gh = 2, .gw = 3, .hash = 0x123456789abcdef0 }};
    const query: radix.Query = .{
        .key = &transformed,
        .prompt_len = @intCast(prompt.len),
        .images = &image,
        .frame = 3,
        .salt = 0x9988,
        .namespace = 77,
        .starts = &starts,
        .message_starts = &messages,
        .prefilled = @intCast(prompt.len),
    };
    const ids = [_]u32{ 0, 1 };
    for (ids) |id| Pool.retain(&f.pool, id);
    var path: [2]u32 = undefined;
    var owner: u8 = 0;
    try t.expect(f.store.keep(query, 8, &owner, &ids, &path).held);
    for (ids) |id| Pool.release(&f.pool, id);

    var ask: api.ImprintAsk = .{
        .op = .where,
        .prompt = &transformed,
        .raw_prompt = &prompt,
        .images = &image,
        .image_frame = 3,
        .salt = 0x9988,
        .starts = &starts,
        .message_starts = &messages,
    };
    const policy: @import("rows_ask.zig").SharedPolicy = .{ .ctx = &owner, .query = testFamilyQuery };
    try t.expect(ask.answerShared(&f.store, 77, policy));
    try t.expectEqual(@as(u32, 8), ask.out.ram);

    ask.prompt_logprobs = true;
    try t.expect(ask.answerShared(&f.store, 77, policy));
    try t.expectEqual(@as(u32, 0), ask.out.ram);
    try t.expectEqual(@as(u32, @intCast(prompt.len)), ask.out.tokens);
}

test "TF_KV_SHARE lane host: retain flush keeps a recently resumed parent and frees older branches" {
    var f: Fixture = undefined;
    try f.init();
    defer f.deinit();
    const branch = [_]u32{ 9, 8, 7, 6, 5, 4, 3, 2, 1, 0 };
    var owner: u8 = 0;
    var path: [2]u32 = undefined;
    for (0..4) |id| Pool.retain(&f.pool, @intCast(id));
    try t.expect(f.store.keep(.of(&prompt), 4, &owner, &.{0}, path[0..1]).held);
    try t.expect(f.store.keep(.of(&prompt), 8, &owner, &.{ 0, 1 }, &path).held);
    try t.expect(f.store.keep(.of(&branch), 8, &owner, &.{ 2, 3 }, &path).held);
    for (0..4) |id| Pool.release(&f.pool, @intCast(id));
    try t.expectEqual(@as(usize, 3), f.family.live);
    const parent = f.store.find(.of(prompt[0..5])).?;
    try t.expectEqual(@as(u32, 4), parent.at());
    f.store.resumed(parent, &prompt, true);
    var flush: api.ImprintAsk = .{ .op = .flush, .retain = 1 };
    try t.expect(rows.ask(&f.host, &flush));
    rows.answer(&f.host);
    try t.expect(flush.done.load(.acquire));
    try t.expectEqual(@as(u32, 2), flush.dropped);
    try t.expectEqual(@as(u64, 5), flush.ram_freed);
    try t.expectEqual(@as(u32, 4), try f.where(&prompt));
    try t.expectEqual(@as(u32, 0), try f.where(&branch));
    try t.expectEqual(@as(usize, 1), f.family.live);
    try t.expectEqual(@as(usize, 7), Pool.available(&f.pool));
    var excess: api.ImprintAsk = .{ .op = .flush, .retain = 9 };
    try t.expect(rows.ask(&f.host, &excess));
    rows.answer(&f.host);
    try t.expectEqual(@as(u32, 0), excess.dropped);
    try t.expectEqual(@as(u64, 0), excess.ram_freed);
    try t.expectEqual(@as(u32, 4), try f.where(&prompt));
    var all: api.ImprintAsk = .{ .op = .flush };
    try t.expect(rows.ask(&f.host, &all));
    rows.answer(&f.host);
    try t.expectEqual(@as(u32, 1), all.dropped);
    try t.expectEqual(@as(u64, 2), all.ram_freed);
    try t.expectEqual(@as(usize, 0), f.family.live);
    try t.expectEqual(@as(usize, 8), Pool.available(&f.pool));
}

test "TF_KV_SHARE lane host: page-only retain flush is refused without dropping any implicit resume pages" {
    var f: Fixture = undefined;
    try f.init();
    defer f.deinit();
    f.store.deinit();
    f.store = try radix.Store.initGroups(gpa, f.family.snapshots(), f.pool.pages(), .{ .page = 4 }, .{ .legacy = false }, null);
    f.store.limit(.{ .pages = 8 });
    const ids = [_]u32{ 0, 1 };
    for (ids) |id| Pool.retain(&f.pool, id);
    var path: [2]u32 = undefined;
    try t.expect(f.store.keep(.of(&prompt), 8, null, &ids, &path).held);
    for (ids) |id| Pool.release(&f.pool, id);
    try t.expectEqual(@as(usize, 0), f.store.tree.snaps);
    try t.expectEqual(@as(usize, 2), f.store.tree.heldPages());
    var retain: api.ImprintAsk = .{ .op = .flush, .retain = 1 };
    try t.expect(!rows.ask(&f.host, &retain));
    try t.expect(!retain.answerShared(&f.store, 0, null));
    try t.expect(!retain.done.load(.acquire));
    try t.expectError(error.UnsupportedRetain, f.store.flush(1));
    try t.expectEqual(@as(usize, 2), f.store.tree.heldPages());
    try t.expectEqual(@as(u32, 1), f.pool.refs[0]);
    try t.expectEqual(@as(u32, 1), f.pool.refs[1]);
    var all: api.ImprintAsk = .{ .op = .flush };
    try t.expect(rows.ask(&f.host, &all));
    rows.answer(&f.host);
    try t.expect(all.done.load(.acquire));
    try t.expectEqual(@as(u64, 2), all.ram_freed);
    try t.expectEqual(@as(usize, 8), Pool.available(&f.pool));
}

test "TF_KV_SHARE lane host: a shifted chunk schedule neither keeps nor resumes on the store's grid, and asks say so" {
    var f: Fixture = undefined;
    try f.init();
    defer f.deinit();
    // a planned store: 4-token pages on an 8-row chunk grid (a 2,048-row cap over 256-row pages, scaled)
    f.store.deinit();
    f.store = try radix.Store.init(gpa, f.family.snapshots(), f.pool.pages(), .{ .page = 4, .planned = true, .grid = 8 });
    f.store.limit(.{ .pages = 8, .snaps = 4 });
    var long: [20]u32 = undefined;
    for (&long, 1..) |*w, i| w.* = @intCast(i);
    // the request's cold seams lie one row past the grid's 8 and 16 (starts {100, 2148, 4196} at that scale)
    const shifted = [_]u32{ 1, 9, 17 };
    const q: radix.Query = .{ .key = &long, .prompt_len = long.len, .starts = &shifted };
    const ids = [4]u32{ 0, 1, 2, 3 }; // the stream's pages
    for (ids) |id| Pool.retain(&f.pool, id);
    var path: [4]u32 = undefined;
    var owner: u8 = 0;
    try t.expect(!f.store.keep(q, 16, &owner, &ids, &path).held); // 16 is no seam of this schedule
    try t.expectEqual(@as(usize, 0), f.family.live);
    // control: the same prompt without starts keeps on the grid at 16
    try t.expect(f.store.keep(.of(&long), 16, &owner, &ids, &path).held);
    for (ids) |id| Pool.release(&f.pool, id);
    // resumed against fresh: the unshifted request resumes at 16, the shifted one finds nothing and starts fresh
    try t.expectEqual(@as(u32, 16), f.store.find(.of(&long)).?.at());
    try t.expect(f.store.find(q) == null);
    // a shared imprint ask answers with the ask's own starts: no resume for the shifted schedule
    try t.expectEqual(@as(u32, 0), try f.whereFrom(&long, &shifted));
    try t.expectEqual(@as(u32, 16), try f.where(&long));
}

test "TF_KV_SHARE lane host: an aligned schedule keeps a seam and resumes there, nonzero, while the shifted one does not" {
    var f: Fixture = undefined;
    try f.init();
    defer f.deinit();
    f.store.deinit();
    f.store = try radix.Store.init(gpa, f.family.snapshots(), f.pool.pages(), .{ .page = 4, .planned = true, .grid = 8 });
    f.store.limit(.{ .pages = 8, .snaps = 4 });
    var long: [20]u32 = undefined;
    for (&long, 1..) |*w, i| w.* = @intCast(i);
    const aligned = [_]u32{ 8, 16 }; // seams on the page edge: 8 and 16 are both 4-token page edges
    const q: radix.Query = .{ .key = &long, .prompt_len = long.len, .starts = &aligned };
    const ids = [2]u32{ 0, 1 };
    for (ids) |id| Pool.retain(&f.pool, id);
    var path: [2]u32 = undefined;
    var owner: u8 = 0;
    try t.expect(f.store.keep(q, 8, &owner, &ids, &path).held); // 8 is a seam of this schedule: kept
    for (ids) |id| Pool.release(&f.pool, id);
    // resume leg: the same schedule resumes at 8, nonzero, and the store hands back its pages
    const found = f.store.find(q) orelse return error.TestUnexpectedResult;
    try t.expectEqual(@as(u32, 8), found.at());
    // the imprint ask with the same starts answers the same nonzero resume, with the schedule's own starts
    try t.expectEqual(@as(u32, 8), try f.whereFrom(&long, &aligned));
    // the shifted schedule does not resume there (its seams are 1 and 9 and 17)
    try t.expect(f.store.find(.{ .key = &long, .prompt_len = long.len, .starts = &.{ 1, 9, 17 } }) == null);
}
