//! tf-inkling2-serving-xpu: Inkling 2 served through the lanes on a card against the forward driven directly.
const std = @import("std");
const lanes = @import("lanes");
const r = @import("inkling2_run");
const open = @import("inkling2_forward_open.zig");
const bar = @import("inkling2_forward_bar.zig");

const sampled: lanes.Sampling = .{ .seed = 37, .temperature = 0.8, .top_k = 64, .top_p = 0.95 };
const prompt_rows = 64;
const lane_slots = 4;
const spare_slots = 2;

const Rig = struct {
    gpa: std.mem.Allocator,
    o: *open.Opened,
    b: *B,
};
const B = r.backend.Backend(open.dev, open.X.Loaded);

/// The forward driven directly: the prompt in 64-row windows, then one row a step, each greedy.
fn reference(rg: *const Rig, prompt: []const u32, out: []u32) !void {
    const o = rg.o;
    const slot = (try o.pool.acquire()) orelse return error.NoFreeSlot;
    defer o.pool.release(slot);
    var at: usize = 0;
    while (at < prompt.len) {
        const end = @min(prompt.len, at + prompt_rows);
        const head: r.forward.Head = if (end == prompt.len) .{ .head0 = @intCast(end - at - 1), .heads = 1 } else .{};
        try open.F.run(&o.kern, o.stream, o.loaded, &o.view.state, &o.x, o.experts(), &.{.{ .slot = slot, .p0 = @intCast(at), .tokens = prompt[at..end] }}, head);
        at = end;
    }
    for (out, 0..) |*t, i| {
        if (i > 0) try open.F.run(&o.kern, o.stream, o.loaded, &o.view.state, &o.x, o.experts(), &.{.{ .slot = slot, .p0 = @intCast(prompt.len + i - 1), .tokens = &.{out[i - 1]} }}, .{ .heads = 1 });
        var id: i32 = 0;
        try o.stream.synchronize();
        try o.stream.copy(&id, o.x.top_id, 4);
        try o.stream.synchronize();
        t.* = @intCast(id);
    }
}

fn config(rg: *const Rig) !lanes.Config {
    var cfg = try lanes.Config.init(rg.gpa, rg.b.facts(), prompt_rows, r.backend.window_rows);
    cfg.timed = false;
    return cfg;
}

/// One stream alone through the lanes: its emitted tokens.
fn serve(rg: *const Rig, prompt: []const u32, n: u32, sampling: ?lanes.Sampling, reuse: lanes.stream.Reuse, proposer: ?lanes.proposer.Proposer) ![]u32 {
    var s = try lanes.Stream.init(rg.gpa, .{ .id = "serving", .prompt = prompt, .max_new = n, .sampling = sampling, .reuse = reuse, .drafts = proposer != null });
    defer s.deinit(rg.gpa);
    if (proposer) |p| s.proposer = p;
    var cfg = try config(rg);
    defer cfg.deinit(rg.gpa);
    var clock: lanes.fake.FixedClock = .{};
    var e = lanes.Engine.init(rg.gpa, &cfg, rg.b.backend(), clock.clock());
    defer e.deinit();
    try e.addStream(&s);
    while (!s.finished) try e.step();
    if (s.reason != .length) return error.ServingDidNotFinish;
    if (reuse.saved != null and (s.cached != reuse.at or s.reuse_failed)) return error.SnapshotNotRestored;
    return rg.gpa.dupe(u32, s.emitted());
}

fn same(name: []const u8, a: []const u32, b: []const u32) !void {
    if (std.mem.eql(u32, a, b)) return;
    std.debug.print("SERVING {s}: MISMATCH\n  {any}\n  {any}\n", .{ name, a, b });
    return error.ServingMismatch;
}

fn pass(name: []const u8) void {
    std.debug.print("SERVING {s}: PASS\n", .{name});
}

/// Greedy through the lanes equals the driver's, token for token.
fn servedIsDriven(rg: *const Rig, prompt: []const u32) !void {
    const want = try rg.gpa.alloc(u32, 12);
    defer rg.gpa.free(want);
    try reference(rg, prompt, want);
    const got = try serve(rg, prompt, 12, null, .{}, null);
    defer rg.gpa.free(got);
    try same("served greedy = driver", want, got);
    pass("served greedy = driver");
}

/// Four streams in one engine (two greedy, two seeded) equal each alone; a fifth beyond the slots waits its turn.
fn concurrent(rg: *const Rig, ids: []const u32) !void {
    const cuts = [lane_slots][2]usize{ .{ 0, 257 }, .{ 17, @min(ids.len, 1042) }, .{ 300, @min(ids.len, 900) }, .{ 5, 70 } };
    var solo: [lane_slots][]u32 = undefined;
    var made: usize = 0;
    defer for (solo[0..made]) |x| rg.gpa.free(x);
    for (cuts, 0..) |c, i| {
        solo[i] = try serve(rg, ids[c[0]..c[1]], 10, if (i % 2 == 0) null else sampled, .{}, null);
        made += 1;
    }
    var streams: [lane_slots]lanes.Stream = undefined;
    var opened: usize = 0;
    defer for (streams[0..opened]) |*x| x.deinit(rg.gpa);
    for (cuts, 0..) |c, i| {
        streams[i] = try lanes.Stream.init(rg.gpa, .{ .id = "concurrent", .prompt = ids[c[0]..c[1]], .max_new = 10, .sampling = if (i % 2 == 0) null else sampled });
        opened += 1;
    }
    var cfg = try config(rg);
    defer cfg.deinit(rg.gpa);
    var clock: lanes.fake.FixedClock = .{};
    var e = lanes.Engine.init(rg.gpa, &cfg, rg.b.backend(), clock.clock());
    defer e.deinit();
    for (&streams) |*x| try e.addStream(x);
    var live = true;
    while (live) {
        try e.step();
        live = false;
        for (&streams) |*x| live = live or !x.finished;
    }
    for (&streams, solo) |*x, want| {
        if (x.reason != .length) return error.ServingDidNotFinish;
        try same("concurrent = solo", want, x.emitted());
    }
    pass("concurrent = solo (two greedy, two seeded)");
}

const Keeper = struct {
    b: *B,
    saved: ?*r.backend.Saved = null,

    fn at(ptr: *anyopaque, s: *lanes.Stream, mark: u32) void {
        const k: *@This() = @ptrCast(@alignCast(ptr));
        k.saved = k.b.saveState(s, mark) catch |e| blk: {
            std.debug.print("saveState {d}: {s}\n", .{ mark, @errorName(e) });
            break :blk null;
        };
    }
};

/// A state kept at `cut` and restored through the prompt-reuse hook gives the fresh run's tokens.
fn resumed(rg: *const Rig, prompt: []const u32, cut: u32, sampling: ?lanes.Sampling) !void {
    const fresh = try serve(rg, prompt, 8, sampling, .{}, null);
    defer rg.gpa.free(fresh);
    var keeper: Keeper = .{ .b = rg.b };
    defer if (keeper.saved) |x| rg.b.dropState(x);
    {
        var s = try lanes.Stream.init(rg.gpa, .{ .id = "snapshot", .prompt = prompt, .max_new = 1, .reuse = .{ .marks = &.{cut} } });
        defer s.deinit(rg.gpa);
        s.reuse.hook = .{ .ptr = &keeper, .at = Keeper.at };
        var cfg = try config(rg);
        defer cfg.deinit(rg.gpa);
        var clock: lanes.fake.FixedClock = .{};
        var e = lanes.Engine.init(rg.gpa, &cfg, rg.b.backend(), clock.clock());
        defer e.deinit();
        try e.addStream(&s);
        while (!s.finished) try e.step();
    }
    const saved = keeper.saved orelse return error.SnapshotNotSaved;
    const again = try serve(rg, prompt, 8, sampling, .{ .saved = saved, .at = cut }, null);
    defer rg.gpa.free(again);
    try same("resumed = fresh", fresh, again);
}

/// Kept states take pool slots: saving stops at the slots left, held states close admission, dropping frees them.
fn budget(rg: *const Rig, ids: []const u32) !void {
    const prompt = ids[0..70];
    const slots = rg.o.pool.nslots;
    var kept: [16]?*r.backend.Saved = @splat(null);
    var made: usize = 0;
    defer for (kept[0..made]) |x| rg.b.dropState(x.?);
    while (made < kept.len) {
        var keeper: Keeper = .{ .b = rg.b };
        var s = try lanes.Stream.init(rg.gpa, .{ .id = "budget", .prompt = prompt, .max_new = 1, .reuse = .{ .marks = &.{64} } });
        defer s.deinit(rg.gpa);
        s.reuse.hook = .{ .ptr = &keeper, .at = Keeper.at };
        defer rg.b.backend().release(&s);
        try rg.b.backend().prefill(&s);
        kept[made] = keeper.saved orelse break;
        made += 1;
    }
    if (made != slots - 1 or rg.b.keptStates() != made) return error.BudgetNotEnforced;
    if (rg.b.snapBytes(64) != rg.o.pool.shape.slotBytes()) return error.SnapshotBytes;
    pass("kept states are bounded by the pool slots");
}

/// A kept state restored onto a stream partway through its prompt gives the fresh run's tokens.
fn restored(rg: *const Rig, prompt: []const u32) !void {
    const fresh = try serve(rg, prompt, 6, null, .{}, null);
    defer rg.gpa.free(fresh);
    var keeper: Keeper = .{ .b = rg.b };
    defer if (keeper.saved) |x| rg.b.dropState(x);
    const b = rg.b.backend();
    {
        var s = try lanes.Stream.init(rg.gpa, .{ .id = "restore", .prompt = prompt, .max_new = 1, .reuse = .{ .marks = &.{64} } });
        defer s.deinit(rg.gpa);
        s.reuse.hook = .{ .ptr = &keeper, .at = Keeper.at };
        defer b.release(&s);
        try b.prefill(&s);
    }
    var s = try lanes.Stream.init(rg.gpa, .{ .id = "restore2", .prompt = prompt, .max_new = 6 });
    defer s.deinit(rg.gpa);
    defer b.release(&s);
    if (try b.vtable.prefill_step.?(b.ptr, &s, 0)) return error.PromptTooShortToRestore;
    try rg.b.restoreState(&s, keeper.saved orelse return error.SnapshotNotSaved);
    while (!try b.vtable.prefill_step.?(b.ptr, &s, 0)) {}
    var out: [6]u32 = undefined;
    var h = try b.first(&s, prompt.len);
    out[0] = try b.read(h);
    for (1..6) |i| {
        h = try b.queue(&s, .{ .value = out[i - 1] }, prompt.len + i);
        out[i] = try b.read(h);
    }
    try same("restoreState = fresh", fresh, &out);
    pass("restoreState partway through a prompt = fresh");
}

/// Priced copies that alternate whole matches, a first-row rejection and a prefix match.
const Copier = struct {
    prompt_len: usize,
    plain: []const u32,
    out: [4]u32 = undefined,
    calls: usize = 0,
    rejected: bool = false,
    partial: bool = false,
    full: bool = false,

    fn propose(ptr: *anyopaque, context: []const u32, most: i64) anyerror![]const u32 {
        const c: *@This() = @ptrCast(@alignCast(ptr));
        const n = context.len - c.prompt_len;
        if (n >= c.plain.len or most < 2) return &.{};
        const count = @min(c.out.len, @min(c.plain.len - n, @as(usize, @intCast(most))));
        for (c.out[0..count], 0..) |*token, i| token.* = c.plain[n + i];
        const mode = c.calls % 3;
        if (mode == 0 and count >= 2) {
            c.full = true;
        } else if (mode == 1 and count >= 2) {
            c.out[0] = if (c.out[0] == 0) 1 else 0;
            c.rejected = true;
        } else if (count >= 2) {
            c.out[1] = if (c.out[1] == 0) 1 else 0;
            c.partial = true;
        }
        c.calls += 1;
        return c.out[0..count];
    }

    fn proposer(c: *Copier) lanes.proposer.Proposer {
        return .{ .ptr = c, .vtable = &.{ .propose = propose, .last_match = struct {
            fn f(_: *anyopaque) i64 {
                return 1;
            }
        }.f, .priced = true } };
    }
};

/// Copied drafts verify in windows and roll back (conv states included): the tokens are the plain run's.
fn copied(rg: *const Rig, prompt: []const u32, sampling: ?lanes.Sampling) !void {
    const plain = try serve(rg, prompt, 12, sampling, .{}, null);
    defer rg.gpa.free(plain);
    var copier: Copier = .{ .prompt_len = prompt.len, .plain = plain };
    const got = try serve(rg, prompt, 12, sampling, .{}, copier.proposer());
    defer rg.gpa.free(got);
    try same("copied drafts = plain", plain, got);
    if (!(copier.full and copier.rejected and copier.partial)) return error.CopyCaseMissing;
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    var args = try init.minimal.args.iterateAllocator(gpa);
    defer args.deinit();
    _ = args.skip();
    const dir = args.next() orelse return error.Usage;
    const ref = args.next() orelse return error.Usage;
    const prompt = args.next() orelse return error.Usage;
    const ordinal: ?u32 = if (args.next()) |o| try std.fmt.parseInt(u32, o, 10) else null;
    const gen: ?u32 = if (args.next()) |n| try std.fmt.parseInt(u32, n, 10) else null; // only print the driven tokens
    const raw = try bar.readIds(gpa, io, ref, prompt);
    defer gpa.free(raw);
    const ids = try gpa.alloc(u32, raw.len);
    defer gpa.free(ids);
    for (ids, raw) |*x, v| x.* = @intCast(v);
    const context: u32 = @intCast(std.mem.alignForward(usize, ids.len + 64, 256));
    const o = try open.open(gpa, io, dir, ordinal, context, lane_slots + spare_slots, prompt_rows);
    defer o.deinit();
    const g = try r.glue.Geometry.fromText(o.c.text);
    var b = B.init(gpa, .{ .stream = o.stream, .k = &o.kern, .loaded = &o.loaded, .x = &o.x, .ex = o.experts(), .pool = &o.pool, .state = &o.view.state, .context = context, .vocab = g.vocab, .unpadded = g.unpadded_vocab });
    defer b.deinit();
    const rg: Rig = .{ .gpa = gpa, .o = o, .b = &b };
    if (gen) |n| {
        const out = try gpa.alloc(u32, n);
        defer gpa.free(out);
        try reference(&rg, ids, out);
        for (out) |t| std.debug.print("{d} ", .{t});
        std.debug.print("\n", .{});
        return;
    }
    try servedIsDriven(&rg, ids);
    try concurrent(&rg, ids);
    for ([_]u32{ 17, 64, 300 }) |cut| try resumed(&rg, ids[0..@min(ids.len, 600)], cut, null);
    pass("resumed = fresh (greedy, cuts 17, 64, 300)");
    try resumed(&rg, ids[0..@min(ids.len, 600)], 100, sampled);
    pass("resumed = fresh (seeded)");
    try restored(&rg, ids[0..200]);
    try budget(&rg, ids);
    try copied(&rg, ids[0..64], null);
    pass("copied drafts, rollback and keep (greedy)");
    try copied(&rg, ids[0..64], sampled);
    pass("copied drafts, rollback and keep (seeded)");
    std.debug.print("SERVING ALL PASS\n", .{});
}
