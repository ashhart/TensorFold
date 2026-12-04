//! tf-inkling2-dspark-xpu: Inkling 2 Mini served through the lanes with the DSpark drafter against the same without it.
const std = @import("std");
const lanes = @import("lanes");
const r = @import("inkling2_run");
const open = @import("inkling2_forward_open.zig");
const bar = @import("inkling2_forward_bar.zig");

const sampled: lanes.Sampling = .{ .seed = 37, .temperature = 1.0, .top_k = 20, .top_p = 0.95 };
/// The reference drives the forward in windows of this many rows; the lanes serve in `served_rows` (fitted).
const prompt_rows = 64;
const served_rows = 2048;
const lane_slots = 4;
const spare_slots = 2;
const gen = 96;

const B = r.backend.Backend(open.dev, open.X.Loaded);
const DLane = r.dspark_lane.Lane(B, open.Dsr);

const Rig = struct {
    gpa: std.mem.Allocator,
    o: *open.Opened,
    b: *B,
    d: *lanes.drafted.Drafted,
    facts: lanes.Model,
};

const Run = struct { tokens: []u32, rounds: u64, drafted: u64, accepted: u64 };

fn config(rg: *const Rig) !lanes.Config {
    var cfg = try lanes.Config.init(rg.gpa, rg.facts, served_rows, r.backend.window_rows);
    cfg.timed = false;
    return cfg;
}

/// One stream alone through the lanes with drafts on or off.
fn serve(rg: *const Rig, prompt: []const u32, sampling: ?lanes.Sampling, drafts: bool, reuse: lanes.stream.Reuse) !Run {
    var s = try lanes.Stream.init(rg.gpa, .{ .id = "dspark", .prompt = prompt, .max_new = gen, .sampling = sampling, .reuse = reuse, .drafts = drafts });
    defer s.deinit(rg.gpa);
    var cfg = try config(rg);
    defer cfg.deinit(rg.gpa);
    var clock: lanes.fake.FixedClock = .{};
    var e = lanes.Engine.init(rg.gpa, &cfg, rg.d.backend(), clock.clock());
    defer e.deinit();
    try e.addStream(&s);
    while (!s.finished) try e.step();
    if (s.reason != .length) return error.ServingDidNotFinish;
    if (reuse.saved != null and (s.cached != reuse.at or s.reuse_failed)) return error.SnapshotNotRestored;
    return .{ .tokens = try rg.gpa.dupe(u32, s.emitted()), .rounds = s.rounds, .drafted = s.drafted, .accepted = s.accepted };
}

fn same(name: []const u8, a: []const u32, b: []const u32) !void {
    if (std.mem.eql(u32, a, b)) return;
    std.debug.print("DSPARK {s}: MISMATCH\n  {any}\n  {any}\n", .{ name, a, b });
    return error.DSparkMismatch;
}

fn report(name: []const u8, run: Run) void {
    const per = if (run.rounds == 0) 0 else @as(f64, @floatFromInt(run.accepted + run.rounds)) / @as(f64, @floatFromInt(run.rounds));
    std.debug.print("DSPARK {s}: PASS rounds {d} drafted {d} accepted {d} tokens/round {d:.2}\n", .{ name, run.rounds, run.drafted, run.accepted, per });
}

/// drafted = plain, token for token, alone.
fn solo(rg: *const Rig, name: []const u8, prompt: []const u32, sampling: ?lanes.Sampling) !void {
    const plain = try serve(rg, prompt, sampling, false, .{});
    defer rg.gpa.free(plain.tokens);
    const got = try serve(rg, prompt, sampling, true, .{});
    defer rg.gpa.free(got.tokens);
    try same(name, plain.tokens, got.tokens);
    if (got.drafted == 0) return error.NothingDrafted;
    report(name, got);
}

/// Four drafted streams in one engine equal each plain alone.
fn concurrent(rg: *const Rig, ids: []const u32, sampling: ?lanes.Sampling, name: []const u8) !void {
    if (ids.len < 400) {
        std.debug.print("DSPARK {s}: needs a prompt of 400 tokens or more for its cuts, this one has {d}\n", .{ name, ids.len });
        return error.PromptTooShort;
    }
    const cuts = [lane_slots][2]usize{ .{ 0, 257 }, .{ 17, @min(ids.len, 1042) }, .{ 300, @min(ids.len, 900) }, .{ 5, 70 } };
    var plain: [lane_slots]Run = undefined;
    var made: usize = 0;
    defer for (plain[0..made]) |x| rg.gpa.free(x.tokens);
    for (cuts, 0..) |c, i| {
        plain[i] = try serve(rg, ids[c[0]..c[1]], if (i % 2 == 0) null else sampling, false, .{});
        made += 1;
    }
    var streams: [lane_slots]lanes.Stream = undefined;
    var opened: usize = 0;
    defer for (streams[0..opened]) |*x| x.deinit(rg.gpa);
    for (cuts, 0..) |c, i| {
        streams[i] = try lanes.Stream.init(rg.gpa, .{ .id = "concurrent", .prompt = ids[c[0]..c[1]], .max_new = gen, .sampling = if (i % 2 == 0) null else sampling, .drafts = true });
        opened += 1;
    }
    var cfg = try config(rg);
    defer cfg.deinit(rg.gpa);
    var clock: lanes.fake.FixedClock = .{};
    var e = lanes.Engine.init(rg.gpa, &cfg, rg.d.backend(), clock.clock());
    defer e.deinit();
    for (&streams) |*x| try e.addStream(x);
    var live = true;
    while (live) {
        try e.step();
        live = false;
        for (&streams) |*x| live = live or !x.finished;
    }
    var drafted: u64 = 0;
    for (&streams, plain) |*x, want| {
        if (x.reason != .length) return error.ServingDidNotFinish;
        try same(name, want.tokens, x.emitted());
        drafted += x.drafted;
    }
    if (drafted == 0) return error.NothingDrafted;
    std.debug.print("DSPARK {s}: PASS (4 streams, {d} drafts)\n", .{ name, drafted });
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

/// A drafted run restored from a state kept at `cut` (kept by a drafted run) equals the plain fresh run.
fn resumed(rg: *const Rig, prompt: []const u32, cut: u32, sampling: ?lanes.Sampling, name: []const u8) !void {
    const fresh = try serve(rg, prompt, sampling, false, .{});
    defer rg.gpa.free(fresh.tokens);
    var keeper: Keeper = .{ .b = rg.b };
    defer if (keeper.saved) |x| rg.b.dropState(x);
    {
        var s = try lanes.Stream.init(rg.gpa, .{ .id = "snapshot", .prompt = prompt, .max_new = 1, .drafts = true, .reuse = .{ .marks = &.{cut} } });
        defer s.deinit(rg.gpa);
        s.reuse.hook = .{ .ptr = &keeper, .at = Keeper.at };
        var cfg = try config(rg);
        defer cfg.deinit(rg.gpa);
        var clock: lanes.fake.FixedClock = .{};
        var e = lanes.Engine.init(rg.gpa, &cfg, rg.d.backend(), clock.clock());
        defer e.deinit();
        try e.addStream(&s);
        while (!s.finished) try e.step();
    }
    const saved = keeper.saved orelse return error.SnapshotNotSaved;
    const again = try serve(rg, prompt, sampling, true, .{ .saved = saved, .at = cut });
    defer rg.gpa.free(again.tokens);
    try same(name, fresh.tokens, again.tokens);
    report(name, again);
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
    const raw = try bar.readIds(gpa, io, ref, prompt);
    defer gpa.free(raw);
    const ids = try gpa.alloc(u32, raw.len);
    defer gpa.free(ids);
    for (ids, raw) |*x, v| x.* = @intCast(v);
    const context: u32 = @intCast(std.mem.alignForward(usize, ids.len + gen + 64, 256));
    const o = try open.Opened.open(gpa, io, dir, ordinal, context, lane_slots + spare_slots, served_rows, 0, false, dir);
    defer o.deinit();
    const g = try r.glue.Geometry.fromText(o.c.text);
    var b = B.init(gpa, .{ .stream = o.stream, .k = &o.kern, .loaded = &o.loaded, .x = &o.x, .ex = o.experts(), .pool = &o.pool, .state = &o.view.state, .context = context, .vocab = g.vocab, .unpadded = g.unpadded_vocab, .drafter = o.dspark });
    defer b.deinit();
    var lane = DLane.init(&b, o.dspark.?);
    var drafted = try lanes.drafted.Drafted.init(gpa, b.backend(), lane.drafter());
    defer drafted.deinit();
    const rg: Rig = .{ .gpa = gpa, .o = o, .b = &b, .d = &drafted, .facts = drafted.facts(b.facts()) };
    const short = ids[0..@min(ids.len, 600)];
    try solo(&rg, "solo greedy", ids, null);
    try solo(&rg, "solo seeded", ids, sampled);
    try concurrent(&rg, ids, sampled, "4 concurrent streams (greedy, seeded)");
    try resumed(&rg, short, 64, null, "resumed from a snapshot (greedy, cut 64)");
    try resumed(&rg, short, 300, sampled, "resumed from a snapshot (seeded, cut 300)");
    std.debug.print("DSPARK ALL PASS\n", .{});
}
