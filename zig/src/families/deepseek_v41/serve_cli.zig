//! The served engine without HTTP (tf-dsv41 follow / generate): replays a token trace; TF_DSV41_DRAFTS=0: no DSpark.

const std = @import("std");
const api = @import("engine_api");
const model = @import("cuda_model.zig");
const se = @import("serve_engine.zig");
const split = @import("cuda_export_split.zig");

fn drafts() !bool {
    return @import("sys").environment.read(bool, "TF_DSV41_DRAFTS", true);
}

pub fn follow(gpa: std.mem.Allocator, io: std.Io, pack: []const u8, assets: []const u8) !u8 {
    var problem: []const u8 = "";
    var stamps = stamped(gpa, io, pack, &problem) catch |err| {
        std.log.err("the hand-off shard exporter did not open: {s} ({s})", .{ problem, @errorName(err) });
        return err;
    };
    defer if (stamps) |*b| b.deinit();
    const front = try model.frontStageEnv();
    const m = try model.Model.open(gpa, io, pack, assets, .{ .drafts = if (front) false else try drafts(), .own_prefill = (try model.ownPrefillEnv()), .layers = if (front) null else try model.layersEnv(gpa), .front_stage = front, .bound = if (stamps) |*b| b else null });
    defer m.close();
    @import("model_supervisor.zig").installStopSignals();
    if (m.rank() == 0) return error.RankZeroServes;
    // KV_SPLIT hand-offs: this rank exports its pool pages on its own link when the leader announces a cut
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const shard = shardExporter(gpa, io, arena.allocator(), m, if (stamps) |*b| b else null, &problem) catch |err| {
        std.log.err("rank {d}: the hand-off shard exporter did not open: {s} ({s})", .{ m.rank(), problem, @errorName(err) });
        return err;
    };
    defer if (shard) |x| x.stop();
    if (shard) |x| m.f.export_shard = x.ext();
    return followLoaded(m, followStartup) catch |err| {
        std.log.err("rank {d}: following rank 0 failed: {s}", .{ m.rank(), @errorName(err) });
        return err;
    };
}

fn followLoaded(m: anytype, startup: anytype) !u8 {
    if (m.rank() == 0) return error.RankZeroServes;
    startup(m);
    std.debug.print("rank {d}: loaded, following rank 0\n", .{m.rank()});
    try m.f.follow();
    std.debug.print("rank {d}: rank 0 stopped\n", .{m.rank()});
    return 0;
}

fn followStartup(m: *model.Model) void {
    // The follower has no planner; resolve its eligible floor with the planner's settings without allocating one.
    const floor = if ((model.Model.piecesEnv() catch false) and m.gt.own_prefill and m.gt.prompt_tail == .verify) blk: {
        const settings = @import("sched_host.zig").SchedHost.settings(&m.gt) catch break :blk false;
        break :blk settings.floor != null;
    } else false;
    se.logStartup(m, floor);
}

/// The checkpoint stamped before the load when this rank may export a shard (a link or a dump asked); else null.
fn stamped(gpa: std.mem.Allocator, io: std.Io, pack: []const u8, problem: *[]const u8) !?@import("core").checkpoint_identity.Bound {
    const link = try split.linkName(problem);
    const dump = try @import("cuda_export_lane.zig").dumpDir(problem);
    if (link == null and dump == null) return null;
    return @import("core").checkpoint_identity.Bound.stamp(gpa, io, pack) catch |err| {
        problem.* = "the checkpoint's files could not be stamped before the load";
        return err;
    };
}

fn shardExporter(gpa: std.mem.Allocator, io: std.Io, a: std.mem.Allocator, m: *model.Model, stamps: ?*const @import("core").checkpoint_identity.Bound, problem: *[]const u8) !?*split.Follower {
    const link = try split.linkName(problem);
    // TF_DSV41_HANDOFF_DUMP reaches every rank: only a split pool's follower has a shard of its own to write
    const dump = if (split.splitOf(m)) try @import("cuda_export_lane.zig").dumpDir(problem) else null;
    if (link == null and dump == null) return null;
    const checkpoint = stamps.?.name(a) catch |err| {
        problem.* = try std.fmt.allocPrint(a, "no hand-off name binds the checkpoint this rank loaded ({s}): a file changed since the load began, or a shard cannot be read or checked", .{@errorName(err)});
        return err;
    };
    return try split.Follower.open(gpa, io, m, link, dump, checkpoint, problem);
}

const Box = struct {
    io: std.Io,
    mutex: std.Io.Mutex = .init,
    tokens: std.ArrayList(u32) = .empty,
    done: ?api.Reason = null,
    drafted: u64 = 0,
    accepted: u64 = 0,
    gpa: std.mem.Allocator,

    fn event(ctx: *anyopaque, _: api.Id, e: *const api.Event) void {
        const b: *Box = @ptrCast(@alignCast(ctx));
        b.mutex.lockUncancelable(b.io);
        defer b.mutex.unlock(b.io);
        switch (e.*) {
            .tokens => |t| b.tokens.appendSlice(b.gpa, t) catch {},
            .finished => |f| {
                b.drafted = f.stats.drafted;
                b.accepted = f.stats.accepted;
                b.done = f.reason;
            },
            else => {},
        }
    }

    fn wait(b: *Box) api.Reason {
        while (true) {
            b.mutex.lockUncancelable(b.io);
            const d = b.done;
            b.mutex.unlock(b.io);
            if (d) |r| return r;
            std.Io.sleep(b.io, .fromMilliseconds(2), .awake) catch {};
        }
    }
};

pub fn generate(gpa: std.mem.Allocator, io: std.Io, pack: []const u8, assets: []const u8, trace: []const u8) !u8 {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const text = try std.Io.Dir.cwd().readFileAlloc(io, trace, a, .limited(1 << 30));
    const s = try se.Served.open(gpa, io, pack, assets, try drafts(), null, null);
    defer se.Served.close(s);
    @import("model_supervisor.zig").installStopSignals();
    const eng = s.engine();
    const Keyed = struct { seed: u64, temperature: f64, top_k: u32, top_p: f64, min_p: f64 = 0 };
    // "structure" ({kind, text}: the request's grammar, TF_DSV41_GRAMMAR=1): replayed under the same grammar
    const Structured = struct { kind: []const u8, text: []const u8 = "" };
    const Line = struct { prompt: []const u32, tokens: []const u32, drafted: ?u64 = null, sampling: ?Keyed = null, structure: ?Structured = null };
    var recs: std.ArrayList(Line) = .empty;
    var lines = std.mem.tokenizeScalar(u8, text, '\n');
    while (lines.next()) |line| try recs.append(a, try std.json.parseFromSliceLeaky(Line, a, line, .{ .ignore_unknown_fields = true }));
    // TF_DSV41_GEN_STREAMS=N: N requests in flight at once (the lanes batch them over the live slots); 1: one by one
    const streams = try @import("sys").environment.read(usize, "TF_DSV41_GEN_STREAMS", 1);
    const boxes = try a.alloc(Box, recs.items.len);
    const reqs = try a.alloc(api.Request, recs.items.len);
    var n: usize = 0;
    var equal: usize = 0;
    var drafted: u64 = 0;
    var accepted: u64 = 0;
    var at: usize = 0;
    while (at < recs.items.len) : (at += streams) {
        const end = @min(recs.items.len, at + streams);
        for (at..end) |i| {
            const rec = recs.items[i];
            boxes[i] = .{ .io = io, .gpa = gpa };
            const smp: ?api.Sampling = if (rec.sampling) |k| .{ .seed = k.seed, .temperature = k.temperature, .top_k = k.top_k, .top_p = k.top_p, .min_p = k.min_p } else null;
            reqs[i] = .{ .prompt = rec.prompt, .max_tokens = @intCast(rec.tokens.len), .drafts = try drafts(), .sampling = smp };
            if (rec.structure) |st| reqs[i].structure = .{ .kind = std.meta.stringToEnum(@FieldType(api.Structure, "kind"), st.kind) orelse return error.BadStructure, .text = st.text };
            try eng.submit(@intCast(i + 1), &reqs[i], .{ .ctx = &boxes[i], .event = Box.event });
        }
        for (at..end) |i| {
            const rec = recs.items[i];
            const box = &boxes[i];
            defer box.tokens.deinit(gpa);
            const why = box.wait();
            const same = std.mem.eql(u32, box.tokens.items, rec.tokens);
            // the first token index where the replay leaves the recorded reply (-1: none), and both draft counts
            const first: i64 = if (same) -1 else @intCast(std.mem.indexOfDiff(u32, box.tokens.items, rec.tokens) orelse @min(box.tokens.items.len, rec.tokens.len));
            n += 1;
            equal += @intFromBool(same);
            drafted += box.drafted;
            accepted += box.accepted;
            std.debug.print("{{\"line\": {d}, \"prompt\": {d}, \"tokens\": {d}, \"recorded\": {d}, \"finished\": \"{t}\", \"equal\": {}, \"first_differing\": {d}, \"drafted\": {d}, \"recorded_drafted\": {?d}, \"accepted\": {d}, \"streams\": {d}}}\n", .{ n, rec.prompt.len, box.tokens.items.len, rec.tokens.len, why, same, first, box.drafted, rec.drafted, box.accepted, streams });
        }
    }
    const ok = n > 0 and equal == n;
    std.debug.print("{s} CLI == HTTP: {d}/{d} replies equal\n", .{ if (ok) "PASS" else "FAIL", equal, n });
    // DSpark's acceptance on these replies (drafts on): accepted / drafted, and tokens a verify round
    const rate: f64 = if (drafted > 0) @as(f64, @floatFromInt(accepted)) / @as(f64, @floatFromInt(drafted)) else 0;
    std.debug.print("DSpark: {d} drafted, {d} accepted ({d:.3})\n", .{ drafted, accepted, rate });
    return if (ok) 0 else 1;
}

test "loaded follower reports startup once before following; rank zero refuses and errors propagate" {
    const Fake = struct {
        me: u32 = 1,
        f: *@This(),
        logged: u32 = 0,
        followed: u32 = 0,
        fail: bool = false,
        fn rank(m: *@This()) u32 {
            return m.me;
        }
        fn startup(m: *@This()) void {
            m.logged += 1;
        }
        fn follow(m: *@This()) !void {
            try std.testing.expectEqual(@as(u32, 1), m.logged);
            m.followed += 1;
            if (m.fail) return error.FollowFailed;
        }
    };
    var m: Fake = .{ .f = undefined };
    m.f = &m;
    try std.testing.expectEqual(@as(u8, 0), try followLoaded(&m, Fake.startup));
    try std.testing.expectEqual(@as(u32, 1), m.logged);
    try std.testing.expectEqual(@as(u32, 1), m.followed);
    m.logged = 0;
    m.followed = 0;
    m.me = 0;
    try std.testing.expectError(error.RankZeroServes, followLoaded(&m, Fake.startup));
    try std.testing.expectEqual(@as(u32, 0), m.logged);
    try std.testing.expectEqual(@as(u32, 0), m.followed);
    m.me = 1;
    m.fail = true;
    try std.testing.expectError(error.FollowFailed, followLoaded(&m, Fake.startup));
    try std.testing.expectEqual(@as(u32, 1), m.logged);
    try std.testing.expectEqual(@as(u32, 1), m.followed);
}
