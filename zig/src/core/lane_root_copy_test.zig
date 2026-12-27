//! The real lane worker keeps copy-only jobs exact without requesting positive neural depths.
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const a = std.testing.allocator;

const Target = struct {
    fake: lanes.fake.Fake = .{ .gpa = a, .probe_prompt = 120, .cycle_after = 0 },
    table: lanes.backend.Backend.VTable = undefined,
    positive: usize = 0,
    absorbs: usize = 0,
    widest: usize = 0,

    fn backend(t: *Target) lanes.backend.Backend {
        t.table = t.fake.backend().vtable.*;
        t.table.draft = draft;
        t.table.verify = verify;
        return .{ .ptr = &t.fake, .vtable = &t.table, .first_before_draft = true };
    }

    fn draft(ptr: *anyopaque, requests: []const lanes.backend.DraftRequest) !void {
        const inner: *lanes.fake.Fake = @ptrCast(@alignCast(ptr));
        const t: *Target = @fieldParentPtr("fake", inner);
        for (requests) |r| {
            t.positive += @intFromBool(r.depth > 0);
            t.absorbs += @intFromBool(r.depth == 0);
        }
        try inner.backend().draft(requests);
    }

    fn verify(ptr: *anyopaque, windows: []const lanes.backend.Window, out: []lanes.backend.Verified) !void {
        const inner: *lanes.fake.Fake = @ptrCast(@alignCast(ptr));
        const t: *Target = @fieldParentPtr("fake", inner);
        for (windows) |w| t.widest = @max(t.widest, w.rows());
        try inner.backend().verify(windows, out);
    }
};

const Box = struct {
    mutex: std.Io.Mutex = .init,
    done: ?api.Reason = null,
    ids: [300]u32 = undefined,
    used: usize = 0,
    adaptive: ?api.Stats.Adaptive = null,
    replay: @FieldType(api.Stats, "replay") = null,

    fn event(ptr: *anyopaque, _: api.Id, ev: *const api.Event) void {
        const b: *Box = @ptrCast(@alignCast(ptr));
        b.mutex.lockUncancelable(std.testing.io);
        defer b.mutex.unlock(std.testing.io);
        switch (ev.*) {
            .tokens => |tokens| for (tokens) |t| {
                if (b.used < b.ids.len) b.ids[b.used] = t;
                b.used += 1;
            },
            .finished => |f| {
                b.adaptive = f.stats.adaptive;
                b.replay = f.stats.replay;
                b.done = f.reason;
            },
            else => {},
        }
    }

    fn wait(b: *Box) !void {
        for (0..10000) |_| {
            b.mutex.lockUncancelable(std.testing.io);
            const d = b.done;
            b.mutex.unlock(std.testing.io);
            if (d) |reason| return std.testing.expectEqual(api.Reason.length, reason);
            try std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake);
        }
        return error.WorkerTimedOut;
    }
};

test "root copy: the production lane host serves copied requests without positive head depths" {
    try workerCopies(false);
}

test "indexed suffix: the production lane host constructs indexed proposers and skips positive MTP depths" {
    try workerCopies(true);
}

fn workerCopies(indexed: bool) !void {
    var m: lanes.Model = .{ .exact_width = 16, .batch_rows = 32, .hidden_rows = true, .context_copies = true, .copy_match = 3, .mtp = true, .shared_costs = &.{ .{ .width = 1, .ms = 1 }, .{ .width = 32, .ms = 32 } }, .speculate = true, .speculate_early = true, .drafts = 6, .draft_streams = true };
    m.root_copies = true;
    var cfg = try lanes.Config.init(a, m, 16, 15);
    cfg.indexed_suffix = indexed;
    defer cfg.deinit(a);
    var target: Target = .{};
    defer target.fake.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(a, &cfg, target.backend(), clock.clock());
    defer core.deinit();
    var host = api.LaneHost.init(a, std.testing.io, &core, .{ .lanes = 2 });
    host.min_match = 3;
    var stopped = false;
    defer if (!stopped) host.stop();
    var prompt: [120]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast(11 + i % 3);
    const req: api.Request = .{ .prompt = &prompt, .max_tokens = 80 };
    var boxes: [2]Box = .{ .{}, .{} };
    for (&boxes, 1..) |*b, id| try host.engine().submit(@intCast(id), &req, .{ .ctx = b, .event = Box.event });
    try host.start(); // both are queued, so their shared rounds end together
    for (&boxes) |*b| try b.wait();
    host.stop();
    stopped = true;
    for (&boxes) |*b| {
        try std.testing.expectEqual(@as(usize, 80), b.used);
        for (b.ids[0..80], 0..) |token, i| try std.testing.expectEqual(@as(u32, @intCast(11 + i % 3)), token);
    }
    if (indexed) {
        try std.testing.expect(target.positive <= boxes.len);
        try std.testing.expect(target.absorbs > boxes.len);
    } else try std.testing.expectEqual(@as(usize, 0), target.positive);
}

test "root copy: the lone worker verifies a long cycle in the family's pattern window, 16 rows where it names none" {
    var prompt: [120]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast(11 + i % 3);
    var rounds: [2]u64 = undefined;
    for ([_]u32{ 0, 64 }, [_]usize{ 16, 64 }, &rounds) |pattern_rows, widest, *ran| {
        var cfg = try lanes.Config.init(a, .{
            .exact_width = 128,
            .first_copy_rows = 64,
            .pattern_rows = pattern_rows,
            .root_copies = true,
            .copy_match = 6,
            .hidden_rows = true,
            .batch_rows = 128,
            .mtp = true,
            .speculate = true,
            .speculate_early = false,
            .drafts = 15,
            .draft_streams = true,
            .shared_costs = &.{ .{ .width = 1, .ms = 1 }, .{ .width = 128, .ms = 128 } },
        }, 128, 127);
        defer cfg.deinit(a);
        var target: Target = .{};
        defer target.fake.deinit();
        var clock: lanes.fake.FixedClock = .{};
        var core = lanes.Engine.init(a, &cfg, target.backend(), clock.clock());
        defer core.deinit();
        var host = api.LaneHost.init(a, std.testing.io, &core, .{ .lanes = 2 });
        try host.start();
        var stopped = false;
        defer if (!stopped) host.stop();
        var box: Box = .{};
        try host.engine().submit(1, &.{ .prompt = &prompt, .max_tokens = 300 }, .{ .ctx = &box, .event = Box.event });
        try box.wait();
        host.stop();
        stopped = true;
        try std.testing.expectEqual(@as(usize, 300), box.used);
        for (box.ids, 0..) |token, i| try std.testing.expectEqual(@as(u32, @intCast(11 + i % 3)), token);
        try std.testing.expectEqual(widest, target.widest);
        try std.testing.expectEqual(@as(usize, 0), target.positive);
        ran.* = target.fake.rounds;
    }
    try std.testing.expect(rounds[1] < rounds[0]);
}

test "root copy: edit-cache policy is frozen at startup before checkpoint planning" {
    const sys = @import("sys");
    const pc = @import("prompt_cache.zig");
    const name = "TF_EDIT_CACHE";
    const old = if (sys.environment.rawText(name)) |raw| try a.dupeSentinel(u8, raw, 0) else null;
    defer {
        if (old) |raw| {
            _ = sys.env.setenv(name, raw.ptr, 1);
            a.free(raw);
        } else _ = sys.env.unsetenv(name);
    }
    for ([_]?[:0]const u8{ null, "0", "1" }) |raw| {
        if (raw) |value| {
            _ = sys.env.setenv(name, value.ptr, 1);
        } else _ = sys.env.unsetenv(name);
        var cfg = try lanes.Config.init(a, .{}, 1, 0);
        defer cfg.deinit(a);
        var target = lanes.fake.Fake{ .gpa = a };
        defer target.deinit();
        var clock: lanes.fake.FixedClock = .{};
        var core = lanes.Engine.init(a, &cfg, target.backend(), clock.clock());
        defer core.deinit();
        var snaps: @import("prompt_cache_fake.zig").Fake = .{ .gpa = a };
        var store = pc.Store.init(a, snaps.snapshots(), .{ .planned = true, .grid = 2048 }, 1 << 20);
        defer store.deinit();
        var host = api.LaneHost.init(a, std.testing.io, &core, .{ .lanes = 1 });
        host.cache = &store;
        try host.start();
        host.stop();
        try std.testing.expectEqual(@as(?bool, raw != null and std.mem.eql(u8, raw.?, "1")), store.rules.edit_cache);
        _ = sys.env.setenv(name, "poison-after-startup", 1);
        const prompt: [13008]u32 = @splat(1);
        const marks = try @import("prompt_interior.zig").add(&store, a, &prompt, 0, 13000, 16, &.{}, &.{}, &.{}, 0, 0, null);
        a.free(marks);
    }
    try std.testing.expect(std.mem.indexOf(u8, @embedFile("prompt_interior.zig"), "environment.read") == null);
}

test "root copy: worker telemetry reports independent vote activity and effective scoped edit-cache policy" {
    const m: lanes.Model = .{ .exact_width = 16, .batch_rows = 32, .hidden_rows = true, .root_copies = true, .context_copies = true, .mtp = true, .shared_costs = &.{ .{ .width = 1, .ms = 1 }, .{ .width = 32, .ms = 32 } }, .speculate = true, .drafts = 4, .draft_streams = true };
    const Cell = struct { edit: bool = false, vote: bool = false, override: ?bool = null, wrong: bool = false };
    for ([_]Cell{ .{}, .{ .edit = true }, .{ .vote = true }, .{ .edit = true, .vote = true }, .{ .edit = true, .vote = true, .override = false }, .{ .override = true }, .{ .edit = true, .override = false }, .{ .vote = true, .wrong = true } }) |cell| {
        var cfg = try lanes.Config.init(a, m, 16, 15);
        defer cfg.deinit(a);
        cfg.edit_cache = cell.edit;
        cfg.suffix_vote = cell.vote;
        var target = lanes.fake.Fake{ .gpa = a, .head_accepts = 0 };
        defer target.deinit();
        var clock: lanes.fake.FixedClock = .{};
        var core = lanes.Engine.init(a, &cfg, target.backend(), clock.clock());
        defer core.deinit();
        const pc = @import("prompt_cache.zig");
        var snapshots: @import("prompt_cache_fake.zig").Fake = .{ .gpa = a };
        var cache = pc.Store.init(a, snapshots.snapshots(), .{ .planned = true, .grid = 2048 }, 1 << 20);
        defer cache.deinit();
        var host = api.LaneHost.init(a, std.testing.io, &core, .{ .lanes = 1 });
        host.cache = &cache;
        const scope: u64 = if (cell.override != null) 7 else 0;
        if (cell.override) |enabled| {
            const slot = try host.scoped.open(a, &cache, scope);
            slot.store.rules.edit_cache = enabled;
        }
        const guess: u32 = if (cell.wrong) 28 else 27;
        const prompt = [_]u32{ 29 - 3 * (guess - 27), 1, 2, 3, guess, 25, 7, 1, 2, 3, guess, 25, 8, 1, 2, 3, guess, 25, 6, 1, 2 };
        const req: api.Request = .{ .prompt = &prompt, .max_tokens = 4, .scope = scope };
        var box = Box{};
        try host.start();
        defer host.stop();
        try host.engine().submit(1, &req, .{ .ctx = &box, .event = Box.event });
        try box.wait();
        try std.testing.expectEqualSlices(u32, &.{ 3, 27, 25, 9 }, box.ids[0..box.used]);
        const effective = cell.override orelse cell.edit;
        const want: ?api.Stats.Adaptive = if (cell.edit or cell.vote or effective) .{
            .edit_cache = effective,
            .suffix_vote = cell.vote,
            .voted_tokens = if (cell.vote) 2 else 0,
            .voted_accepted = if (cell.vote and !cell.wrong) 2 else 0,
        } else null;
        try std.testing.expectEqualDeep(want, box.adaptive);
    }
}

test "root copy: prior output saves rounds and a stale continuation cannot change a greedy or seeded stream" {
    var cfg = try lanes.Config.init(a, .{ .exact_width = 16, .batch_rows = 32, .hidden_rows = true }, 16, 15);
    defer cfg.deinit(a);
    var target = lanes.fake.Fake{ .gpa = a };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(a, &cfg, target.backend(), clock.clock());
    defer core.deinit();
    var host = api.LaneHost.init(a, std.testing.io, &core, .{ .lanes = 2 });
    try host.start();
    defer host.stop();
    var id: u64 = 0;
    for ([_]?lanes.Sampling{ null, .{ .seed = 52, .temperature = 0.7, .top_k = 0, .top_p = 0.95 } }) |sampling| {
        var req = api.Request{ .prompt = &.{ 11, 8, 3, 1 }, .max_tokens = 32, .sampling = sampling, .drafts = false };
        var reference = Box{};
        id += 1;
        try host.engine().submit(@intCast(id), &req, .{ .ctx = &reference, .event = Box.event });
        try reference.wait();
        // each one-position edit of the earlier answer keeps the reference reply, and some edit is proposed and refused
        var caught = false;
        for (0..33) |edit| {
            var prior: [32]u32 = reference.ids[0..32].*;
            if (edit < 32) prior[edit] = (prior[edit] + 1) % 97;
            req.drafts = true;
            req.draft_token_ids = &prior;
            var result = Box{};
            id += 1;
            try host.engine().submit(@intCast(id), &req, .{ .ctx = &result, .event = Box.event });
            try result.wait();
            try std.testing.expectEqualSlices(u32, reference.ids[0..32], result.ids[0..result.used]);
            const counts = result.replay orelse return error.NoReplay;
            if (edit == 32) try std.testing.expect(counts.kept > 1 and counts.checked == counts.kept);
            caught = caught or counts.checked > counts.kept;
        }
        try std.testing.expect(caught);
    }
}
