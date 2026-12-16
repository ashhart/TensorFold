const std = @import("std");
const L = @import("core").lanes;
const fixture = @import("lanes_adapter_test.zig");
const numeric = @import("numeric_engine_test.zig");
const n = @import("../../../tests/qwen4/numeric_gpu.zig");
const E = @import("engine.zig").Engine(n.G);
const D = @import("numeric_lanes_test.zig").D;
const A = @import("lanes_adapter.zig").Adapter(E, D, L);
const t = std.testing;
const a = t.allocator;

fn enable(adapter: anytype) void {
    if (@hasField(@TypeOf(adapter.*), "aggregate_prefill")) adapter.aggregate_prefill = true;
}

test "Qwen4 aggregate prefill: opt-in reaches the shared admission callback and defaults retain solo callbacks" {
    var f = try fixture.Fixture.open();
    defer f.close();
    const off = f.adapter.backend();
    try t.expect(off.vtable.prefill_many == null);
    try t.expectEqual(@as(u32, 0), off.vtable.many_rows);
    enable(f.adapter);
    const on = f.adapter.backend();
    try t.expect(on.vtable.prefill_many != null);
    try t.expectEqual(off.vtable.prefill, on.vtable.prefill);
    try t.expectEqual(off.vtable.prefill_step, on.vtable.prefill_step);
    try t.expectEqual(@as(u32, 512), on.vtable.many_rows);
}

fn digest(adapter: *A, s: *L.Stream) ![32]u8 {
    const lane = try adapter.find(s);
    const state = &lane.slot.?.state;
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update(state.buffer);
    h.update(lane.slot.?.last);
    h.update(std.mem.sliceAsBytes(state.history()));
    try t.expectEqual(s.prompt_len, state.pos);
    try t.expect(lane.slot.?.has_logits);
    return h.finalResult();
}

fn numericRun(together: bool, bounded: bool) ![2][32]u8 {
    var f = try numeric.Fixture.open();
    defer f.deinit();
    var drawer: D = .{};
    var adapter = try A.init(a, f.e, &drawer);
    defer adapter.deinitDrained();
    enable(&adapter);
    if (bounded) f.e.plan.rows = 16;
    var ids: [25]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast((i * 7 + 1) % f.e.c.vocab);
    var left = try L.Stream.init(a, .{ .id = "left", .prompt = ids[0..25], .max_new = 4 });
    defer left.deinit(a);
    var right = try L.Stream.init(a, .{ .id = "right", .prompt = ids[3..20], .max_new = 4 });
    defer right.deinit(a);
    const b = adapter.backend();
    defer b.release(&left);
    defer b.release(&right);
    if (together) {
        const many = b.vtable.prefill_many orelse return error.MissingAggregatePrefill;
        try t.expect(try many(b.ptr, &.{ &left, &right }));
    } else {
        try b.prefill(&left);
        try b.prefill(&right);
    }
    const out: [2][32]u8 = .{ try digest(&adapter, &left), try digest(&adapter, &right) };
    for ([_]*L.Stream{ &left, &right }) |s| {
        const handle = try b.first(s, s.prompt_len);
        try t.expect(try b.read(handle) < f.e.c.vocab);
    }
    return out;
}

test "Qwen4 aggregate prefill: unequal multi-window prompts preserve all state and logit bytes with nonzero weights" {
    const solo = try numericRun(false, false);
    const together = try numericRun(true, false);
    const limited = try numericRun(true, true);
    try t.expectEqual(solo, together);
    try t.expectEqual(solo, limited);
}

test "Qwen4 aggregate prefill: cuts, reused state, cancellation and capacity decline before any lease or launch" {
    var f = try fixture.Fixture.open();
    defer f.close();
    enable(f.adapter);
    const b = f.adapter.backend();
    const many = b.vtable.prefill_many orelse return error.MissingAggregatePrefill;
    var left = try L.Stream.init(a, .{ .id = "left", .prompt = &.{ 1, 2, 3, 4, 5 }, .max_new = 2 });
    defer left.deinit(a);
    var right = try L.Stream.init(a, .{ .id = "right", .prompt = &.{ 6, 7 }, .max_new = 2 });
    defer right.deinit(a);
    const begins = f.e.gpu.begins;
    f.e.o.prefill_window = f.e.o.window + 1;
    try t.expect(!try many(b.ptr, &.{ &left, &right }));
    f.e.o.prefill_window = 0;
    try t.expect(!try many(b.ptr, &.{ &left, &left }));
    left.chunks = &.{3};
    try t.expect(!try many(b.ptr, &.{ &left, &right }));
    left.chunks = &.{};
    left.reuse.marks = &.{3};
    try t.expect(!try many(b.ptr, &.{ &left, &right }));
    left.reuse.marks = &.{};
    left.reuse.saved = @ptrFromInt(16);
    try t.expect(!try many(b.ptr, &.{ &left, &right }));
    left.reuse.saved = null;
    const Cancel = struct {
        fn check(_: *anyopaque) bool {
            return true;
        }
    };
    var cancelled: u8 = 0;
    left.cancel_check = .{ .ptr = &cancelled, .check = Cancel.check };
    try t.expect(!try many(b.ptr, &.{ &left, &right }));
    left.cancel_check = null;
    left.max_new = @intCast(f.e.o.capacity);
    try t.expect(!try many(b.ptr, &.{ &left, &right }));
    left.max_new = 2;
    try t.expectEqual(begins, f.e.gpu.begins);
    for (f.adapter.lanes) |lane| try t.expect(lane.stream == null);
    try b.prefill(&right);
    const before = f.e.gpu.begins;
    try t.expect(!try many(b.ptr, &.{ &left, &right }));
    try t.expectEqual(before, f.e.gpu.begins);
    b.release(&right);
}

test "Qwen4 aggregate prefill: shared forward failure releases every lease and clears partial progress" {
    var f = try fixture.Fixture.open();
    defer f.close();
    enable(f.adapter);
    var left = try L.Stream.init(a, .{ .id = "left", .prompt = &.{ 1, 2, 3, 4, 5, 6 }, .max_new = 2 });
    defer left.deinit(a);
    var right = try L.Stream.init(a, .{ .id = "right", .prompt = &.{ 6, 7 }, .max_new = 2 });
    defer right.deinit(a);
    const b = f.adapter.backend();
    const many = b.vtable.prefill_many orelse return error.MissingAggregatePrefill;
    f.e.gpu.fail_rows = 1;
    try t.expectError(error.PlantedProjection, many(b.ptr, &.{ &left, &right }));
    try t.expect(!f.e.healthy());
    for (f.adapter.lanes) |lane| try t.expect(lane.stream == null);
    try t.expectEqual(@as(u32, 0), left.fill_at.load(.acquire));
    try t.expectEqual(@as(u32, 0), right.fill_at.load(.acquire));
}

const Head = struct {
    tap: u32,
    opens: usize = 0,
    absorbed: usize = 0,
    releases: usize = 0,
    one: bool = false,
    fail: bool = false,
    fn self(p: *anyopaque) *@This() {
        return @ptrCast(@alignCast(p));
    }
    fn taps(p: *anyopaque) []const u32 {
        return @as(*const [1]u32, &self(p).tap);
    }
    fn facts(p: *anyopaque) L.drafter.Facts {
        return .{ .depth = 0, .step_ms = 0, .one_stream = self(p).one };
    }
    fn open(p: *anyopaque, _: *L.Stream) !void {
        self(p).opens += 1;
    }
    fn absorb(p: *anyopaque, items: []const L.drafter.Absorb) !void {
        if (self(p).fail) return error.PlantedAbsorb;
        for (items) |item| {
            try t.expectEqual(@as(u32, 0), item.start);
            try t.expectEqual(item.stream.prompt_len - 1, item.features.rows);
            self(p).absorbed += item.features.rows;
        }
    }
    fn hold(_: *anyopaque, _: []const L.drafter.Hold) !void {}
    fn held(_: *anyopaque, _: []const *L.Stream, _: []const []u32) !void {}
    fn release(p: *anyopaque, _: *L.Stream) void {
        self(p).releases += 1;
    }
    fn drafter(h: *@This()) L.drafter.Drafter {
        return .{ .ptr = h, .vtable = &.{ .taps = taps, .facts = facts, .open = open, .absorb = absorb, .hold = hold, .held = held, .release = release } };
    }
};

test "Qwen4 aggregate prefill: draft wrapper retain bounded callbacks and absorb both prompts" {
    var f = try fixture.Fixture.open();
    defer f.close();
    enable(f.adapter);
    var head: Head = .{ .tap = f.adapter.finalTap() };
    var wrapped = try L.drafted.Drafted.init(a, f.adapter.backend(), head.drafter());
    defer wrapped.deinit();
    if (@hasField(@TypeOf(wrapped), "aggregate_prefill")) wrapped.aggregate_prefill = true;
    const b = wrapped.backend();
    try t.expectEqual(@as(u32, @intCast(f.e.featureRows())), b.vtable.many_rows);
    var left = try L.Stream.init(a, .{ .id = "left", .prompt = &.{ 1, 2, 3, 4, 5, 6 }, .max_new = 4 });
    defer left.deinit(a);
    var right = try L.Stream.init(a, .{ .id = "right", .prompt = &.{ 7, 8, 9 }, .max_new = 4 });
    defer right.deinit(a);
    const many = b.vtable.prefill_many orelse return error.MissingAggregatePrefill;
    try t.expect(try many(b.ptr, &.{ &left, &right }));
    try t.expectEqual(@as(usize, 2), head.opens);
    try t.expectEqual(@as(usize, 7), head.absorbed);
    try t.expect(!try many(b.ptr, &.{ &left, &right }));
    b.release(&left);
    b.release(&right);
    try t.expectEqual(head.opens, head.releases);
    head.one = true;
    try t.expect(wrapped.backend().vtable.prefill_many == null);
    head.one = false;
    head.fail = true;
    try t.expectError(error.PlantedAbsorb, many(b.ptr, &.{ &left, &right }));
    try t.expectEqual(head.opens, head.releases);
    for (f.adapter.lanes) |lane| try t.expect(lane.stream == null);
    try t.expectEqual(@as(u32, 0), left.fill_at.load(.acquire));
}

fn served(together: bool) ![8]u32 {
    var f = try numeric.Fixture.open();
    defer f.deinit();
    var drawer: D = .{};
    var adapter = try A.init(a, f.e, &drawer);
    defer adapter.deinitDrained();
    if (together) enable(&adapter);
    var config = try L.Config.init(a, adapter.facts(), 16, 15);
    defer config.deinit(a);
    config.timed = false;
    var clock: L.backend.WallClock = .{ .io = std.testing.io };
    var core = L.Engine.init(a, &config, adapter.backend(), clock.clock());
    defer core.deinit();
    var left = try L.Stream.init(a, .{ .id = "left", .prompt = &.{ 1, 2, 3, 4, 5, 6 }, .max_new = 4 });
    defer left.deinit(a);
    var right = try L.Stream.init(a, .{ .id = "right", .prompt = &.{ 7, 8, 9 }, .max_new = 4 });
    defer right.deinit(a);
    var errs: [2]?anyerror = undefined;
    var done: [2]bool = undefined;
    if (together) {
        core.addStreams(&.{ &left, &right }, &errs, &done);
        for (errs, done) |err, completed| {
            if (err) |e| return e;
            try t.expect(completed);
        }
    } else for ([_]*L.Stream{ &left, &right }) |s| {
        try core.addStream(s);
        var steps: usize = 0;
        while (core.activeCount() != 0) {
            try t.expect(steps < 16);
            try core.step();
            steps += 1;
        }
    }
    var rounds: usize = 0;
    while (core.activeCount() != 0) {
        try t.expect(rounds < 16);
        try core.step();
        rounds += 1;
    }
    var out: [8]u32 = undefined;
    @memcpy(out[0..4], left.emitted());
    @memcpy(out[4..8], right.emitted());
    return out;
}

test "Qwen4 aggregate prefill: shared core first tokens and complete replies equal solo prefill" {
    try t.expectEqual(try served(false), try served(true));
}

test "Qwen4 aggregate prefill: recorded callbacks preserve the prompt bound" {
    var f = try fixture.Fixture.open();
    defer f.close();
    enable(f.adapter);
    const b = f.adapter.backend();
    var recorder: L.recorder.Recorder = undefined;
    const taps = [_]u32{f.adapter.finalTap()};
    recorder.taps = &taps;
    var recorded = try L.recorder.Recorded.init(b, &recorder);
    const wrapped = recorded.backend();
    try t.expectEqual(b.vtable.many_rows, wrapped.vtable.many_rows);
    try t.expect(wrapped.vtable.prefill_many != null);
}

test "Qwen4 aggregate prefill: cancellation after a completed chunk resets both streams before retry" {
    var f = try fixture.Fixture.open();
    defer f.close();
    enable(f.adapter);
    const b = f.adapter.backend();
    const many = b.vtable.prefill_many orelse return error.MissingAggregatePrefill;
    const Cancel = struct {
        calls: usize = 0,
        fn check(p: *anyopaque) bool {
            const c: *@This() = @ptrCast(@alignCast(p));
            c.calls += 1;
            return c.calls >= 3;
        }
    };
    var cancel: Cancel = .{};
    var left = try L.Stream.init(a, .{ .id = "left", .prompt = &.{ 1, 2, 3, 4, 5, 6 }, .max_new = 2, .cancel_check = .{ .ptr = &cancel, .check = Cancel.check } });
    defer left.deinit(a);
    var right = try L.Stream.init(a, .{ .id = "right", .prompt = &.{ 6, 7 }, .max_new = 2 });
    defer right.deinit(a);
    const before = f.e.gpu.begins;
    try t.expectError(error.Cancelled, many(b.ptr, &.{ &left, &right }));
    try t.expect(f.e.gpu.begins > before);
    try t.expect(f.e.healthy());
    for (f.adapter.lanes) |lane| try t.expect(lane.stream == null);
    try t.expectEqual(@as(u32, 0), left.fill_at.load(.acquire));
    try t.expectEqual(@as(u32, 0), right.fill_at.load(.acquire));
    left.cancel_check = null;
    try t.expect(try many(b.ptr, &.{ &left, &right }));
    b.release(&left);
    b.release(&right);
}

test "Qwen4 aggregate prefill: the environment flag defaults off and refuses malformed settings" {
    const env = @import("sys").environment;
    try t.expect(!try env.value(bool, "TF_QWEN4_AGG_PREFILL", null, false));
    try t.expect(!try env.value(bool, "TF_QWEN4_AGG_PREFILL", "0", false));
    try t.expect(try env.value(bool, "TF_QWEN4_AGG_PREFILL", "1", false));
    for ([_][]const u8{ "", "2", "true", "-1" }) |raw| try t.expectError(error.InvalidEnvironment, env.value(bool, "TF_QWEN4_AGG_PREFILL", raw, false));
}

test "Qwen4 aggregate prefill: occupied slots bound admission and unrelated nonzero states remain byte-identical" {
    var f = try numeric.Fixture.open();
    defer f.deinit();
    const path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{f.tmp.sub_path});
    defer a.free(path);
    var problem: @import("config.zig").Problem = .{};
    const e = try E.open(a, std.testing.io, path, f.b, .{ .capacity = 32, .window = 16, .streams = 4, .budget = std.math.maxInt(u64) }, &problem, n.Loader{});
    defer e.close() catch unreachable;
    var drawer: D = .{};
    var adapter = try A.init(a, e, &drawer);
    defer adapter.deinitDrained();
    enable(&adapter);
    const b = adapter.backend();
    const many = b.vtable.prefill_many orelse return error.MissingAggregatePrefill;
    var active = try L.Stream.init(a, .{ .id = "active", .prompt = &.{ 1, 2, 3, 4, 5, 6 }, .max_new = 4 });
    defer active.deinit(a);
    var peer = try L.Stream.init(a, .{ .id = "peer", .prompt = &.{ 7, 8, 9 }, .max_new = 4 });
    defer peer.deinit(a);
    var blocker = try L.Stream.init(a, .{ .id = "blocker", .prompt = &.{ 3, 2, 1 }, .max_new = 4 });
    defer blocker.deinit(a);
    var left = try L.Stream.init(a, .{ .id = "left", .prompt = &.{ 4, 6, 8, 2, 1 }, .max_new = 4 });
    defer left.deinit(a);
    var right = try L.Stream.init(a, .{ .id = "right", .prompt = &.{ 3, 5, 7 }, .max_new = 4 });
    defer right.deinit(a);
    defer for ([_]*L.Stream{ &active, &peer, &blocker, &left, &right }) |s| b.release(s);
    for ([_]*L.Stream{ &active, &peer, &blocker }) |s| try b.prefill(s);
    const kept: [2][32]u8 = .{ try digest(&adapter, &active), try digest(&adapter, &peer) };
    const bytes = f.b.held;
    try t.expect(!try many(b.ptr, &.{ &left, &right }));
    try t.expectEqual(@as(u32, 0), left.fill_at.load(.acquire));
    try t.expectEqual(@as(u32, 0), right.fill_at.load(.acquire));
    b.release(&blocker);
    try t.expect(try many(b.ptr, &.{ &left, &right }));
    try t.expectEqual(kept[0], try digest(&adapter, &active));
    try t.expectEqual(kept[1], try digest(&adapter, &peer));
    try t.expectEqual(bytes, f.b.held);
    try t.expect(e.scratch.peak <= e.scratch.capacity);
}
