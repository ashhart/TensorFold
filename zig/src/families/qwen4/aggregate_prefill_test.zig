//! Deterministic host regression tests for opt-in Qwen4 CUDA cross-session aggregate prefill scheduling.
const std = @import("std");
const L = @import("core").lanes;
const agg = @import("aggregate_prefill.zig");
const fixture = @import("lanes_adapter_test.zig");
const numeric = @import("numeric_engine_test.zig");
const n = @import("../../../tests/qwen4/numeric_gpu.zig");
const E = @import("engine.zig").Engine(n.G);
const D = @import("numeric_lanes_test.zig").D;
const A = @import("lanes_adapter.zig").Adapter(E, D, L);
const t = std.testing;
const a = t.allocator;

fn enable(adapter: anytype) void {
    adapter.aggregate_prefill = true;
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

test "Qwen4 aggregate prefill: opt-in exposes bounded callbacks while defaults and single-lane keep solo vtable" {
    var f = try fixture.Fixture.open();
    defer f.close();
    const off = f.adapter.backend();
    try t.expect(off.vtable.prefill_many == null);
    try t.expect(off.vtable.prefill_many_features == null);
    try t.expectEqual(@as(u32, 0), off.vtable.many_rows);
    try t.expectEqual(@as(u32, 0), off.vtable.many_streams);
    enable(f.adapter);
    const on = f.adapter.backend();
    try t.expect(on.vtable.prefill_many != null);
    try t.expect(on.vtable.prefill_many_features != null);
    try t.expectEqual(off.vtable.prefill, on.vtable.prefill);
    try t.expectEqual(off.vtable.prefill_step, on.vtable.prefill_step);
    try t.expectEqual(@as(u32, @intCast(f.e.o.capacity)), on.vtable.many_rows);
    try t.expectEqual(@as(u32, 4), on.vtable.many_streams);
    const saved = f.adapter.lanes;
    f.adapter.lanes = saved[0..1];
    defer f.adapter.lanes = saved;
    const single = f.adapter.backend();
    try t.expect(single.vtable.prefill_many == null);
    try t.expectEqual(@as(u32, 0), single.vtable.many_rows);
    try t.expectEqual(@as(u32, 0), single.vtable.many_streams);
}

test "Qwen4 aggregate prefill: wide prefill disables registration at normal and 16-token capacity while agg alone batches" {
    var f = try fixture.Fixture.open();
    defer f.close();
    enable(f.adapter);
    var left = try L.Stream.init(a, .{ .id = "left", .prompt = &.{ 1, 2, 3, 4, 5 }, .max_new = 2 });
    defer left.deinit(a);
    var right = try L.Stream.init(a, .{ .id = "right", .prompt = &.{ 6, 7, 8 }, .max_new = 2 });
    defer right.deinit(a);
    const orig_cap = f.e.o.capacity;
    for ([_]usize{ orig_cap, 16 }) |cap| {
        f.e.o.capacity = cap;
        f.e.o.prefill_window = 32;
        const wide = f.adapter.backend();
        try t.expect(wide.vtable.prefill_many == null);
        try t.expectEqual(@as(u32, 0), wide.vtable.many_rows);
        try t.expectEqual(@as(u32, 0), wide.vtable.many_streams);
        const begins = f.e.gpu.begins;
        const pair = [_]*L.Stream{ &left, &right };
        try t.expect(!try agg.run(f.adapter, &pair));
        try t.expectEqual(begins, f.e.gpu.begins);
        for (f.adapter.lanes) |lane| try t.expect(lane.stream == null);
    }
    f.e.o.prefill_window = 0;
    for ([_]usize{ orig_cap, 16 }) |cap| {
        f.e.o.capacity = cap;
        const b = f.adapter.backend();
        const many = b.vtable.prefill_many orelse return error.MissingAggregatePrefill;
        try t.expectEqual(@as(u32, @intCast(cap)), b.vtable.many_rows);
        try t.expect(try many(b.ptr, &.{ &left, &right }));
        b.release(&left);
        b.release(&right);
    }
    f.e.o.capacity = orig_cap;
}

test "Qwen4 aggregate prefill: selectHeadRows skips intermediate chunks and minimizes finishing windows" {
    try t.expectEqual(@import("arena.zig").HeadRows.none, agg.selectHeadRows(64, null));
    try t.expectEqual(@import("arena.zig").HeadRows.last, agg.selectHeadRows(26, 25));
    try t.expectEqual(@import("arena.zig").HeadRows{ .window = .{ .start = 19, .count = 13 } }, agg.selectHeadRows(32, 19));
    var f = try fixture.Fixture.open();
    defer f.close();
    enable(f.adapter);
    const b = f.adapter.backend();
    const many = b.vtable.prefill_many orelse return error.MissingAggregatePrefill;
    var left = try L.Stream.init(a, .{ .id = "left", .prompt = &.{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 }, .max_new = 2 });
    defer left.deinit(a);
    var right = try L.Stream.init(a, .{ .id = "right", .prompt = &.{ 2, 3, 4, 5, 6 }, .max_new = 2 });
    defer right.deinit(a);
    const before_projects = f.e.gpu.projects;
    const before_begins = f.e.gpu.begins;
    try t.expect(try many(b.ptr, &.{ &left, &right }));
    try t.expectEqual(before_begins + 3, f.e.gpu.begins);
    try t.expect(f.e.gpu.projects > before_projects);
    try t.expect((try f.adapter.find(&left)).slot.?.has_logits);
    try t.expect((try f.adapter.find(&right)).slot.?.has_logits);
    b.release(&left);
    b.release(&right);
}

fn numericTwoRun(together: bool, bounded: bool) ![2][32]u8 {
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

fn numericFourRun(together: bool, tight_rows: bool) !struct { hashes: [4][32]u8, firsts: [4]u32 } {
    var f = try numeric.Fixture.open();
    defer f.deinit();
    const path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{f.tmp.sub_path});
    defer a.free(path);
    var problem: @import("config.zig").Problem = .{};
    const e = try E.open(a, std.testing.io, path, f.b, .{ .capacity = 40, .window = 8, .streams = 4, .budget = std.math.maxInt(u64) }, &problem, n.Loader{});
    defer e.close() catch unreachable;
    if (tight_rows) e.plan.rows = 16;
    var drawer: D = .{};
    var adapter = try A.init(a, e, &drawer);
    defer adapter.deinitDrained();
    enable(&adapter);
    var ids: [36]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast((i * 11 + 3) % e.c.vocab);
    var s0 = try L.Stream.init(a, .{ .id = "s0", .prompt = ids[0..29], .max_new = 4 });
    defer s0.deinit(a);
    var s1 = try L.Stream.init(a, .{ .id = "s1", .prompt = ids[2..18], .max_new = 4 });
    defer s1.deinit(a);
    var s2 = try L.Stream.init(a, .{ .id = "s2", .prompt = ids[5..12], .max_new = 4 });
    defer s2.deinit(a);
    var s3 = try L.Stream.init(a, .{ .id = "s3", .prompt = ids[4..23], .max_new = 4 });
    defer s3.deinit(a);
    const list = [_]*L.Stream{ &s0, &s1, &s2, &s3 };
    const b = adapter.backend();
    defer for (list) |s| b.release(s);
    if (together) {
        const many = b.vtable.prefill_many orelse return error.MissingAggregatePrefill;
        try t.expect(try many(b.ptr, &list));
    } else for (list) |s| try b.prefill(s);
    var hashes: [4][32]u8 = undefined;
    var firsts: [4]u32 = undefined;
    for (list, 0..) |s, i| {
        hashes[i] = try digest(&adapter, s);
        firsts[i] = try b.read(try b.first(s, s.prompt_len));
    }
    return .{ .hashes = hashes, .firsts = firsts };
}

test "Qwen4 aggregate prefill: unequal 2-session and 4-session prompts match solo state, logits and round-robin bounds" {
    const solo2 = try numericTwoRun(false, false);
    try t.expectEqual(solo2, try numericTwoRun(true, false));
    try t.expectEqual(solo2, try numericTwoRun(true, true));
    const solo4 = try numericFourRun(false, false);
    const batch4 = try numericFourRun(true, false);
    const rr4 = try numericFourRun(true, true);
    try t.expectEqual(solo4.hashes, batch4.hashes);
    try t.expectEqual(solo4.firsts, batch4.firsts);
    try t.expectEqual(solo4.hashes, rr4.hashes);
    try t.expectEqual(solo4.firsts, rr4.firsts);
}

test "Qwen4 aggregate prefill: preflight declines incompatible batches before lease and fires end marks after batch" {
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
    const Always = struct {
        fn check(_: *anyopaque) bool {
            return true;
        }
    };
    var flag: u8 = 0;
    left.cancel_check = .{ .ptr = &flag, .check = Always.check };
    try t.expect(!try many(b.ptr, &.{ &left, &right }));
    left.cancel_check = null;
    left.yield_check = .{ .ptr = &flag, .check = Always.check };
    try t.expect(!try many(b.ptr, &.{ &left, &right }));
    left.yield_check = null;
    left.max_new = @intCast(f.e.o.capacity);
    try t.expect(!try many(b.ptr, &.{ &left, &right }));
    left.max_new = 2;
    const Trace = struct {
        fn emit(_: *anyopaque, _: []const u8, _: @import("engine_test.zig").B.Buffer, _: usize, _: usize, _: usize, _: @import("node_trace.zig").Kind, _: usize) !void {
            return error.UnexpectedTrace;
        }
    };
    f.e.trace = .{ .ctx = &flag, .emit = Trace.emit };
    try t.expect(!try many(b.ptr, &.{ &left, &right }));
    f.e.trace = null;
    try t.expectEqual(begins, f.e.gpu.begins);
    for (f.adapter.lanes) |lane| try t.expect(lane.stream == null);
    const MarkHook = struct {
        at: u32 = 0,
        fn save(p: *anyopaque, _: *L.Stream, at: u32) void {
            const h: *@This() = @ptrCast(@alignCast(p));
            h.at = at;
        }
    };
    var mark_hook: MarkHook = .{};
    left.reuse.marks = &.{5};
    left.reuse.hook = .{ .ptr = &mark_hook, .at = MarkHook.save };
    try t.expect(try many(b.ptr, &.{ &left, &right }));
    try t.expectEqual(@as(u32, 5), mark_hook.at);
    try t.expectEqual(@as(u32, 5), left.fill_at.load(.acquire));
    try t.expectEqual(@as(u32, 2), right.fill_at.load(.acquire));
    b.release(&left);
    b.release(&right);
}

test "Qwen4 aggregate prefill: forward failure, drain failure and mid-batch cancel or yield roll back cleanly" {
    {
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
    {
        var f = try fixture.Fixture.open();
        defer f.close();
        enable(f.adapter);
        var left = try L.Stream.init(a, .{ .id = "left", .prompt = &.{ 1, 2, 3, 4, 5, 6 }, .max_new = 2 });
        defer left.deinit(a);
        var right = try L.Stream.init(a, .{ .id = "right", .prompt = &.{ 6, 7 }, .max_new = 2 });
        defer right.deinit(a);
        const b = f.adapter.backend();
        const many = b.vtable.prefill_many orelse return error.MissingAggregatePrefill;
        f.b.fail_drain = true;
        try t.expectError(error.PlantedDrain, many(b.ptr, &.{ &left, &right }));
        f.b.fail_drain = false;
        try t.expect(!f.e.healthy());
        for (f.adapter.lanes) |lane| try t.expect(lane.stream == null);
        try t.expectEqual(@as(u32, 0), left.fill_at.load(.acquire));
        try t.expectEqual(@as(u32, 0), right.fill_at.load(.acquire));
    }
    for ([_]bool{ false, true }) |yielding| {
        var f = try fixture.Fixture.open();
        defer f.close();
        enable(f.adapter);
        const b = f.adapter.backend();
        const many = b.vtable.prefill_many orelse return error.MissingAggregatePrefill;
        const Trigger = struct {
            calls: usize = 0,
            fn check(p: *anyopaque) bool {
                const c: *@This() = @ptrCast(@alignCast(p));
                c.calls += 1;
                return c.calls >= 3;
            }
        };
        var trig: Trigger = .{};
        var left = try L.Stream.init(a, .{ .id = "left", .prompt = &.{ 1, 2, 3, 4, 5, 6 }, .max_new = 2 });
        defer left.deinit(a);
        if (yielding) left.yield_check = .{ .ptr = &trig, .check = Trigger.check } else left.cancel_check = .{ .ptr = &trig, .check = Trigger.check };
        var right = try L.Stream.init(a, .{ .id = "right", .prompt = &.{ 6, 7 }, .max_new = 2 });
        defer right.deinit(a);
        const before = f.e.gpu.begins;
        try t.expectError(if (yielding) error.Yielded else error.Cancelled, many(b.ptr, &.{ &left, &right }));
        try t.expect(f.e.gpu.begins > before);
        try t.expect(f.e.healthy());
        for (f.adapter.lanes) |lane| try t.expect(lane.stream == null);
        try t.expectEqual(@as(u32, 0), left.fill_at.load(.acquire));
        try t.expectEqual(@as(u32, 0), right.fill_at.load(.acquire));
        left.cancel_check = null;
        left.yield_check = null;
        try t.expect(try many(b.ptr, &.{ &left, &right }));
        b.release(&left);
        b.release(&right);
    }
}

const Head = struct {
    tap: u32,
    reach: u32 = 0,
    opens: usize = 0,
    absorbed: usize = 0,
    releases: usize = 0,
    one: bool = false,
    fail: bool = false,
    next_start: std.AutoHashMapUnmanaged(*L.Stream, u64) = .empty,
    fn self(p: *anyopaque) *@This() {
        return @ptrCast(@alignCast(p));
    }
    fn taps(p: *anyopaque) []const u32 {
        return @as(*const [1]u32, &self(p).tap);
    }
    fn facts(p: *anyopaque) L.drafter.Facts {
        const h = self(p);
        return .{ .depth = 0, .step_ms = 0, .one_stream = h.one, .prompt_reach = h.reach };
    }
    fn open(p: *anyopaque, s: *L.Stream) !void {
        const h = self(p);
        h.opens += 1;
        const need: u64 = if (h.reach > 0) (s.prompt_len -| 1) -| h.reach else 0;
        try h.next_start.put(a, s, need);
    }
    fn absorb(p: *anyopaque, items: []const L.drafter.Absorb) !void {
        const h = self(p);
        if (h.fail) return error.PlantedAbsorb;
        for (items) |item| {
            const expected = h.next_start.get(item.stream) orelse return error.UnknownStream;
            try t.expectEqual(expected, item.start);
            try t.expectEqual(item.features.rows, item.follow.len);
            try h.next_start.put(a, item.stream, item.start + item.features.rows);
            h.absorbed += item.features.rows;
        }
    }
    fn hold(_: *anyopaque, _: []const L.drafter.Hold) !void {}
    fn held(_: *anyopaque, _: []const *L.Stream, _: []const []u32) !void {}
    fn release(p: *anyopaque, s: *L.Stream) void {
        const h = self(p);
        _ = h.next_start.remove(s);
        h.releases += 1;
    }
    fn drafter(h: *@This()) L.drafter.Drafter {
        return .{ .ptr = h, .vtable = &.{ .taps = taps, .facts = facts, .open = open, .absorb = absorb, .hold = hold, .held = held, .release = release } };
    }
};

test "Qwen4 aggregate prefill: drafted wrapper streams multi-chunk taps past ring size, handles reach and rolls back" {
    var f = try fixture.Fixture.open();
    defer f.close();
    enable(f.adapter);
    var head: Head = .{ .tap = f.adapter.finalTap() };
    defer head.next_start.deinit(a);
    var wrapped = try L.drafted.Drafted.init(a, f.adapter.backend(), head.drafter());
    defer wrapped.deinit();
    const b = wrapped.backend();
    try t.expectEqual(@as(u32, @intCast(f.e.o.capacity)), b.vtable.many_rows);
    try t.expectEqual(@as(u32, 4), b.vtable.many_streams);
    try t.expect(f.e.featureRows() == 8);
    var left = try L.Stream.init(a, .{ .id = "left", .prompt = &.{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14 }, .max_new = 4, .drafts = true });
    defer left.deinit(a);
    var right = try L.Stream.init(a, .{ .id = "right", .prompt = &.{ 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13 }, .max_new = 4, .drafts = true });
    defer right.deinit(a);
    const many = b.vtable.prefill_many orelse return error.MissingAggregatePrefill;
    try t.expect(try many(b.ptr, &.{ &left, &right }));
    try t.expectEqual(@as(usize, 2), head.opens);
    try t.expectEqual(@as(usize, 23), head.absorbed);
    try t.expect(!try many(b.ptr, &.{ &left, &right }));
    b.release(&left);
    b.release(&right);
    try t.expectEqual(head.opens, head.releases);
    head.absorbed = 0;
    head.reach = 3;
    try t.expect(try many(b.ptr, &.{ &left, &right }));
    try t.expectEqual(@as(usize, 6), head.absorbed);
    b.release(&left);
    b.release(&right);
    head.reach = 0;
    head.absorbed = 0;
    var plain = try L.Stream.init(a, .{ .id = "plain", .prompt = &.{ 4, 5, 6, 7, 8 }, .max_new = 4, .drafts = false });
    defer plain.deinit(a);
    var one_tok = try L.Stream.init(a, .{ .id = "one", .prompt = &.{9}, .max_new = 4, .drafts = true });
    defer one_tok.deinit(a);
    try t.expect(try many(b.ptr, &.{ &plain, &one_tok }));
    try t.expectEqual(@as(usize, 0), head.absorbed);
    b.release(&plain);
    b.release(&one_tok);
    try t.expectEqual(head.opens, head.releases);
    head.one = true;
    try t.expect(wrapped.backend().vtable.prefill_many == null);
    try t.expectEqual(@as(u32, 0), wrapped.backend().vtable.many_rows);
    try t.expectEqual(@as(u32, 0), wrapped.backend().vtable.many_streams);
    head.one = false;
    head.fail = true;
    try t.expectError(error.PlantedAbsorb, many(b.ptr, &.{ &left, &right }));
    try t.expectEqual(head.opens, head.releases);
    for (f.adapter.lanes) |lane| try t.expect(lane.stream == null);
    try t.expectEqual(@as(u32, 0), left.fill_at.load(.acquire));
    try t.expectEqual(@as(u32, 0), right.fill_at.load(.acquire));
}

fn servedFour(together: bool) ![16]u32 {
    var f = try numeric.Fixture.open();
    defer f.deinit();
    const path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{f.tmp.sub_path});
    defer a.free(path);
    var problem: @import("config.zig").Problem = .{};
    const e = try E.open(a, std.testing.io, path, f.b, .{ .capacity = 40, .window = 8, .streams = 4, .budget = std.math.maxInt(u64) }, &problem, n.Loader{});
    defer e.close() catch unreachable;
    var drawer: D = .{};
    var adapter = try A.init(a, e, &drawer);
    defer adapter.deinitDrained();
    if (together) enable(&adapter);
    var config = try L.Config.init(a, adapter.facts(), 8, 7);
    defer config.deinit(a);
    config.timed = false;
    var clock: L.backend.WallClock = .{ .io = std.testing.io };
    var core = L.Engine.init(a, &config, adapter.backend(), clock.clock());
    defer core.deinit();
    var s0 = try L.Stream.init(a, .{ .id = "s0", .prompt = &.{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 }, .max_new = 4 });
    defer s0.deinit(a);
    var s1 = try L.Stream.init(a, .{ .id = "s1", .prompt = &.{ 7, 8, 9 }, .max_new = 4 });
    defer s1.deinit(a);
    var s2 = try L.Stream.init(a, .{ .id = "s2", .prompt = &.{ 2, 4, 6, 8, 10, 12, 14, 16 }, .max_new = 4 });
    defer s2.deinit(a);
    var s3 = try L.Stream.init(a, .{ .id = "s3", .prompt = &.{ 5, 1, 3, 7, 9, 11 }, .max_new = 4 });
    defer s3.deinit(a);
    const list = [_]*L.Stream{ &s0, &s1, &s2, &s3 };
    var errs: [4]?anyerror = undefined;
    var done: [4]bool = undefined;
    if (together) {
        core.addStreams(&list, &errs, &done);
        for (errs, done) |err, completed| {
            if (err) |fail_err| return fail_err;
            try t.expect(completed);
        }
        var rounds: usize = 0;
        while (core.activeCount() != 0) {
            try t.expect(rounds < 24);
            try core.step();
            rounds += 1;
        }
    } else for (list) |s| {
        try core.addStream(s);
        var steps: usize = 0;
        while (core.activeCount() != 0) {
            try t.expect(steps < 24);
            try core.step();
            steps += 1;
        }
    }
    var out: [16]u32 = undefined;
    for (list, 0..) |s, i| @memcpy(out[i * 4 ..][0..4], s.emitted());
    return out;
}

test "Qwen4 aggregate prefill: shared core 4-session replies equal solo and active decode caps batchable length" {
    try t.expectEqual(try servedFour(false), try servedFour(true));
    var f = try fixture.Fixture.open();
    defer f.close();
    f.e.o.capacity = 4096;
    enable(f.adapter);
    const b = f.adapter.backend();
    var config = try L.Config.init(a, f.adapter.facts(), 4, 3);
    defer config.deinit(a);
    config.timed = false;
    var clock: L.backend.WallClock = .{ .io = std.testing.io };
    var core = L.Engine.init(a, &config, b, clock.clock());
    defer core.deinit();
    const long_ids: [1024]u32 = @splat(1);
    const short_ids: [256]u32 = @splat(2);
    var long_s = try L.Stream.init(a, .{ .id = "long", .prompt = &long_ids, .max_new = 2 });
    defer long_s.deinit(a);
    var short_s = try L.Stream.init(a, .{ .id = "short", .prompt = &short_ids, .max_new = 2 });
    defer short_s.deinit(a);
    try t.expect(core.batchable(&long_s));
    try t.expect(core.batchable(&short_s));
    try core.live.append(a, &short_s);
    defer _ = core.live.pop();
    try t.expect(!core.batchable(&long_s));
    try t.expect(core.batchable(&short_s));
}

test "Qwen4 aggregate prefill: recorded wrapper preserves many_rows and many_streams bounds" {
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
    try t.expectEqual(b.vtable.many_streams, wrapped.vtable.many_streams);
    try t.expect(wrapped.vtable.prefill_many != null);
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

test "Qwen4 aggregate prefill: the environment flag defaults off and refuses malformed settings" {
    const env = @import("sys").environment;
    try t.expect(!try env.value(bool, "TF_QWEN4_AGG_PREFILL", null, false));
    try t.expect(!try env.value(bool, "TF_QWEN4_AGG_PREFILL", "0", false));
    try t.expect(try env.value(bool, "TF_QWEN4_AGG_PREFILL", "1", false));
    for ([_][]const u8{ "", "2", "true", "-1", " 1" }) |raw| try t.expectError(error.InvalidEnvironment, env.value(bool, "TF_QWEN4_AGG_PREFILL", raw, false));
}

test "Qwen4 aggregate prefill: paged state keeps the ordinary stepped entry points" {
    var f = try fixture.Fixture.open();
    defer f.close();
    enable(f.adapter);
    f.e.plan.paged = true;
    defer f.e.plan.paged = false;
    const backend = f.adapter.backend();
    try t.expect(backend.vtable.prefill_many == null);
    try t.expect(backend.vtable.prefill_step != null);
}
