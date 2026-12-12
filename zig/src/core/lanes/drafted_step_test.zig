//! A stepping target's prompt through the drafter wrapper: a step at a time, each step's rows absorbed.
const std = @import("std");
const be = @import("backend.zig");
const Config = @import("config.zig").Config;
const Engine = @import("engine.zig").Engine;
const sm = @import("stream.zig");
const fake = @import("fake.zig");
const Drafted = @import("drafted.zig").Drafted;
const SuffixLookup = @import("proposer.zig").SuffixLookup;
const dt = @import("drafted_test.zig");

const gpa = std.testing.allocator;
const Case = dt.Case;
const run = dt.run;
const freeOut = dt.freeOut;
const base = dt.base;
const FakeDrafter = dt.FakeDrafter;
const long = dt.long;
const p1 = dt.p1;
const sampled = dt.sampled;

// FakeDrafter's open, counting opens that found the stream's target lane already open (its cache, a pool lane's run)
var lane_target: *const fake.Fake = undefined;
var opened_on_lane: u32 = 0;
var fake_open: *const fn (*anyopaque, *sm.Stream) anyerror!void = undefined;
fn countedOpen(ptr: *anyopaque, s: *sm.Stream) anyerror!void {
    opened_on_lane += @intFromBool(lane_target.lanes.contains(s));
    return fake_open(ptr, s);
}

test "a stepping target's prompt goes in a step at a time through the wrapper: the drafter absorbs each step's rows, the reply is the whole prefill's" {
    const cases = [_]Case{ .{ .prompt = &long }, .{ .prompt = &p1, .sampling = sampled } };
    const whole = try run(&cases, .wrapped, false);
    defer freeOut(whole);
    var target: fake.Fake = .{ .gpa = gpa, .prefill_chunks = 3 };
    defer target.deinit();
    var head: FakeDrafter = .{ .facts_ = .{ .depth = 6, .step_ms = 0.5 } };
    defer head.deinit();
    var hd = head.drafter();
    var vt = hd.vtable.*;
    fake_open, vt.open, lane_target, opened_on_lane = .{ vt.open, countedOpen, &target, 0 };
    hd.vtable = &vt;
    var wrapped = try Drafted.init(gpa, target.stepped(), hd);
    defer wrapped.deinit();
    try std.testing.expect(wrapped.backend().vtable.prefill_step != null and wrapped.backend().vtable.reports_fill);
    var cfg = try Config.init(gpa, wrapped.facts(base()), 16, 15);
    defer cfg.deinit(gpa);
    var clock: fake.FixedClock = .{};
    var engine = Engine.init(gpa, &cfg, wrapped.backend(), clock.clock());
    defer engine.deinit();
    var streams: [cases.len]sm.Stream = undefined;
    var proposers: [cases.len]SuffixLookup = undefined;
    for (cases, &streams, &proposers) |c, *s, *p| {
        p.* = try SuffixLookup.init(gpa, .{ .min_match = 4 });
        s.* = try sm.Stream.init(gpa, .{ .id = "s", .prompt = c.prompt, .max_new = c.max_new, .eos = &.{96}, .sampling = c.sampling, .proposer = p.proposer() });
    }
    defer for (&streams, &proposers) |*s, *p| {
        s.deinit(gpa);
        p.deinit();
    };
    for (&streams) |*s| {
        var steps: usize = 0;
        while (!try engine.fillStream(s, steps == 0)) steps += 1;
        try std.testing.expectEqual(@as(usize, 2), steps); // three steps: two not done, then the open
    }
    try std.testing.expectEqual(@as(u32, 2), head.opens);
    // each opened after the target's first step: its lane (a pool lane's run, which the drafter borrows) exists
    try std.testing.expectEqual(@as(u32, 2), opened_on_lane);
    while (engine.activeCount() > 0) try engine.step();
    for (whole.tokens, &streams) |want, *s| try std.testing.expectEqualSlices(u32, want, s.emitted());
}

test "whole image prefill streams each chunk's taps to the drafter" {
    const ImagePrefill = struct {
        const chunk_rows = 4;

        fn wholeStep(ptr: *anyopaque, s: *sm.Stream, _: u32) anyerror!bool {
            const target: *fake.Fake = @ptrCast(@alignCast(ptr));
            try target.backend().prefill(s);
            return true;
        }

        fn features(ptr: *anyopaque, s: *sm.Stream, taps: []const u32, start: u64, count: u32) anyerror!be.Features {
            if (count > chunk_rows) return error.RowsNotHeld;
            const target: *fake.Fake = @ptrCast(@alignCast(ptr));
            return target.backend().features(s, taps, start, count);
        }

        fn streamed(ptr: *anyopaque, s: *sm.Stream, taps: []const u32, sink: be.FeatureSink) anyerror!void {
            _ = try wholeStep(ptr, s, 0);
            var at: u32 = 0;
            while (at < s.prompt_len) {
                const count = @min(chunk_rows, s.prompt_len - at);
                try sink.take(sink.ptr, s, try features(ptr, s, taps, at, count), at);
                at += count;
            }
        }
    };
    var target: fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var backend = target.stepped();
    var table = backend.vtable.*;
    table.prefill_step = ImagePrefill.wholeStep;
    table.features = ImagePrefill.features;
    table.prefill_features = ImagePrefill.streamed;
    table.prefill_whole_images = true;
    backend.vtable = &table;
    var head: FakeDrafter = .{};
    defer head.deinit();
    var wrapped = try Drafted.init(gpa, backend, head.drafter());
    defer wrapped.deinit();
    const drafted = wrapped.backend();
    const images: []const sm.Image = &.{.{ .pixels = &.{0}, .gh = 1, .gw = 1, .at = 4, .tokens = 1 }};
    var s = try sm.Stream.init(gpa, .{ .id = "image", .prompt = &long, .images = images, .max_new = 8 });
    defer s.deinit(gpa);
    defer drafted.release(&s);
    try std.testing.expect(try drafted.vtable.prefill_step.?(drafted.ptr, &s, ImagePrefill.chunk_rows));
    try std.testing.expectEqual(@as(u32, 1), head.opens);
    try std.testing.expectEqual(@as(u64, long.len - 1), head.rows);
    try std.testing.expect(head.absorbs > 1);
}

const Stop = struct {
    flag: bool = false,
    fn check(ptr: *anyopaque) bool {
        const x: *Stop = @ptrCast(@alignCast(ptr));
        return x.flag;
    }
};

/// A restored prompt of `restored` rows stepped through the wrapper; with `cancel`, cancelled after its second step.
fn restoredSteps(restored: u32, cancel: bool) !void {
    var target: fake.Fake = .{ .gpa = gpa, .prefill_chunks = 4 };
    defer target.deinit();
    var head: FakeDrafter = .{ .facts_ = .{ .depth = 6, .step_ms = 0.5 } };
    defer head.deinit();
    var wrapped = try Drafted.init(gpa, target.stepped(), head.drafter());
    defer wrapped.deinit();
    var cfg = try Config.init(gpa, wrapped.facts(base()), 16, 15);
    defer cfg.deinit(gpa);
    var clock: fake.FixedClock = .{};
    var engine = Engine.init(gpa, &cfg, wrapped.backend(), clock.clock());
    defer engine.deinit();
    var early = try sm.Stream.init(gpa, .{ .id = "early", .prompt = long[0..restored], .max_new = 1, .eos = &.{96} });
    defer early.deinit(gpa);
    try target.backend().prefill(&early);
    const saved = try target.save(&early, restored);
    defer target.drop(saved);
    target.backend().release(&early);
    var stop: Stop = .{};
    var p = try SuffixLookup.init(gpa, .{ .min_match = 4 });
    defer p.deinit();
    var s = try sm.Stream.init(gpa, .{ .id = "s", .prompt = &long, .max_new = 8, .eos = &.{96}, .proposer = p.proposer(), .reuse = .{ .saved = saved, .at = restored }, .cancel_check = .{ .ptr = &stop, .check = Stop.check } });
    defer s.deinit(gpa);
    var steps: usize = 0;
    while (true) : (steps += 1) {
        if (cancel and steps == 2) {
            stop.flag = true;
            try std.testing.expectError(error.Cancelled, engine.fillStream(&s, false));
            return;
        }
        if (try engine.fillStream(&s, steps == 0)) break;
    }
    try std.testing.expectEqual(@as(usize, 3), steps);
    while (engine.activeCount() > 0) try engine.step();
}

test "a restored prompt stepped through the wrapper: partial and whole restores finish, a cancel after step 2 ends cleanly" {
    try restoredSteps(8, false);
    try restoredSteps(long.len, false);
    try restoredSteps(8, true);
    try restoredSteps(long.len, true);
}

test "a drafted backend forwards optional prompt cancellation and its failure before release" {
    const Cancel = struct {
        calls: usize = 0,
        fn call(ptr: *anyopaque, _: *sm.Stream) !void {
            const target: *fake.Fake = @ptrCast(@alignCast(ptr));
            const x: *@This() = @ptrCast(@alignCast(target.prefill_hook_ctx.?));
            x.calls += 1;
            return error.PeerFailed;
        }
    };
    for ([_]bool{ false, true }) |stepped| for ([_]bool{ false, true }) |enabled| {
        var target: fake.Fake = .{ .gpa = gpa };
        defer target.deinit();
        var cancel: Cancel = .{};
        target.prefill_hook_ctx = &cancel;
        var table = (if (stepped) target.stepped() else target.backend()).vtable.*;
        table.cancel_prefill = if (enabled) Cancel.call else null;
        var head: FakeDrafter = .{};
        defer head.deinit();
        var wrapped = try Drafted.init(gpa, .{ .ptr = &target, .vtable = &table }, head.drafter());
        defer wrapped.deinit();
        const backend = wrapped.backend();
        try std.testing.expectEqual(enabled, backend.vtable.cancel_prefill != null);
        var s = try sm.Stream.init(gpa, .{ .id = "cancel", .prompt = &p1, .max_new = 8 });
        defer s.deinit(gpa);
        if (enabled) try std.testing.expectError(error.PeerFailed, backend.vtable.cancel_prefill.?(backend.ptr, &s));
        try std.testing.expectEqual(@as(usize, @intFromBool(enabled)), cancel.calls);
        try std.testing.expectEqual(@as(usize, 0), target.lanes.count());
        try std.testing.expectEqual(@as(u32, 0), head.releases);
    };
}

test "a stepping target's prompt-cache marks fire after the drafter opens and absorbs the chunk" {
    var target: fake.Fake = .{ .gpa = gpa, .prefill_chunks = 3 };
    defer target.deinit();
    var head: FakeDrafter = .{ .facts_ = .{ .depth = 6, .step_ms = 0.5 } };
    defer head.deinit();
    var hd = head.drafter();
    hd.marks_after_absorb = true;
    var wrapped = try Drafted.init(gpa, target.stepped(), hd);
    defer wrapped.deinit();
    const b = wrapped.backend();

    // Fake steps in 3 chunks over `long`: step boundaries are len/3, 2*len/3, len.
    const m0: u32 = @intCast(long.len / 3);
    const m1: u32 = @intCast(long.len * 2 / 3);
    const m2: u32 = @intCast(long.len);
    const marks = [_]u32{ m0, m1, m2 };
    const Hook = struct {
        head: *const FakeDrafter,
        seen: [3]u32 = @splat(0),
        drafter_lens: [3]usize = @splat(0),
        count: usize = 0,
        fn at(ptr: *anyopaque, s: *sm.Stream, pos: u32) void {
            const h: *@This() = @ptrCast(@alignCast(ptr));
            const lane = h.head.lanes.getPtr(s) orelse unreachable;
            h.seen[h.count] = pos;
            h.drafter_lens[h.count] = lane.history.items.len;
            h.count += 1;
        }
    };
    var hook: Hook = .{ .head = &head };
    var s = try sm.Stream.init(gpa, .{
        .id = "marked",
        .prompt = &long,
        .max_new = 8,
        .eos = &.{96},
        .reuse = .{ .marks = &marks, .hook = .{ .ptr = &hook, .at = Hook.at } },
    });
    defer s.deinit(gpa);
    defer b.release(&s);

    var steps: usize = 0;
    while (true) {
        steps += 1;
        const done = try b.vtable.prefill_step.?(b.ptr, &s, 0);
        // Hook must always be restored after each step.
        try std.testing.expectEqual(@as(?*anyopaque, &hook), if (s.reuse.hook) |hk| hk.ptr else null);
        if (done) break;
    }
    try std.testing.expectEqual(@as(usize, 3), steps);
    try std.testing.expectEqual(@as(usize, 3), hook.count);
    try std.testing.expectEqualSlices(u32, &marks, &hook.seen);
    // Intermediate marks see full absorb; prompt-end mark sees prompt_len - 1 (last row stays for first-token tap).
    try std.testing.expectEqualSlices(usize, &.{ m0, m1, long.len - 1 }, &hook.drafter_lens);
}

// A restore that opened `preopened`'s drafter lane first (inkling2's restoreSnap): its one open finds the lane.
var preopened: ?*sm.Stream = null;
var preopened_absorb: *const fn (*anyopaque, []const @import("drafter.zig").Absorb) anyerror!void = undefined;
var prompt_spans: [8][2]u64 = undefined; // prompt absorbs as [start, end)
var prompt_span_n: usize = 0;
fn preopenedOpen(ptr: *anyopaque, s: *sm.Stream) anyerror!void {
    if (preopened == s) {
        preopened = null;
        return;
    }
    return fake_open(ptr, s); // a second open of the same stream is FakeDrafter's OpenedTwice
}
fn spannedAbsorb(ptr: *anyopaque, items: []const @import("drafter.zig").Absorb) anyerror!void {
    for (items) |it| if (it.prompt) {
        prompt_spans[prompt_span_n] = .{ it.start, it.start + it.features.rows };
        prompt_span_n += 1;
    };
    return preopened_absorb(ptr, items);
}

/// A mark's hook that saves the target where it stands (it must be at the mark) and counts the drafter's rows.
const SaveAt = struct {
    target: *fake.Fake,
    head: *const FakeDrafter,
    seen: [2]u32 = @splat(0),
    drafter_lens: [2]usize = @splat(0),
    count: usize = 0,
    err: ?anyerror = null,
    fn at(ptr: *anyopaque, s: *sm.Stream, pos: u32) void {
        const h: *@This() = @ptrCast(@alignCast(ptr));
        h.seen[h.count] = pos;
        h.drafter_lens[h.count] = if (h.head.lanes.getPtr(s)) |l| l.history.items.len else 0;
        h.count += 1;
        const kept = h.target.save(s, pos) catch |err| {
            h.err = err;
            return;
        };
        h.target.drop(kept);
    }
};

test "a short cache split after a restored, pre-opened drafter lane fires every mark and keeps both spans for token one" {
    const prompt = long[0..8];
    var target: fake.Fake = .{ .gpa = gpa, .prefill_chunks = prompt.len }; // a row a step
    defer target.deinit();
    var head: FakeDrafter = .{ .facts_ = .{ .depth = 6, .step_ms = 0.5 } };
    defer head.deinit();
    var hd = head.drafter();
    hd.marks_after_absorb = true;
    var vt = hd.vtable.*;
    fake_open, preopened_absorb, prompt_span_n = .{ vt.open, vt.absorb, 0 };
    vt.open, vt.absorb = .{ preopenedOpen, spannedAbsorb };
    hd.vtable = &vt;
    var wrapped = try Drafted.init(gpa, target.stepped(), hd);
    defer wrapped.deinit();
    wrapped.defer_prompt_rows = 4; // rows 4.. fit the retained window: cuts there keep their predecessor
    var cfg = try Config.init(gpa, wrapped.facts(base()), 16, 15);
    defer cfg.deinit(gpa);
    var clock: fake.FixedClock = .{};
    var engine = Engine.init(gpa, &cfg, wrapped.backend(), clock.clock());
    defer engine.deinit();

    const restored = 1;
    var early = try sm.Stream.init(gpa, .{ .id = "early", .prompt = prompt[0..restored], .max_new = 1, .eos = &.{96} });
    defer early.deinit(gpa);
    try target.backend().prefill(&early);
    const saved = try target.save(&early, restored);
    defer target.drop(saved);
    target.backend().release(&early);

    var hook: SaveAt = .{ .target = &target, .head = &head };
    // 5: a further cut retains [4, 5); 7: the penultimate frontier sets the split at 6 over the span from 5
    const marks = [_]u32{ 5, 7 };
    var p = try SuffixLookup.init(gpa, .{ .min_match = 4 });
    defer p.deinit();
    var s = try sm.Stream.init(gpa, .{ .id = "split", .prompt = prompt, .max_new = 8, .eos = &.{96}, .proposer = p.proposer(), .reuse = .{ .saved = saved, .at = restored, .marks = &marks, .hook = .{ .ptr = &hook, .at = SaveAt.at } } });
    defer s.deinit(gpa);
    s.cached = restored; // the host's restore: the pass starts at the kept state
    try head.lanes.put(gpa, &s, .{});
    try head.lanes.getPtr(&s).?.history.appendSlice(gpa, prompt[0..restored]);
    preopened = &s;

    const spans_after = [_]usize{ 0, 1, 2, 3, 3, 4, 4 }; // after each step but the last
    var steps: usize = 0;
    while (!try engine.fillStream(&s, steps == 0)) : (steps += 1) {
        try std.testing.expectEqual(@as(?*anyopaque, &hook), if (s.reuse.hook) |hk| hk.ptr else null);
        try std.testing.expectEqual(spans_after[steps], prompt_span_n);
    }
    try std.testing.expectEqual(spans_after.len, steps);
    try std.testing.expectEqual(@as(?*sm.Stream, null), preopened); // its one open found the restored lane
    try std.testing.expectEqual(@as(u32, 0), head.opens);
    // Each mark fires with the target still there and the drafter holding all but the retained spans.
    try std.testing.expectEqual(@as(?anyerror, null), hook.err);
    try std.testing.expectEqualSlices(u32, &marks, &hook.seen);
    try std.testing.expectEqualSlices(usize, &.{ 4, 5 }, &hook.drafter_lens);
    while (engine.activeCount() > 0) try engine.step();
    // Token one reads both retained spans with the original step boundaries, then the last row it follows.
    const want = [_][2]u64{ .{ 1, 2 }, .{ 2, 3 }, .{ 3, 4 }, .{ 4, 5 }, .{ 5, 6 }, .{ 6, 7 }, .{ 7, 8 } };
    try std.testing.expectEqualSlices([2]u64, &want, prompt_spans[0..prompt_span_n]);
}

/// A target that keeps a step's mark until its next step starts (Gemma 4's and MiniMax-M3's `prefill_steps`).
const LaterMarks = struct {
    var mark: ?u32 = null;
    var inner: *const fn (*anyopaque, *sm.Stream, u32) anyerror!bool = undefined;
    fn step(ptr: *anyopaque, s: *sm.Stream, max_rows: u32) anyerror!bool {
        if (mark) |m| if (s.reuse.hook) |k| k.at(k.ptr, s, m); // the target has not moved past m yet
        mark = null;
        const outer = s.reuse.hook;
        s.reuse.hook = .{ .ptr = ptr, .at = keep };
        defer s.reuse.hook = outer;
        return inner(ptr, s, max_rows);
    }
    fn keep(_: *anyopaque, _: *sm.Stream, pos: u32) void {
        mark = pos;
    }
};

test "a drafter that saves no absorbed rows gets each mark when its target gives it, a preceding mark included" {
    var target: fake.Fake = .{ .gpa = gpa, .prefill_chunks = 4 }; // steps end at 5, 10, 15, 20
    defer target.deinit();
    var backend = target.stepped();
    var table = backend.vtable.*;
    LaterMarks.inner, LaterMarks.mark, table.prefill_step = .{ table.prefill_step.?, null, LaterMarks.step };
    backend.vtable = &table;
    var head: FakeDrafter = .{ .facts_ = .{ .depth = 6, .step_ms = 0.5 } };
    defer head.deinit();
    var wrapped = try Drafted.init(gpa, backend, head.drafter());
    defer wrapped.deinit();
    const b = wrapped.backend();
    var hook: SaveAt = .{ .target = &target, .head = &head };
    const marks = [_]u32{ 5, 10 };
    var s = try sm.Stream.init(gpa, .{ .id = "later", .prompt = &long, .max_new = 8, .eos = &.{96}, .reuse = .{ .marks = &marks, .hook = .{ .ptr = &hook, .at = SaveAt.at } } });
    defer s.deinit(gpa);
    defer b.release(&s);
    while (!try b.vtable.prefill_step.?(b.ptr, &s, 0)) {}
    // Fired at the next step's start, at 5 and 10 before that step advanced: each save finds the target there.
    try std.testing.expectEqual(@as(?anyerror, null), hook.err);
    try std.testing.expectEqualSlices(u32, &marks, &hook.seen);
    try std.testing.expectEqualSlices(usize, &.{ 5, 10 }, &hook.drafter_lens);
}
