//! Drafted.adopt: a stream another driver decoded joins the drafter's streams, and its next draft absorbs and holds.
const std = @import("std");
const be = @import("backend.zig");
const dr = @import("drafter.zig");
const Stream = @import("stream.zig").Stream;
const Drafted = @import("drafted.zig").Drafted;

const gpa = std.testing.allocator;

/// A target with features on every row, and a drafter that counts opens, absorbs (and what they offered) and holds.
const Fake = struct {
    opens: u32 = 0,
    absorbs: u32 = 0,
    offered: u32 = 0,
    holds: u32 = 0,
    reach: u32 = 0, // Facts.prompt_reach (0: unbounded)
    warm_last: bool = false,
    lazy_rows: u32 = 0,
    fail_features: bool = false,
    rows: [16]u32 = @splat(1),

    fn cast(ptr: *anyopaque) *Fake {
        return @ptrCast(@alignCast(ptr));
    }
    fn features(ptr: *anyopaque, _: *Stream, _: []const u32, _: u64, count: u32) anyerror!be.Features {
        if (cast(ptr).fail_features) return error.TapsNotHeld;
        return .{ .buffer = @intFromPtr(&cast(ptr).rows), .rows = count, .row_bytes = 4, .space = .host, .dtype = .u32 };
    }
    fn open(ptr: *anyopaque, _: *Stream) anyerror!void {
        cast(ptr).opens += 1;
    }
    fn absorb(ptr: *anyopaque, items: []const dr.Absorb) anyerror!void {
        const f = cast(ptr);
        f.absorbs += 1;
        for (items) |it| f.offered += it.offered;
    }
    fn hold(ptr: *anyopaque, items: []const dr.Hold) anyerror!void {
        cast(ptr).holds += @intCast(items.len);
    }
    fn held(_: *anyopaque, _: []const *Stream, _: []const []u32) anyerror!void {}
    fn none(_: *anyopaque) []const u32 {
        return &.{};
    }
    fn facts(ptr: *anyopaque) dr.Facts {
        const f = cast(ptr);
        return .{ .depth = 3, .step_ms = 0, .prior = &.{}, .stream_bytes = 0, .prompt_reach = f.reach, .lazy_rows = f.lazy_rows, .prefill_warm_last_row = f.warm_last };
    }
    fn prefillFeatures(ptr: *anyopaque, s: *Stream, _: []const u32, sink: be.FeatureSink) anyerror!void {
        const f = cast(ptr);
        const rows: be.Features = .{ .buffer = @intFromPtr(&f.rows), .rows = @intCast(s.prompt().len), .row_bytes = 4, .space = .host, .dtype = .u32 };
        try sink.take(sink.ptr, s, rows, 0);
    }
    fn unused(_: *anyopaque, _: *Stream) anyerror!void {
        return error.Unused;
    }
    fn release(_: *anyopaque, _: *Stream) void {}
    fn first(_: *anyopaque, _: *Stream, _: u64) anyerror!u64 {
        return error.Unused;
    }
    fn queue(_: *anyopaque, _: *Stream, _: be.Feed, _: u64) anyerror!u64 {
        return error.Unused;
    }
    fn read(_: *anyopaque, _: u64) anyerror!u32 {
        return error.Unused;
    }
    fn verify(_: *anyopaque, _: []const be.Window, _: []be.Verified) anyerror!void {}
    fn keep(_: *anyopaque, _: []const be.Window, _: []const []const u32) anyerror!void {}
    fn draft(_: *anyopaque, _: []const be.DraftRequest) anyerror!void {}
};

/// The next round's request for `s`: two kept rows after `start`, three drafts.
fn kept(s: *Stream, start: u64) be.DraftRequest {
    return .{ .stream = s, .follow = &.{ 3, 4 }, .rows = &.{ 0, 1 }, .start = start, .position = start + 3, .depth = 3 };
}

test "Drafted.adopt opens a missing stream, resets a present one, and the next draft absorbs and holds" {
    var f: Fake = .{};
    const target: be.Backend = .{ .ptr = &f, .vtable = &.{ .prefill = Fake.unused, .features = Fake.features, .first = Fake.first, .queue = Fake.queue, .read = Fake.read, .verify = Fake.verify, .keep = Fake.keep, .draft = Fake.draft, .release = Fake.release } };
    const drafter: dr.Drafter = .{ .ptr = &f, .vtable = &.{ .taps = Fake.none, .facts = Fake.facts, .open = Fake.open, .absorb = Fake.absorb, .hold = Fake.hold, .held = Fake.held, .release = Fake.release } };
    var x = try Drafted.init(gpa, target, drafter);
    defer x.deinit();
    const b = x.backend();
    const prompt = [_]u32{ 5, 6, 7, 8, 9, 10, 11, 12 };
    var s = try Stream.init(gpa, .{ .id = "s", .prompt = &prompt, .max_new = 8 });
    defer s.deinit(gpa);
    try x.adopt(&s); // missing: the drafter opens it
    try std.testing.expectEqual(@as(u32, 1), f.opens);
    try b.vtable.draft(b.ptr, &.{kept(&s, 8)});
    try std.testing.expectEqual(@as(u32, 1), f.absorbs);
    try std.testing.expectEqual(@as(u32, 1), f.holds);
    // present, with a past round's state left: adopt resets it without a second open
    x.lanes.getPtr(&s).?.* = .{ .filler = 2, .tree_first = 7, .offered = 5, .stepped = 3 };
    try x.adopt(&s);
    try std.testing.expectEqual(@as(u32, 1), f.opens);
    try std.testing.expectEqualDeep(x.lanes.get(&s).?, @TypeOf(x.lanes.get(&s).?){ .rows = true });
    try b.vtable.draft(b.ptr, &.{kept(&s, 10)});
    try std.testing.expectEqual(@as(u32, 2), f.absorbs);
    try std.testing.expectEqual(@as(u32, 0), f.offered);
    try std.testing.expectEqual(@as(u32, 2), f.holds);
    // a prompt restored whole has no row to absorb: adopted, the drafter still holds instead of fillers
    var w = try Stream.init(gpa, .{ .id = "w", .prompt = &prompt, .max_new = 8 });
    defer w.deinit(gpa);
    w.cached = prompt.len;
    try x.adopt(&w);
    try b.vtable.draft(b.ptr, &.{.{ .stream = &w, .follow = &.{}, .first = .{ .value = 9 }, .rows = null, .start = 8, .position = 9, .depth = 3 }});
    try std.testing.expectEqual(@as(u32, 2), f.opens);
    try std.testing.expectEqual(@as(u32, 2), f.absorbs);
    try std.testing.expectEqual(@as(u32, 3), f.holds);
    try std.testing.expectEqual(@as(u32, 0), x.lanes.get(&w).?.filler);
}

test "a fresh_only drafter: a restored stream reads its first token, absorbs nothing, holds nothing; a fresh one holds" {
    var f: Fake = .{};
    const target: be.Backend = .{ .ptr = &f, .vtable = &.{ .prefill = Fake.unused, .features = Fake.features, .first = Fake.first, .queue = Fake.queue, .read = Fake.read, .verify = Fake.verify, .keep = Fake.keep, .draft = Fake.draft, .release = Fake.release } };
    const drafter: dr.Drafter = .{ .fresh_only = true, .ptr = &f, .vtable = &.{ .taps = Fake.none, .facts = Fake.facts, .open = Fake.open, .absorb = Fake.absorb, .hold = Fake.hold, .held = Fake.held, .release = Fake.release } };
    var x = try Drafted.init(gpa, target, drafter);
    defer x.deinit();
    const b = x.backend();
    const prompt = [_]u32{ 5, 6, 7, 8, 9, 10, 11, 12 };
    var w = try Stream.init(gpa, .{ .id = "w", .prompt = &prompt, .max_new = 8 });
    defer w.deinit(gpa);
    w.cached = prompt.len;
    try x.adopt(&w);
    try b.vtable.draft(b.ptr, &.{.{ .stream = &w, .follow = &.{}, .first = .{ .value = 9 }, .rows = null, .start = 8, .position = 9, .depth = 3 }});
    try std.testing.expectEqual(@as(u32, 9), x.firsts.items[0]);
    try b.vtable.draft(b.ptr, &.{kept(&w, 8)});
    try std.testing.expectEqual(@as(u32, 0), f.absorbs + f.holds);
    try std.testing.expectEqual(@as(u32, 3), x.lanes.get(&w).?.filler);
    var s = try Stream.init(gpa, .{ .id = "s", .prompt = &prompt, .max_new = 8 });
    defer s.deinit(gpa);
    try x.adopt(&s);
    try b.vtable.draft(b.ptr, &.{kept(&s, 8)});
    try std.testing.expectEqual(@as(u32, 1), f.absorbs);
    try std.testing.expectEqual(@as(u32, 1), f.holds);
}

test "a fresh_only drafter with a reach: a restore before it, or one inside it the pass rebuilt, drafts; else fillers" {
    var f: Fake = .{ .reach = 8 };
    const target: be.Backend = .{ .ptr = &f, .vtable = &.{ .prefill = Fake.unused, .features = Fake.features, .first = Fake.first, .queue = Fake.queue, .read = Fake.read, .verify = Fake.verify, .keep = Fake.keep, .draft = Fake.draft, .release = Fake.release } };
    const drafter: dr.Drafter = .{ .fresh_only = true, .ptr = &f, .vtable = &.{ .taps = Fake.none, .facts = Fake.facts, .open = Fake.open, .absorb = Fake.absorb, .hold = Fake.hold, .held = Fake.held, .release = Fake.release } };
    var x = try Drafted.init(gpa, target, drafter);
    defer x.deinit();
    const b = x.backend();
    var prompt: [16]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast(5 + i);
    const rebuilt = [_]?u32{ null, null, 0, 7 };
    for ([_]u32{ 7, 8, 8, 8 }, rebuilt, [_]u32{ 1, 0, 1, 1 }) |cached, from, holds| { // row 15 reads back to row 7
        f.holds = 0;
        var s = try Stream.init(gpa, .{ .id = "s", .prompt = &prompt, .max_new = 8 });
        defer s.deinit(gpa);
        s.cached = cached;
        s.rebuilt = from;
        try x.adopt(&s);
        try b.vtable.draft(b.ptr, &.{kept(&s, 16)});
        try std.testing.expectEqual(holds, f.holds);
        try std.testing.expectEqual(if (holds == 0) @as(u32, 3) else 0, x.lanes.get(&s).?.filler);
        b.vtable.release(b.ptr, &s);
    }
}

test "max_new == 1 reads the first token without absorbing prompt rows or reading missing taps" {
    const prompt = [_]u32{ 5, 6, 7, 8, 9, 10, 11, 12 };
    for ([_]bool{ true, false }) |warm_last| for ([_]u32{ 0, 4 }) |lazy_rows| {
        var f: Fake = .{ .warm_last = warm_last, .lazy_rows = lazy_rows, .fail_features = true };
        const target: be.Backend = .{ .ptr = &f, .vtable = &.{ .prefill = Fake.unused, .prefill_features = Fake.prefillFeatures, .features = Fake.features, .first = Fake.first, .queue = Fake.queue, .read = Fake.read, .verify = Fake.verify, .keep = Fake.keep, .draft = Fake.draft, .release = Fake.release } };
        const drafter: dr.Drafter = .{ .ptr = &f, .vtable = &.{ .taps = Fake.none, .facts = Fake.facts, .open = Fake.open, .absorb = Fake.absorb, .hold = Fake.hold, .held = Fake.held, .release = Fake.release } };
        var x = try Drafted.init(gpa, target, drafter);
        defer x.deinit();
        const b = x.backend();
        var s = try Stream.init(gpa, .{ .id = "one", .prompt = &prompt, .max_new = 1 });
        defer s.deinit(gpa);
        try b.prefill(&s);
        try b.vtable.draft(b.ptr, &.{.{ .stream = &s, .follow = &.{}, .first = .{ .value = 42 }, .rows = null, .start = prompt.len, .position = prompt.len + 1, .depth = 0 }});
        try std.testing.expectEqual(@as(u32, 42), x.firsts.items[0]);
        try std.testing.expectEqual(@as(u32, 0), f.absorbs);
        try std.testing.expectEqual(@as(u32, 0), f.holds);
        try std.testing.expectEqual(@as(u32, 0), x.lanes.get(&s).?.owed_n);
        b.vtable.release(b.ptr, &s);
    };
}

test "a restored stream's first round reads its last prompt row from rebuilt rows only when its restore rewrote the taps" {
    var prompt: [16]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast(5 + i);
    // rebuilt 0: the pass re-ran the kept rows, as another family's rebuild marks; cached 16: the whole prompt restored
    for ([_]u32{ 0, 4 }) |lazy_rows| for ([_]bool{ false, true }) |rewrote| for ([_]u32{ 8, 16 }) |cached| {
        var f: Fake = .{ .lazy_rows = lazy_rows };
        const target: be.Backend = .{ .ptr = &f, .vtable = &.{ .prefill = Fake.unused, .features = Fake.features, .first = Fake.first, .queue = Fake.queue, .read = Fake.read, .verify = Fake.verify, .keep = Fake.keep, .draft = Fake.draft, .release = Fake.release } };
        const drafter: dr.Drafter = .{ .ptr = &f, .vtable = &.{ .taps = Fake.none, .facts = Fake.facts, .open = Fake.open, .absorb = Fake.absorb, .hold = Fake.hold, .held = Fake.held, .release = Fake.release } };
        var x = try Drafted.init(gpa, target, drafter);
        defer x.deinit();
        const b = x.backend();
        var s = try Stream.init(gpa, .{ .id = "s", .prompt = &prompt, .max_new = 8 });
        defer s.deinit(gpa);
        s.cached = cached;
        s.rebuilt = 0;
        s.rebuilt_absorbs = rewrote;
        try x.adopt(&s);
        try b.vtable.draft(b.ptr, &.{.{ .stream = &s, .follow = &.{}, .first = .{ .value = 42 }, .rows = null, .start = prompt.len, .position = prompt.len + 1, .depth = 0 }});
        const reads = cached < prompt.len or rewrote; // left off, the row is read exactly where `cached` had it read
        const lane = x.lanes.get(&s).?;
        try std.testing.expectEqual(@as(u32, if (reads and lazy_rows > 0) 1 else 0), lane.owed_n);
        try std.testing.expectEqual(@as(u32, if (reads and lazy_rows == 0) 1 else 0), f.absorbs);
        b.vtable.release(b.ptr, &s);
    };
}
