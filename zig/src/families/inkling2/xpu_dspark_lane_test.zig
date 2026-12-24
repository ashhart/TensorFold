//! The DSpark lane drafter over a fake backend and engine: absorbs skip held rows, holds need rows, fillers, chances.
const std = @import("std");
const lanes = @import("lanes");
const dsr = @import("xpu_dspark_run.zig");
const lane = @import("xpu_dspark_lane.zig");
const t = std.testing;

const Fake = struct {
    pub const State = struct {
        pub const max_slots = 8;
        end: [8]u32 = @splat(0),
        cap: u32 = 100,
        pub fn window(_: *const State, slot: u32, _: u32) u64 {
            return (1 << 40) + @as(u64, slot) * (1 << 20);
        }
    };
    g: struct {
        hidden: u32 = 2304,
        tap_ids: [16]u32 = .{ 5, 23, 41, 48, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 },
        tap_count: u32 = 4,
        pub fn slotBytes(_: @This(), _: u32) u64 {
            return 99;
        }
    } = .{},
    st: State = .{},
    absorbed: [8]struct { slot: u32, p0: u32, n: u32, taps: u64 } = undefined,
    n_absorbed: usize = 0,
    drafts: usize = 0,

    pub fn absorb(e: *Fake, slot: u32, p0: u32, n: u32, taps: dsr.Ptr, _: u32) !void {
        e.absorbed[e.n_absorbed] = .{ .slot = slot, .p0 = p0, .n = n, .taps = @intFromPtr(taps) };
        e.n_absorbed += 1;
        e.st.end[slot] = p0 + n;
    }

    pub fn draft(e: *Fake, _: u32, pos: u32, anchor: u32, depth: u32, out: *dsr.Drafts) !void {
        e.drafts += 1;
        out.n = 0;
        if (pos + 8 > e.st.cap) return;
        out.n = @min(depth, 7);
        for (0..out.n) |k| {
            out.tokens[k] = anchor + @as(u32, @intCast(k)) + 1;
            out.chances[k] = 1.0 / @as(f64, @floatFromInt(k + 1));
        }
    }
};

const Bk = struct {
    s: ?*const lanes.Stream = null,
    pub fn slotOfStream(b: *const Bk, s: *const lanes.Stream) ?u32 {
        return if (b.s == s) 3 else null;
    }
};

const row_bytes = 4 * 2304 * 2;

test "dspark lane: rows the drafter holds are skipped, new ones absorbed from the window row they sit at" {
    var bk: Bk = .{};
    var e: Fake = .{};
    var l = lane.Lane(Bk, Fake).init(&bk, &e);
    const d = l.drafter();
    var s = try lanes.Stream.init(t.allocator, .{ .id = "a", .prompt = &.{ 1, 2, 3 }, .max_new = 4 });
    defer s.deinit(t.allocator);
    try t.expectError(error.DraftStreamUnknown, d.open(&s));
    bk.s = &s;
    try d.open(&s);
    try t.expectError(error.DraftStreamOpen, d.open(&s));
    const w = e.st.window(3, 0);
    var f: lanes.backend.Features = .{ .buffer = w, .offset = 2 * row_bytes, .rows = 4, .row_bytes = row_bytes, .space = .device, .dtype = .bf16 };
    try d.absorb(&.{.{ .stream = &s, .features = f, .start = 10, .follow = &.{} }});
    try t.expectEqual(@as(usize, 1), e.n_absorbed);
    try t.expectEqual(@as(u32, 10), e.absorbed[0].p0);
    try t.expectEqual(w + 2 * 2304 * 2, e.absorbed[0].taps);
    // the same rows again, and a prefix of them: nothing; an overlap: only the new tail, from its own row
    try d.absorb(&.{.{ .stream = &s, .features = f, .start = 10, .follow = &.{} }});
    f.rows = 8;
    f.offset = 0;
    try d.absorb(&.{.{ .stream = &s, .features = f, .start = 8, .follow = &.{} }});
    try t.expectEqual(@as(usize, 2), e.n_absorbed);
    try t.expectEqual(@as(u32, 14), e.absorbed[1].p0);
    try t.expectEqual(@as(u32, 2), e.absorbed[1].n);
    try t.expectEqual(w + 6 * 2304 * 2, e.absorbed[1].taps);
    f.buffer = w + 1;
    try t.expectError(error.DraftFeaturesUnsupported, d.absorb(&.{.{ .stream = &s, .features = f, .start = 20, .follow = &.{} }}));
    f.buffer = w;
    f.row_bytes = 4;
    try t.expectError(error.DraftFeaturesUnsupported, d.absorb(&.{.{ .stream = &s, .features = f, .start = 20, .follow = &.{} }}));
}

test "dspark lane: a hold needs the rows up to its anchor, gives its depth, fills past the context, and reports chances" {
    var bk: Bk = .{};
    var e: Fake = .{};
    var l = lane.Lane(Bk, Fake).init(&bk, &e);
    const d = l.drafter();
    var s = try lanes.Stream.init(t.allocator, .{ .id = "a", .prompt = &.{ 1, 2, 3 }, .max_new = 4 });
    defer s.deinit(t.allocator);
    bk.s = &s;
    try d.open(&s);
    e.st.end[3] = 20;
    try t.expectError(error.DraftContextGap, d.hold(&.{.{ .stream = &s, .pending = 50, .position = 20, .depth = 7 }}));
    try t.expectError(error.DraftDepth, d.hold(&.{.{ .stream = &s, .pending = 50, .position = 21, .depth = 0 }}));
    try d.hold(&.{.{ .stream = &s, .pending = 50, .position = 21, .depth = 5 }});
    var out: [5]u32 = undefined;
    try d.held(&.{&s}, &.{&out});
    try t.expectEqualSlices(u32, &.{ 51, 52, 53, 54, 55 }, &out);
    var big: [6]u32 = undefined;
    try t.expectError(error.DraftHeldFewer, d.held(&.{&s}, &.{&big}));
    var ch: [3]f64 = undefined;
    try t.expect(try d.chances(&s, &ch));
    try t.expectEqual(@as(f64, 0.5), ch[1]);
    var ch6: [6]f64 = undefined;
    try t.expect(!(try d.chances(&s, &ch6)));
    // 95 + 8 passes the context of 100: the pending token fills, with no chance
    e.st.end[3] = 95;
    try d.hold(&.{.{ .stream = &s, .pending = 50, .position = 96, .depth = 3 }});
    var f3: [3]u32 = undefined;
    try d.held(&.{&s}, &.{&f3});
    try t.expectEqualSlices(u32, &.{ 50, 50, 50 }, &f3);
    try t.expect(try d.chances(&s, &ch));
    try t.expectEqual(@as(f64, 0), ch[0]);
    d.release(&s);
    try t.expectError(error.DraftStreamUnknown, d.held(&.{&s}, &.{&f3}));
    const facts = d.facts();
    try t.expectEqual(@as(u32, 7), facts.depth);
    try t.expect(facts.chances and facts.fixed_block);
    try t.expectEqual(@as(usize, 99), facts.stream_bytes);
    try t.expectEqualSlices(u32, &.{ 5, 23, 41, 48 }, d.taps());
}

// A target whose stepped prefill is cancelled on its second chunk, the backend freeing the stream's slot as it fails.
var step_calls: usize = 0;
var step_bk: *Bk = undefined;
var step_inner: *const fn (*anyopaque, *lanes.Stream, u32) anyerror!bool = undefined;

fn cancelOnSecond(ptr: *anyopaque, s: *lanes.Stream, max_rows: u32) anyerror!bool {
    step_calls += 1;
    if (step_calls == 2) {
        step_bk.s = null;
        return error.Cancelled;
    }
    return step_inner(ptr, s, max_rows);
}

fn windowRows(_: *anyopaque, _: *lanes.Stream, _: []const u32, _: u64, count: u32) anyerror!lanes.backend.Features {
    const w = (Fake.State{}).window(3, 0);
    return .{ .buffer = w, .rows = count, .row_bytes = row_bytes, .space = .device, .dtype = .bf16 };
}

test "dspark lane: a stepped drafted prefill cancelled on its second chunk frees the drafter slot for the next stream" {
    var bk: Bk = .{};
    step_bk = &bk;
    step_calls = 0;
    var e: Fake = .{};
    var l = lane.Lane(Bk, Fake).init(&bk, &e);
    var target: lanes.fake.Fake = .{ .gpa = t.allocator, .prefill_chunks = 3 };
    defer target.deinit();
    var backend = target.stepped();
    var table = backend.vtable.*;
    step_inner = table.prefill_step.?;
    table.prefill_step = cancelOnSecond;
    table.features = windowRows;
    backend.vtable = &table;
    var wrapped = try lanes.drafted.Drafted.init(t.allocator, backend, l.drafter());
    defer wrapped.deinit();
    const drafted = wrapped.backend();
    const prompt = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    var a = try lanes.Stream.init(t.allocator, .{ .id = "a", .prompt = &prompt, .max_new = 4 });
    defer a.deinit(t.allocator);
    bk.s = &a;
    try t.expect(!try drafted.vtable.prefill_step.?(drafted.ptr, &a, 0));
    try t.expectError(error.Cancelled, drafted.vtable.prefill_step.?(drafted.ptr, &a, 0));
    var b = try lanes.Stream.init(t.allocator, .{ .id = "b", .prompt = &prompt, .max_new = 4 });
    defer b.deinit(t.allocator);
    defer drafted.release(&b);
    bk.s = &b;
    while (!try drafted.vtable.prefill_step.?(drafted.ptr, &b, 0)) {}
    try t.expectEqual(&b, l.who_[3].?);
}
