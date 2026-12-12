//! Lazy absorb: depth-0 rows owed, absorbed before the next hold, leave the eager drafter's state (ring wrap, limits).
const std = @import("std");
const be = @import("backend.zig");
const dr = @import("drafter.zig");
const Stream = @import("stream.zig").Stream;
const Drafted = @import("drafted.zig").Drafted;
const FakeDrafter = @import("drafted_test.zig").FakeDrafter;

const gpa = std.testing.allocator;

/// A target holding each position's token as its tapped row, in a ring of `keep` positions, `view` rows a read.
const Ring = struct {
    const keep = 256;
    const view = 64;
    tokens: [1024]u32 = undefined,
    written: u64 = 0, // positions [written - keep, written) readable
    refused: u32 = 0,

    fn cast(ptr: *anyopaque) *Ring {
        return @ptrCast(@alignCast(ptr));
    }
    fn features(ptr: *anyopaque, _: *Stream, _: []const u32, start: u64, n: u32) anyerror!be.Features {
        const r = cast(ptr);
        if (n > view or start + n > r.written or start < r.written -| keep) {
            r.refused += 1;
            return error.RowsNotHeld;
        }
        return .{ .buffer = @intFromPtr(&r.tokens), .offset = start * 4, .rows = n, .row_bytes = 4, .space = .host, .dtype = .u32 };
    }
    fn prefill(_: *anyopaque, _: *Stream) anyerror!void {}
    fn first(_: *anyopaque, _: *Stream, _: u64) anyerror!u64 {
        return 0;
    }
    fn queue(_: *anyopaque, _: *Stream, _: be.Feed, _: u64) anyerror!u64 {
        return 0;
    }
    fn read(_: *anyopaque, _: u64) anyerror!u32 {
        return 0;
    }
    fn verify(_: *anyopaque, _: []const be.Window, _: []be.Verified) anyerror!void {}
    fn keepRows(_: *anyopaque, _: []const be.Window, _: []const []const u32) anyerror!void {}
    fn draft(_: *anyopaque, _: []const be.DraftRequest) anyerror!void {}
    fn release(_: *anyopaque, _: *Stream) void {}
    fn backend(r: *Ring) be.Backend {
        return .{ .ptr = r, .vtable = &.{ .prefill = prefill, .features = features, .first = first, .queue = queue, .read = read, .verify = verify, .keep = keepRows, .draft = draft, .release = release } };
    }
};

/// What one run leaves: the drafter's rows by position, its held drafts at every hold, its absorb calls.
const Run = struct { history: [1024]u32 = undefined, len: usize = 0, held: [128][3]u32 = undefined, holds: usize = 0, absorbs: u32 = 0, refused: u32 = 0 };

/// Rounds of 1-3 kept rows from position 8 to past 600: `holds_every`-th round holds 3 drafts, the rest depth 0.
fn run(lazy: u32, holds_every: usize) !Run {
    var ring: Ring = .{};
    for (&ring.tokens, 0..) |*t, p| t.* = @intCast((p * 7 + 3) % 97);
    var fd: FakeDrafter = .{};
    defer fd.deinit();
    fd.facts_.lazy_rows = lazy;
    var x = try Drafted.init(gpa, ring.backend(), fd.drafter());
    defer x.deinit();
    var s = try Stream.init(gpa, .{ .id = "lazy", .prompt = ring.tokens[0..8], .max_new = 900 });
    defer s.deinit(gpa);
    try x.adopt(&s);
    defer x.backend().release(&s);
    var out: Run = .{};
    var start: u64 = 8;
    var round: usize = 0;
    while (start < 600) : (round += 1) {
        const kept: usize = 1 + (round * 5 + 1) % 3;
        ring.written = start + kept; // the verify's kept rows are on the target (a keep rolled the rest back)
        const depth: u32 = if (round % holds_every == holds_every - 1) 3 else 0;
        const rows = [_]u32{ 0, 1, 2 };
        try x.backend().draft(&.{.{ .stream = &s, .follow = ring.tokens[start + 1 ..][0..kept], .rows = rows[0..kept], .start = start, .position = start + kept + 1, .depth = depth }});
        if (depth > 0) {
            const l = fd.lanes.getPtr(&s).?;
            @memcpy(&out.held[out.holds], l.held.items[0..3]);
            out.holds += 1;
        }
        start += kept;
    }
    // the stream's last rows: a final hold pays what is owed, so both runs end on the same state
    ring.written = start + 1;
    try x.backend().draft(&.{.{ .stream = &s, .follow = ring.tokens[start + 1 ..][0..1], .rows = &.{0}, .start = start, .position = start + 2, .depth = 1 }});
    const l = fd.lanes.getPtr(&s).?;
    out.len = l.history.items.len;
    @memcpy(out.history[0..out.len], l.history.items);
    out.absorbs = fd.absorbs;
    out.refused = ring.refused;
    return out;
}

fn expectSame(eager: Run, lazy: Run) !void {
    try std.testing.expectEqual(eager.len, lazy.len);
    try std.testing.expectEqualSlices(u32, eager.history[0..eager.len], lazy.history[0..lazy.len]);
    try std.testing.expectEqual(eager.holds, lazy.holds);
    for (eager.held[0..eager.holds], lazy.held[0..lazy.holds]) |a, b| try std.testing.expectEqualSlices(u32, &a, &b);
    try std.testing.expectEqual(@as(u32, 0), lazy.refused);
}

test "lazy absorb: owed depth-0 rows absorbed before the next hold give the eager drafter's rows and drafts" {
    const eager = try run(0, 4);
    const lazy = try run(dr.owed_max, 4);
    try expectSame(eager, lazy);
    try std.testing.expect(lazy.absorbs < eager.absorbs); // depth-0 rounds made no absorb call of their own
}

test "lazy absorb: a stream that never holds flushes at the owed limit, past the target ring's wrap" {
    const eager = try run(0, 1000);
    for ([_]u32{ 47, 48, 49, dr.owed_max }) |limit| {
        const lazy = try run(limit, 1000);
        try expectSame(eager, lazy);
        // about one flush a limit's rows: 600 positions, never a view past the target's ring
        try std.testing.expect(lazy.absorbs <= 600 / (limit - 2) + 2);
    }
}

test "lazy absorb: through the engine, a lazy drafter's prompt rows and owed rows give the same rounds" {
    const dt = @import("drafted_test.zig");
    const cases = [_]dt.Case{ .{ .prompt = &dt.p1, .max_new = 60 }, .{ .prompt = &dt.long, .sampling = dt.sampled, .max_new = 50 } };
    const eager = try dt.run(&cases, .wrapped, true);
    defer dt.freeOut(eager);
    dt.lazy_rows = dr.owed_max;
    defer dt.lazy_rows = 0;
    const lazy = try dt.run(&cases, .wrapped, true);
    defer dt.freeOut(lazy);
    for (eager.tokens, lazy.tokens) |a, b| try std.testing.expectEqualSlices(u32, a, b);
    try std.testing.expectEqual(eager.drafted, lazy.drafted);
    try std.testing.expectEqual(eager.accepted, lazy.accepted);
    try std.testing.expect(lazy.head.prompt_rows > 0); // the prompts' rows reached the drafter
}

/// Absorb calls of a 40-token prompt pass into an eager drafter for a reply of `max_new` tokens.
fn promptAbsorbs(max_new: u32) !u32 {
    var ring: Ring = .{};
    for (&ring.tokens, 0..) |*t, p| t.* = @intCast((p * 7 + 3) % 97);
    ring.written = 40;
    var fd: FakeDrafter = .{};
    defer fd.deinit();
    var x = try Drafted.init(gpa, ring.backend(), fd.drafter());
    defer x.deinit();
    var s = try Stream.init(gpa, .{ .id = "one", .prompt = ring.tokens[0..40], .max_new = max_new });
    defer s.deinit(gpa);
    try x.backend().prefill(&s);
    defer x.backend().release(&s);
    return fd.absorbs;
}

test "lazy absorb: a one-token reply's prompt pass absorbs nothing, a two-token reply's absorbs its rows" {
    try std.testing.expectEqual(@as(u32, 0), try promptAbsorbs(1));
    try std.testing.expectEqual(@as(u32, 1), try promptAbsorbs(2));
}

/// A target filling a 600-token prompt 200 rows a step: the last step's rows whole, a slab's from `held` on.
const Steps = struct {
    ring: Ring = .{},
    held: ?u64 = null,
    chunk_from: u64 = 0,

    fn cast(ptr: *anyopaque) *Steps {
        return @ptrCast(@alignCast(ptr));
    }
    fn features(ptr: *anyopaque, s: *Stream, taps: []const u32, start: u64, n: u32) anyerror!be.Features {
        const x = cast(ptr);
        const whole = start >= x.chunk_from or (x.held != null and start >= x.held.?);
        if (whole and start + n <= x.ring.written) return .{ .buffer = @intFromPtr(&x.ring.tokens), .offset = start * 4, .rows = n, .row_bytes = 4, .space = .host, .dtype = .u32 };
        return Ring.features(&x.ring, s, taps, start, n);
    }
    fn step(ptr: *anyopaque, s: *Stream, _: u32) anyerror!bool {
        const x = cast(ptr);
        x.chunk_from = x.ring.written;
        x.ring.written = @min(x.ring.written + 200, s.prompt().len);
        s.fill_at.store(@intCast(x.ring.written), .monotonic);
        return x.ring.written == s.prompt().len;
    }
    fn promptHeld(ptr: *anyopaque, _: *Stream) ?u64 {
        return cast(ptr).held;
    }
    fn backend(x: *Steps) be.Backend {
        return .{ .ptr = x, .vtable = &.{ .prefill = Ring.prefill, .prefill_step = step, .reports_fill = true, .features = features, .prompt_held = promptHeld, .first = Ring.first, .queue = Ring.queue, .read = Ring.read, .verify = Ring.verify, .keep = Ring.keepRows, .draft = Ring.draft, .release = Ring.release } };
    }
};

/// Absorb calls during the stepped prompt pass, a first round of `depth`'s, and where its absorb starts (null: none).
fn steppedRun(held: ?u64, depth: u32) !struct { during: u32, after: u32, first: ?u64, refused: u32 } {
    var t: Steps = .{ .held = held };
    for (&t.ring.tokens, 0..) |*v, p| v.* = @intCast((p * 7 + 3) % 97);
    var fd: FakeDrafter = .{};
    defer fd.deinit();
    fd.facts_.lazy_rows = dr.owed_max;
    fd.facts_.prompt_reach = 200;
    var x = try Drafted.init(gpa, t.backend(), fd.drafter());
    defer x.deinit();
    var s = try Stream.init(gpa, .{ .id = "steps", .prompt = t.ring.tokens[0..600], .max_new = 8 });
    defer s.deinit(gpa);
    const b = x.backend();
    while (!try b.vtable.prefill_step.?(b.ptr, &s, 0)) {}
    defer b.release(&s);
    const during = fd.absorbs;
    fd.first_start = null;
    try b.draft(&.{.{ .stream = &s, .follow = &.{}, .first = .{ .value = t.ring.tokens[600] }, .rows = null, .start = 600, .position = 601, .depth = depth }});
    return .{ .during = during, .after = fd.absorbs - during, .first = fd.first_start, .refused = t.ring.refused };
}

test "lazy absorb: the prompt's reach is absorbed before the first token, in one call where the target holds it" {
    const slab = try steppedRun(599 - 200, 1); // a slab from the reach on: earlier chunks wait for the last chunk
    try std.testing.expectEqual(@as(u32, 1), slab.during);
    try std.testing.expectEqual(@as(u64, 599), slab.first.?); // the first round absorbs the prompt's last row alone
    try std.testing.expectEqual(@as(u32, 0), slab.refused);
    const none = try steppedRun(null, 1); // no slab: each chunk's rows in the reach at its pass
    try std.testing.expectEqual(@as(u32, 2), none.during);
    try std.testing.expectEqual(@as(u64, 599), none.first.?);
    try std.testing.expectEqual(@as(u32, 0), none.refused);
}

test "lazy absorb: a first round of no drafts absorbs nothing, the prompt's last row owed to the next hold" {
    const plain = try steppedRun(599 - 200, 0);
    try std.testing.expectEqual(@as(u32, 1), plain.during);
    try std.testing.expectEqual(@as(u32, 0), plain.after);
    try std.testing.expectEqual(@as(?u64, null), plain.first);
}

test "lazy absorb: a shared round's heads granted no drafts absorb in one call, the rounds unchanged" {
    const dt = @import("drafted_test.zig");
    // rounds of two streams or more draft none: their heads absorb only, until one stream is left (2 -> 1)
    var cases = [_]dt.Case{ .{ .prompt = &dt.p1, .max_new = 60, .plain_streams = 2 }, .{ .prompt = &dt.p2, .max_new = 30 }, .{ .prompt = &dt.long, .sampling = dt.sampled, .max_new = 45 } };
    const one = try dt.run(&cases, .wrapped, false);
    defer dt.freeOut(one);
    cases[0].zero_off = true;
    const each = try dt.run(&cases, .wrapped, false);
    defer dt.freeOut(each);
    for (each.tokens, one.tokens) |a, b| try std.testing.expectEqualSlices(u32, a, b);
    try std.testing.expectEqual(each.drafted, one.drafted);
    try std.testing.expectEqual(each.accepted, one.accepted);
    try std.testing.expect(one.drafted > 0); // the stream left alone drafted
    try std.testing.expectEqual(each.head.rows, one.head.rows); // the same rows reached the drafter
    try std.testing.expect(one.head.absorbs < each.head.absorbs); // in fewer calls
}

/// Shared rounds in the log whose budgets grant at least two heads none and at least one head drafts.
fn mixedRounds(log: *const @import("events.zig").Log) usize {
    var n: usize = 0;
    for (log.events.items) |fields| {
        if (fields.len < 3 or fields[0].v != .str or !std.mem.eql(u8, fields[0].v.str, "budgets")) continue;
        const d = fields[2].v.i64s;
        const zero = std.mem.count(i64, d, &.{0});
        n += @intFromBool(zero >= 2 and zero < d.len);
    }
    return n;
}

test "lazy absorb: rounds mixing drafting heads and heads granted none keep holds and rows, fewer absorb calls" {
    const dt = @import("drafted_test.zig");
    var log = @import("events.zig").Log.init(gpa);
    defer log.deinit();
    dt.log = &log;
    defer dt.log = null;
    var cases = [_]dt.Case{ .{ .prompt = &dt.p1, .max_new = 60 }, .{ .prompt = &dt.p2, .max_new = 50 }, .{ .prompt = &dt.long, .sampling = dt.sampled, .max_new = 45 }, .{ .prompt = &dt.p1, .max_new = 30 } };
    const one = try dt.run(&cases, .wrapped, false);
    defer dt.freeOut(one);
    const mixed = mixedRounds(&log);
    cases[0].zero_off = true;
    const each = try dt.run(&cases, .wrapped, false);
    defer dt.freeOut(each);
    for (each.tokens, one.tokens) |a, b| try std.testing.expectEqualSlices(u32, a, b);
    try std.testing.expectEqual(each.drafted, one.drafted);
    try std.testing.expectEqual(each.accepted, one.accepted);
    try std.testing.expectEqual(each.head.holds, one.head.holds); // the drafting heads held as before
    try std.testing.expectEqual(each.head.rows, one.head.rows);
    if (mixed == 0) std.debug.print("no mixed round: budgets never split\n", .{});
    try std.testing.expect(mixed > 0);
    try std.testing.expect(one.head.absorbs < each.head.absorbs);
}
