//! One completed prompt call per shared fill choice, with cursor and owned resources kept across yields.
const std = @import("std");
const Stream = @import("lanes").Stream;
const segments = @import("../../core/stagger.zig");

pub const decode_rows: u32 = 32;
/// A step's rows beside decoders once its prompt has taken `waited_steps` of them: small passes cost far more a row.
pub const waited_rows: u32 = 512;
pub const waited_steps: u32 = 8;
/// A reply's share beside a long prompt when nothing asks, where steps grow: replies finish first, prompts keep pace.
pub const decode_share: f64 = 0.8;

/// The shared host's share: the flag's; null when the env sets its own; else `decode_share`.
pub fn shareOf(flag: ?f64, env_set: bool) ?f64 {
    return flag orelse if (env_set) null else decode_share;
}

/// Rows a prompt's `beside`th step beside decoders may take.
pub fn besideRows(beside: u32, grows: bool) u32 {
    return if (grows and beside > waited_steps) waited_rows else decode_rows;
}

pub const State = struct {
    stream: *Stream,
    slot: usize,
    at: u32 = 0,
    next: usize = 0,
    reuse_next: usize = 0,
    owner: ?*anyopaque = null,
    beside: u32 = 0, // steps this prompt took beside decoders
};

// Reserve first: a successful begin transfers ownership without a later map allocation that could fail.
pub fn start(b: anytype, s: *Stream, slot: ?usize) !void {
    if (b.filling.contains(s)) return error.PromptAlreadyStarted;
    if (s.isCancelled()) return error.Cancelled;
    try b.filling.ensureUnusedCapacity(b.gpa, 1);
    try b.settlePrompt(s);
    const begun = try b.beginPrompt(s, slot);
    b.filling.putAssumeCapacity(s, begun);
}

/// A nonzero `max_rows` caps the call in place of `besideRows`; only a prefill policy sends this family one.
pub fn step(b: anytype, s: *Stream, max_rows: u32) !bool {
    errdefer b.abortPrompt(s);
    if (s.isCancelled()) {
        try cancel(b, s);
        return error.Cancelled;
    }
    if (!b.filling.contains(s)) try start(b, s, null);
    var p = b.filling.get(s).?;
    const prompt = s.prompt();
    if (p.at > prompt.len) return error.PromptOutOfStep;
    if (p.at < prompt.len) {
        while (p.next < s.chunks.len and s.chunks[p.next] <= p.at) p.next += 1;
        while (p.reuse_next < s.reuse.marks.len and s.reuse.marks[p.reuse_next] <= p.at) p.reuse_next += 1;
        var end: u32 = @intCast(prompt.len);
        if (p.next < s.chunks.len) end = @min(end, s.chunks[p.next]);
        const past: usize = if (b.taps) @import("marks.zig").MARKS else 0; // marks a call keeps at without ending there
        if (p.reuse_next + past < s.reuse.marks.len) end = @min(end, s.reuse.marks[p.reuse_next + past]);
        if (max_rows > 0) {
            end = @min(end, p.at + @min(max_rows, end - p.at)); // promptRows still bounds it by the prompt step
        } else if (b.decoding()) {
            p.beside +|= 1;
            end = @min(end, p.at + @min(besideRows(p.beside, b.fill_grows), end - p.at));
        }
        const n = b.promptRows(p.at, end);
        if (n == 0 or n > end - p.at) return error.ChunkOutOfStep;
        try b.settlePrompt(s);
        try b.chunkPrompt(s, p.slot, p.at, n);
        try b.finishChunk(s);
        p.at += n;
        // No map element pointer spans a chunk, image callback or mark hook that could insert another fill.
        const entry = b.filling.getPtr(s) orelse return error.PromptOutOfStep;
        entry.* = p;
        s.fill_at.store(p.at, .monotonic);
        if (std.mem.indexOfScalar(u32, s.reuse.marks, p.at) != null) try b.markPrompt(s, p.at, false);
    }
    if (p.at < prompt.len) return false;
    try b.finishPrompt(s);
    _ = b.filling.remove(s);
    return true;
}

/// Retain only the completed prompt cursor while its recurrent and head state still belong to this session.
pub fn cancel(b: anytype, s: *Stream) !void {
    const p = b.filling.get(s) orelse return;
    if (p.at <= s.cached or p.at >= s.prompt_len) return;
    if (std.mem.indexOfScalar(u32, s.chunks, p.at) == null) return; // this planned family resumes only canonical cuts
    try b.settlePrompt(s);
    try b.markPrompt(s, p.at, true);
}

// True means the prompt completed; false hands its unfinished cursor to the shared host after a completed call.
pub fn lone(b: anytype, s: *Stream, hooks: anytype) !bool {
    try start(b, s, 0);
    while (!try step(b, s, 0)) {
        if (hooks.prefill_yield) |yield_| if (yield_(hooks.ctx)) return false;
    }
    return true;
}

// Both actual vtable entries use this driver; host controls replace only its engine boundary.
pub fn Callbacks(comptime B: type) type {
    return struct {
        pub fn cancelPrompt(ptr: *anyopaque, s: *Stream) anyerror!void {
            const b = B.self(ptr);
            const pool = b.promptPool();
            defer pool.pop();
            try cancel(b, s);
        }
        pub fn whole(ptr: *anyopaque, s: *Stream) anyerror!void {
            const b = B.self(ptr);
            const pool = b.promptPool();
            defer pool.pop();
            while (!try step(b, s, 0)) {}
        }
        pub fn one(ptr: *anyopaque, s: *Stream, max_rows: u32) anyerror!bool {
            const b = B.self(ptr);
            const pool = b.promptPool();
            defer pool.pop();
            return step(b, s, max_rows);
        }
    };
}

pub const Piece = struct { start: usize, rows: usize, head_rows: usize, final: bool };

// A nonfinal segment consumes its next-token lookahead; only the prompt's last row has no head pair.
pub fn piece(at: usize, rows: usize, parts: usize, k: usize, prompt_len: usize) !Piece {
    if (parts == 0 or parts > segments.MAX or k >= parts or rows < parts or at >= prompt_len or rows > prompt_len - at)
        return error.ChunkOutOfStep;
    const begin = at + segments.start(rows, parts, k);
    const n = segments.rows(rows, parts, k);
    return .{ .start = begin, .rows = n, .head_rows = @min(n, prompt_len - 1 - begin), .final = begin + n == prompt_len };
}

test "flashnext prefill: prompt head pairs cover P minus one across odd seams and one-row tails" {
    for ([_]usize{ 1, 2, 3, 17, 31, 32, 33, 65, 257, 1025 }) |p| {
        for ([_]usize{ 1, 2, 7, 16, 32, 256 }) |limit| {
            var at: usize = 0;
            var pairs: usize = 0;
            var final_rows: usize = 0;
            while (at < p) {
                const n = @min(limit, p - at);
                const parts: usize = if (n > 1) 2 else 1;
                for (0..parts) |k| {
                    const span = try piece(at, n, parts, k, p);
                    for (0..span.head_rows) |j| {
                        try std.testing.expectEqual(pairs, span.start + j);
                        try std.testing.expect(span.start + j + 1 < p);
                        pairs += 1;
                    }
                    if (span.final) final_rows += 1;
                }
                at += n;
            }
            try std.testing.expectEqual(p - 1, pairs);
            try std.testing.expectEqual(@as(usize, 1), final_rows);
        }
    }
    try std.testing.expectEqual(@as(usize, 0), (try piece(0, 1, 1, 0, 1)).head_rows);
    try std.testing.expectError(error.ChunkOutOfStep, piece(1, 1, 1, 0, 1));
}

test "flashnext prefill: cancellation preserves the last canonical mark instead of saving an unusable cut" {
    const Fake = @import("prefill_test_engine.zig").Fake;
    const Kept = struct {
        at: u32 = 0,
        fn hit(ptr: *anyopaque, _: *Stream, at: u32) void {
            const k: *@This() = @ptrCast(@alignCast(ptr));
            k.at = at;
        }
    };
    const Cancel = struct {
        fn yes(_: *anyopaque) bool {
            return true;
        }
    };
    const a = std.testing.allocator;
    const ids: [13]u32 = @splat(7);
    var f: Fake = .{};
    defer f.deinit();
    var kept: Kept = .{};
    var s = try Stream.init(a, .{ .id = "canonical-cancel", .prompt = &ids, .max_new = 4 });
    defer s.deinit(a);
    s.chunks = &.{ 4, 8, 12 };
    s.reuse.marks = &.{4};
    s.reuse.hook = .{ .ptr = &kept, .at = Kept.hit, .interrupted = Kept.hit };
    for (0..5) |_| try std.testing.expect(!try step(&f, &s, 1));
    try std.testing.expectEqual(@as(u32, 4), kept.at);
    s.cancel_check = .{ .ptr = &kept, .check = Cancel.yes };
    try std.testing.expectError(error.Cancelled, step(&f, &s, 1));
    try std.testing.expectEqual(@as(u32, 4), kept.at);
    try std.testing.expect(!f.filling.contains(&s));
}

test "flashnext prefill: a backend that taps marks runs a call past up to MARKS of them; one that does not ends it there" {
    const Fake = @import("prefill_test_engine.zig").Fake;
    const Kept = struct {
        at: std.ArrayList(u32) = .empty,
        fn hit(ptr: *anyopaque, _: *Stream, at: u32) void {
            const k: *@This() = @ptrCast(@alignCast(ptr));
            k.at.append(std.testing.allocator, at) catch unreachable;
        }
    };
    const a = std.testing.allocator;
    const ids: [13]u32 = @splat(7);
    for ([_]struct { bool, []const u32, []const [2]u32, []const u32 }{
        .{ false, &.{ 4, 9 }, &.{ .{ 0, 4 }, .{ 4, 5 }, .{ 9, 4 } }, &.{ 4, 9 } },
        .{ true, &.{ 4, 9 }, &.{.{ 0, 13 }}, &.{} }, // the Metal call keeps the two it ran past (prefill_metal.chunk)
        .{ true, &.{ 1, 2, 3, 4, 5, 6 }, &.{ .{ 0, 5 }, .{ 5, 8 } }, &.{5} }, // the fifth ends the call
    }) |c| {
        var f: Fake = .{ .taps = c[0] };
        defer f.deinit();
        var kept: Kept = .{};
        defer kept.at.deinit(a);
        var s = try Stream.init(a, .{ .id = "taps", .prompt = &ids, .max_new = 4 });
        defer s.deinit(a);
        s.reuse.marks = c[1];
        s.reuse.hook = .{ .ptr = &kept, .at = Kept.hit, .interrupted = Kept.hit };
        while (!try step(&f, &s, 0)) {}
        try std.testing.expectEqualSlices([2]u32, c[2], f.calls.items);
        try std.testing.expectEqualSlices(u32, c[3], kept.at.items); // marks a call ends on
    }
}
