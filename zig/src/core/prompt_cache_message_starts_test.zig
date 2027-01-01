//! Message-start states: kept without displacing other states, so an edit of message N resumes from N's start.
const std = @import("std");
const pc = @import("prompt_cache.zig");
const ms = @import("prompt_message_starts.zig");
const Fake = @import("prompt_cache_fake.zig").Fake;
const fresh = @import("prompt_cache_test.zig").fresh;

const metal: pc.Rules = .{ .warm = .on, .chunk = 2048, .chunk_marks = false, .message_starts = 4 };
const starts_32k = [_]u32{ 1000, 5000, 9000, 13000, 17000, 21000, 25000, 29000 };
const len_32k = 32768;
const history_32k = 32700;

fn tokens(a: std.mem.Allocator, n: usize, salt: u32) ![]u32 {
    const out = try a.alloc(u32, n);
    for (out, 0..) |*t, i| t.* = @intCast((i * 7 + salt) % 65521);
    return out;
}

fn has(marks: []const u32, at: u32) bool {
    return std.mem.indexOfScalar(u32, marks, at) != null;
}

fn planned(marks: []const u32) usize {
    var n: usize = 0;
    for (starts_32k) |at| n += @intFromBool(has(marks, at));
    return n;
}

test "cuts picks the latest starts under the history, apart from the resume point, the marks and each other" {
    const gpa = std.testing.allocator;
    const cases = [_]struct { rules: pc.Rules, len: usize, history: u32, from: u32, messages: []const u32, marks: []const u32, want: []const u32 }{
        .{ .rules = metal, .len = 20000, .history = 10000, .from = 0, .messages = &.{ 1000, 3000, 5000, 7000, 9000, 11000 }, .marks = &.{}, .want = &.{ 3000, 5000, 7000, 9000 } },
        // A start within min_gap of the history, or at or past it, is no cut.
        .{ .rules = metal, .len = 20000, .history = 10000, .from = 0, .messages = &.{ 2000, 4000, 6000, 8000, 9900, 10000 }, .marks = &.{}, .want = &.{ 2000, 4000, 6000, 8000 } },
        // Starts at or within min_gap after the resume point are dropped, and none before it is reached.
        .{ .rules = metal, .len = 20000, .history = 10000, .from = 2800, .messages = &.{ 1000, 2900, 5000 }, .marks = &.{}, .want = &.{5000} },
        .{ .rules = metal, .len = 20000, .history = 10000, .from = 3000, .messages = &.{ 3000, 5000 }, .marks = &.{}, .want = &.{5000} },
        .{ .rules = metal, .len = 20000, .history = 10000, .from = 5000, .messages = &.{ 1000, 3000, 5000 }, .marks = &.{}, .want = &.{} },
        // A start near a mark or a later start gives way to it.
        .{ .rules = metal, .len = 20000, .history = 10000, .from = 0, .messages = &.{ 5000, 7000, 9000 }, .marks = &.{7100}, .want = &.{ 5000, 9000 } },
        .{ .rules = metal, .len = 20000, .history = 10000, .from = 0, .messages = &.{ 5000, 5100, 9000 }, .marks = &.{}, .want = &.{ 5100, 9000 } },
        // The count limits the latest starts; zero or no starts plan none.
        .{ .rules = .{ .message_starts = 2 }, .len = 20000, .history = 10000, .from = 0, .messages = &.{ 1000, 3000, 5000, 7000 }, .marks = &.{}, .want = &.{ 5000, 7000 } },
        .{ .rules = .{ .message_starts = 0 }, .len = 20000, .history = 10000, .from = 0, .messages = &.{ 1000, 3000, 5000, 7000 }, .marks = &.{}, .want = &.{} },
        .{ .rules = metal, .len = 20000, .history = 10000, .from = 0, .messages = &.{}, .marks = &.{}, .want = &.{} },
    };
    for (cases) |c| {
        const got = try ms.cuts(gpa, c.rules, c.len, c.history, c.from, c.messages, c.marks);
        defer gpa.free(got);
        try std.testing.expectEqualSlices(u32, c.want, got);
    }
}

fn edited(a: std.mem.Allocator, prompt: []const u32, at: usize) ![]u32 {
    const out = try a.alloc(u32, history_32k + 100);
    @memcpy(out[0..history_32k], prompt[0..history_32k]);
    out[at] +%= 1;
    for (out[history_32k..], 0..) |*t, i| t.* = @intCast(60000 + i);
    return out;
}

test "an edit inside the last tool message resumes from that message's start and equals a fresh pass" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const prompt = try tokens(a, len_32k, 3);
    const change = try edited(a, prompt, 27000);
    var from: [2]u32 = undefined;
    for ([_]u8{ 4, 0 }, &from) |count, *got| {
        var rules = metal;
        rules.message_starts = count;
        var f: Fake = .{ .gpa = gpa };
        var s = pc.Store.init(gpa, f.snapshots(), rules, 1 << 22);
        defer s.deinit();
        s.message_starts = if (count > 0) &starts_32k else &.{};
        const p = try s.beginUser(a, prompt, history_32k, 0, 0, &.{}, &.{}, null, &.{});
        try std.testing.expectEqual(@as(usize, count), planned(p.marks));
        try std.testing.expect(has(p.marks, history_32k));
        if (count > 0) for ([_]u32{ 17000, 21000, 25000, 29000 }) |at| try std.testing.expect(has(p.marks, at));
        try std.testing.expectEqual(fresh(prompt), f.pass(&s, prompt, p));
        const q = try s.beginUser(a, change, @intCast(change.len), 0, 0, &.{}, &.{}, null, &.{});
        got.* = q.from;
        try std.testing.expectEqual(fresh(change), f.pass(&s, change, q));
    }
    try std.testing.expectEqual(@as(u32, 25000), from[0]);
    try std.testing.expect(from[1] < 25000);
}

test "message starts fit only the budget the endpoint and fewer states leave" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const prompt = try tokens(a, len_32k, 5);
    const endpoint: u64 = 100 + history_32k;
    const cases = [_]struct { budget: u64, most: usize, want: usize }{
        .{ .budget = endpoint, .most = 99, .want = 0 },
        .{ .budget = endpoint + 99, .most = 99, .want = 0 },
        .{ .budget = endpoint + 29099, .most = 99, .want = 1 },
        .{ .budget = endpoint + 29100, .most = 99, .want = 1 },
        .{ .budget = endpoint + 29100 + 25100, .most = 99, .want = 2 },
        .{ .budget = 1 << 22, .most = 99, .want = 4 },
        .{ .budget = 1 << 22, .most = 3, .want = 2 },
    };
    for (cases) |c| {
        var f: Fake = .{ .gpa = gpa };
        var s = pc.Store.init(gpa, f.snapshots(), metal, c.budget);
        defer s.deinit();
        s.most = c.most;
        s.message_starts = &starts_32k;
        const p = try s.beginUser(a, prompt, history_32k, 0, 0, &.{}, &.{}, null, &.{});
        try std.testing.expectEqual(c.want, planned(p.marks));
        try std.testing.expectEqual(fresh(prompt), f.pass(&s, prompt, p));
        try std.testing.expect(s.held + s.spare() <= c.budget);
    }
}

test "message starts never displace another conversation's state" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const other = try tokens(a, len_32k, 11);
    const own = try tokens(a, len_32k, 13);
    const endpoint: u64 = 100 + history_32k;
    var f: Fake = .{ .gpa = gpa };
    var s = pc.Store.init(gpa, f.snapshots(), metal, 2 * endpoint + 100);
    defer s.deinit();
    const o = try s.beginUser(a, other, history_32k, 0, 0, &.{}, &.{}, null, &.{});
    try std.testing.expectEqual(fresh(other), f.pass(&s, other, o));
    s.message_starts = &starts_32k;
    const p = try s.beginUser(a, own, history_32k, 0, 0, &.{}, &.{}, null, &.{});
    try std.testing.expectEqual(@as(usize, 0), planned(p.marks));
    try std.testing.expectEqual(fresh(own), f.pass(&s, own, p));
    try std.testing.expect(s.held <= s.budget);
    s.message_starts = &.{};
    const again = try s.beginUser(a, other, history_32k, 0, 0, &.{}, &.{}, null, &.{});
    try std.testing.expectEqual(@as(u32, history_32k), again.from);
    try std.testing.expectEqual(fresh(other), f.pass(&s, other, again));
}

test "message starts take the room a superseded state of the same conversation leaves" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const prompt = try tokens(a, len_32k, 17);
    // Turns end at 8000 and 20000; the third resumes the second, so the first state is superseded and its room free.
    var f: Fake = .{ .gpa = gpa };
    var s = pc.Store.init(gpa, f.snapshots(), metal, (100 + history_32k) + (100 + 20000) + 29100);
    defer s.deinit();
    for ([_]u32{ 8000, 20000 }) |history| {
        const p = try s.beginUser(a, prompt[0 .. history + 100], history, 0, 0, &.{}, &.{}, null, &.{});
        try std.testing.expectEqual(fresh(prompt[0 .. history + 100]), f.pass(&s, prompt[0 .. history + 100], p));
    }
    s.message_starts = &starts_32k;
    const q = try s.beginUser(a, prompt, history_32k, 0, 0, &.{}, &.{}, null, &.{});
    try std.testing.expectEqual(@as(u32, 20000), q.from);
    try std.testing.expectEqualSlices(u32, &.{ 29000, history_32k }, q.marks);
    try std.testing.expectEqual(fresh(prompt), f.pass(&s, prompt, q));
    try std.testing.expect(s.held + s.spare() <= s.budget);
}

test "raw prompts without message starts plan nothing extra" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const prompt = try tokens(a, len_32k, 19);
    var plain: ?[]const u32 = null;
    for ([_][]const u32{ &.{}, &starts_32k }) |starts| {
        var f: Fake = .{ .gpa = gpa };
        var s = pc.Store.init(gpa, f.snapshots(), metal, 1 << 22);
        defer s.deinit();
        s.message_starts = starts;
        const p = try s.beginUser(a, prompt, history_32k, 0, 0, &.{}, &.{}, null, &.{});
        if (starts.len == 0) {
            try std.testing.expectEqual(@as(usize, 0), planned(p.marks));
            plain = try a.dupe(u32, p.marks);
        } else {
            try std.testing.expectEqual(@as(usize, 4), planned(p.marks));
            try std.testing.expectEqual(plain.?.len + 4, p.marks.len);
        }
        try std.testing.expectEqual(fresh(prompt), f.pass(&s, prompt, p));
    }
}

test "rewind moves to the message start only when one lies within min_gap at or before it" {
    const gpa = std.testing.allocator;
    var f: Fake = .{ .gpa = gpa };
    const cases = [_]struct { rules: pc.Rules, rewind: u32, want: u32 }{
        .{ .rules = .{}, .rewind = 9004, .want = 9004 },
        .{ .rules = metal, .rewind = 9004, .want = 9000 },
        .{ .rules = metal, .rewind = 9000, .want = 9000 },
        .{ .rules = metal, .rewind = 9255, .want = 9000 },
        .{ .rules = metal, .rewind = 9256, .want = 9256 },
        .{ .rules = metal, .rewind = 900, .want = 900 },
        .{ .rules = metal, .rewind = 0, .want = 0 },
    };
    for (cases) |c| {
        var s = pc.Store.init(gpa, f.snapshots(), c.rules, 1 << 20);
        defer s.deinit();
        s.message_starts = &.{ 1000, 5000, 9000, 20000 };
        try std.testing.expectEqual(c.want, ms.rewind(&s, c.rewind));
    }
}

test "a short last user message resumes at its start when a later request replaces what follows it" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const base = try tokens(a, 32000, 23);
    const question: u32 = 31900;
    const tool3: u32 = 28000;
    const first_starts = [_]u32{ 5000, 12000, 20000, tool3, question };
    const second = try a.alloc(u32, 36000);
    @memcpy(second[0..question], base[0..question]);
    for (second[question..], 0..) |*t, i| t.* = @intCast(40000 + i);
    const second_starts = [_]u32{ 5000, 12000, 20000, tool3, question, 32200, 35900 };
    var from: [2]u32 = undefined;
    for ([_]u8{ 4, 0 }, &from) |count, *got| {
        var rules = metal;
        rules.message_starts = count;
        var f: Fake = .{ .gpa = gpa };
        var s = pc.Store.init(gpa, f.snapshots(), rules, 1 << 22);
        defer s.deinit();
        s.message_starts = &first_starts;
        const p = try s.beginUser(a, base, 31992, question + 4, 0, &.{}, &.{}, null, &.{});
        try std.testing.expectEqual(fresh(base), f.pass(&s, base, p));
        s.message_starts = &second_starts;
        const q = try s.beginUser(a, second, 35992, 35904, 0, &.{}, &.{}, null, &.{});
        got.* = q.from;
        try std.testing.expectEqual(fresh(second), f.pass(&s, second, q));
    }
    try std.testing.expectEqual(@as(u32, question), from[0]);
    try std.testing.expect(from[1] < tool3 + 1);
}

fn noneNeeded(_: *anyopaque, _: *const pc.Entry) bool {
    return false;
}

fn fillOtherStates(a: std.mem.Allocator, f: *Fake, s: *pc.Store) !void {
    for (0..3) |i| {
        const other = try tokens(a, 4939, @intCast(1000 + i));
        f.at = 4939;
        f.sum = fresh(other);
        try std.testing.expect(s.keep(other, 4939, null, &.{}, &.{}));
    }
}

/// The client asked before: its rewind prefix is among the recent lookups'.
fn askedBefore(s: *pc.Store, prompt: []const u32, at: u32) void {
    s.recent_rewinds[0] = pc.Store.sharedKey(prompt[0 .. at + s.rules.lookahead]);
}

test "a full guarded store makes room for the last user start beside the endpoint, so a new question resumes there" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    // A voice assistant's turn: long fixed tools and system prompt, then a short user message (start 4907).
    const prompt = try tokens(a, 4944, 3);
    const starts = [_]u32{ 0, 4907 };
    const history: u32 = 4939;
    const rewind_len: u32 = 4910;
    for ([_]u8{ 4, 0 }) |count| {
        var rules = metal;
        rules.message_starts = count;
        var f: Fake = .{ .gpa = gpa };
        var s = pc.Store.init(gpa, f.snapshots(), rules, 3 * (100 + 4939) + 50);
        defer s.deinit();
        // Other conversations' one-off states fill the store.
        try fillOtherStates(a, &f, &s);
        try std.testing.expectEqual(@as(usize, 3), s.entries.items.len);
        s.message_starts = if (count > 0) &starts else &.{};
        askedBefore(&s, prompt, 4907);
        s.reservation_guard = .{ .ctx = &f, .needed = noneNeeded };
        defer s.reservation_guard = null;
        const l = try s.lookupUser(a, prompt, @intCast(prompt.len), history, rewind_len, history, &.{}, &.{}, &.{});
        // With message starts the user message's start is kept in a full store; without them the plan is main's.
        try std.testing.expect(has(l.marks, history));
        try std.testing.expectEqual(count > 0, has(l.marks, 4907));
        try std.testing.expectEqual(@as(u64, if (count > 0) 2 else 1), s.counts.evicted);
    }
}

fn firstTwoNeeded(_: *anyopaque, e: *const pc.Entry) bool {
    return e.tokens[0] == 1000 or e.tokens[0] == 1001;
}

test "the rewind state never evicts a state a queued job needs; it is trimmed instead" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const prompt = try tokens(a, 4944, 3);
    const starts = [_]u32{ 0, 4907 };
    const history: u32 = 4939;
    var f: Fake = .{ .gpa = gpa };
    var s = pc.Store.init(gpa, f.snapshots(), metal, 3 * (100 + 4939) + 50);
    defer s.deinit();
    try fillOtherStates(a, &f, &s);
    s.message_starts = &starts;
    askedBefore(&s, prompt, 4907);
    s.reservation_guard = .{ .ctx = &f, .needed = firstTwoNeeded };
    defer s.reservation_guard = null;
    const l = try s.lookupUser(a, prompt, @intCast(prompt.len), history, 4910, history, &.{}, &.{}, &.{});
    // Only the third state may go: it makes room for the endpoint, and the rewind state is trimmed.
    try std.testing.expect(has(l.marks, history));
    try std.testing.expect(!has(l.marks, 4907));
    try std.testing.expectEqual(@as(u64, 1), s.counts.evicted);
    for (s.entries.items) |e| try std.testing.expect(e.tokens[0] == 1000 or e.tokens[0] == 1001);
}

test "the rewind state never evicts another conversation's rewind state, so clients asking in turn keep theirs" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const prompt = try tokens(a, 4944, 3);
    const starts = [_]u32{ 0, 4907 };
    const history: u32 = 4939;
    var f: Fake = .{ .gpa = gpa };
    var s = pc.Store.init(gpa, f.snapshots(), metal, 3 * (100 + 4939) + 50);
    defer s.deinit();
    try fillOtherStates(a, &f, &s);
    // The two newer states are other clients' rewind states.
    for (s.entries.items) |e| if (e.tokens[0] != 1000) {
        e.rewind = true;
    };
    s.message_starts = &starts;
    askedBefore(&s, prompt, 4907);
    s.reservation_guard = .{ .ctx = &f, .needed = noneNeeded };
    defer s.reservation_guard = null;
    const l = try s.lookupUser(a, prompt, @intCast(prompt.len), history, 4910, history, &.{}, &.{}, &.{});
    try std.testing.expect(has(l.marks, history));
    try std.testing.expect(!has(l.marks, 4907));
    try std.testing.expectEqual(@as(u64, 1), s.counts.evicted);
    for (s.entries.items) |e| try std.testing.expect(e.rewind);
}

test "a first-time prompt's rewind state takes only free room, so one-off conversations keep main's plan" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const prompt = try tokens(a, 4944, 3);
    const starts = [_]u32{ 0, 4907 };
    const history: u32 = 4939;
    var f: Fake = .{ .gpa = gpa };
    var s = pc.Store.init(gpa, f.snapshots(), metal, 3 * (100 + 4939) + 50);
    defer s.deinit();
    try fillOtherStates(a, &f, &s);
    s.message_starts = &starts;
    s.reservation_guard = .{ .ctx = &f, .needed = noneNeeded };
    defer s.reservation_guard = null;
    const first = try s.lookupUser(a, prompt, @intCast(prompt.len), history, 4910, history, &.{}, &.{}, &.{});
    try std.testing.expect(has(first.marks, history));
    try std.testing.expect(!has(first.marks, 4907));
    try std.testing.expectEqual(@as(u64, 1), s.counts.evicted);
    // Asked again: now a repeating client, so its rewind state gets room beside the endpoint.
    const again = try s.lookupUser(a, prompt, @intCast(prompt.len), history, 4910, history, &.{}, &.{}, &.{});
    try std.testing.expect(has(again.marks, 4907));
}

test "a client that keeps asking stays a repeat while fewer than 16 other prompts come between" {
    const gpa = std.testing.allocator;
    var f: Fake = .{ .gpa = gpa };
    var s = pc.Store.init(gpa, f.snapshots(), metal, 1 << 30);
    defer s.deinit();
    for (0..40) |round| {
        s.active_rewind_key = 7;
        s.noteRewind();
        try std.testing.expectEqual(round > 0, s.active_rewind_repeat);
        for (0..15) |i| { // many rounds of one-off prompts: the asking client moves up each time
            s.active_rewind_key = 1000 + round * 100 + i;
            s.noteRewind();
            try std.testing.expect(!s.active_rewind_repeat);
        }
    }
    for (0..16) |i| {
        s.active_rewind_key = 9000 + i;
        s.noteRewind();
    }
    s.active_rewind_key = 7;
    s.noteRewind();
    try std.testing.expect(!s.active_rewind_repeat); // 16 others pushed it out
    s.active_rewind_key = 0;
    s.noteRewind();
    try std.testing.expect(!s.active_rewind_repeat);
}

test "an earlier affordable start is kept when the recent four cost too much" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const prompt = try tokens(a, len_32k, 3);
    const change = try edited(a, prompt, 13000);
    var f: Fake = .{ .gpa = gpa };
    var s = pc.Store.init(gpa, f.snapshots(), metal, 45900);
    defer s.deinit();
    s.message_starts = &starts_32k;
    const p = try s.beginUser(a, prompt, history_32k, 0, 0, &.{}, &.{}, null, &.{});
    try std.testing.expectEqualSlices(u32, &.{ 13000, history_32k }, p.marks);
    try std.testing.expectEqual(fresh(prompt), f.pass(&s, prompt, p));
    try std.testing.expectEqual(@as(usize, 2), s.entries.items.len);
    try std.testing.expectEqual(@as(u32, history_32k), s.find(prompt, &.{}, &.{}).?.at);
    try std.testing.expectEqual(@as(u64, 45900), s.held);
    try std.testing.expectEqual(@as(u64, 0), s.spare());
    try std.testing.expectEqual(@as(u64, 0), s.counts.evicted);
    var early: ?*pc.Entry = null;
    for (s.entries.items) |e| if (e.at == 13000) {
        early = e;
    };
    try std.testing.expect(early != null);
    try std.testing.expectEqual(@as(u32, 13000), early.?.at);
    try std.testing.expectEqual(@as(usize, 13000), early.?.tokens.len);
    try std.testing.expectEqual(@as(u64, 13100), early.?.bytes);
    try std.testing.expectEqualSlices(u32, prompt[0..13000], early.?.tokens);
    const q = try s.beginUser(a, change, history_32k, 0, 0, &.{}, &.{}, null, &.{});
    try std.testing.expectEqual(@as(u32, 13000), q.from);
    try std.testing.expectEqual(@as(u32, 13000), f.at);
    try std.testing.expectEqual(fresh(change[0..13000]), f.sum);
    for (q.marks) |at| try std.testing.expect(at > q.from);
    try std.testing.expectEqual(fresh(change), f.pass(&s, change, q));
    for ([_]usize{ 13111, 12999 }) |at| {
        const changed = try edited(a, prompt, at);
        var g: Fake = .{ .gpa = gpa };
        var t = pc.Store.init(gpa, g.snapshots(), metal, 45900);
        defer t.deinit();
        t.message_starts = &starts_32k;
        const first = try t.beginUser(a, prompt, history_32k, 0, 0, &.{}, &.{}, null, &.{});
        try std.testing.expectEqual(fresh(prompt), g.pass(&t, prompt, first));
        const next = try t.beginUser(a, changed, history_32k, 0, 0, &.{}, &.{}, null, &.{});
        const want: u32 = if (at >= 13000) 13000 else 0;
        try std.testing.expectEqual(want, next.from);
        if (want > 0) {
            try std.testing.expectEqual(want, g.at);
            try std.testing.expectEqual(fresh(changed[0..want]), g.sum);
        }
        try std.testing.expectEqual(fresh(changed), g.pass(&t, changed, next));
    }
}

test "a required endpoint and message start share the exact remaining budget" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const prompt = try tokens(a, len_32k, 5);
    const endpoint: u64 = 100 + history_32k;
    const cases = [_]struct { residual: u64, want: ?u32 }{
        .{ .residual = 0, .want = null },
        .{ .residual = 1099, .want = null },
        .{ .residual = 1100, .want = 1000 },
        .{ .residual = 13099, .want = 9000 },
        .{ .residual = 13100, .want = 13000 },
        .{ .residual = 17099, .want = 13000 },
        .{ .residual = 17100, .want = 17000 },
        .{ .residual = 29099, .want = 25000 },
        .{ .residual = 29100, .want = 29000 }, // 32,800 endpoint + 29,100 start exactly fits 61,900.
    };
    for (cases) |c| {
        var f: Fake = .{ .gpa = gpa };
        var s = pc.Store.init(gpa, f.snapshots(), metal, endpoint + c.residual);
        defer s.deinit();
        s.message_starts = &starts_32k;
        const p = try s.beginUser(a, prompt, history_32k, 0, 0, &.{}, &.{}, null, &.{});
        if (c.want) |at| {
            try std.testing.expectEqualSlices(u32, &.{ at, history_32k }, p.marks);
        } else {
            try std.testing.expectEqualSlices(u32, &.{history_32k}, p.marks);
        }
        try std.testing.expect(has(p.marks, history_32k));
        try std.testing.expectEqual(fresh(prompt), f.pass(&s, prompt, p));
        try std.testing.expect(s.held + s.spare() <= s.budget);
    }
    var f: Fake = .{ .gpa = gpa };
    var s = pc.Store.init(gpa, f.snapshots(), metal, 1 << 22);
    defer s.deinit();
    s.message_starts = &starts_32k;
    const p = try s.beginUser(a, prompt, history_32k, 0, 0, &.{}, &.{}, null, &.{});
    try std.testing.expectEqualSlices(u32, &.{ 17000, 21000, 25000, 29000, history_32k }, p.marks);
    try std.testing.expectEqual(fresh(prompt), f.pass(&s, prompt, p));
    try std.testing.expect(s.held + s.spare() <= s.budget);
}

test "an earlier affordable start keeps metadata, slot, chunk and hold gates" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const prompt = try tokens(a, len_32k, 7);
    const endpoint: u64 = 100 + history_32k;
    const recent = [_]u32{ 17000, 21000, 25000, 29000 };
    const cases = [_]struct { rules: pc.Rules = metal, starts: []const u32 = &starts_32k, most: usize = std.math.maxInt(usize), hold: bool = false, want: []const u32 }{
        .{ .rules = .{ .warm = .on, .chunk = 2048, .chunk_marks = false, .message_starts = 0 }, .want = &.{history_32k} },
        .{ .starts = &.{}, .want = &.{history_32k} },
        .{ .rules = .{ .warm = .on, .chunk = 2048, .message_starts = 4 }, .want = &.{history_32k} },
        .{ .most = 1, .want = &.{history_32k} },
        .{ .hold = true, .want = &.{} },
        .{ .starts = &recent, .want = &.{history_32k} },
    };
    for (cases) |c| {
        var f: Fake = .{ .gpa = gpa };
        var s = pc.Store.init(gpa, f.snapshots(), c.rules, endpoint + 13100);
        defer s.deinit();
        s.message_starts = c.starts;
        s.most = c.most;
        s.hold = c.hold;
        const p = try s.beginUser(a, prompt, history_32k, 0, 0, &.{}, &.{}, null, &.{});
        try std.testing.expectEqualSlices(u32, c.want, p.marks);
        if (!c.hold) {
            try std.testing.expectEqual(fresh(prompt), f.pass(&s, prompt, p));
            try std.testing.expect(s.held + s.spare() <= s.budget);
        }
    }
}

test "an earlier affordable start respects promised slots, bytes and spacing" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const prompt = try tokens(a, len_32k, 9);
    const endpoint: u64 = 100 + history_32k;
    const budget = endpoint + 13100;
    const Case = struct { most: usize = std.math.maxInt(usize), promised: @import("prompt_cache_reserve.zig").Room = .{}, shared: []const u32 = &.{}, room: u64 = budget, want: []const u32 };
    const cases = [_]Case{
        .{ .most = 2, .promised = .{ .slots = 1 }, .want = &.{history_32k} },
        .{ .most = 2, .promised = .{ .bytes = 1 }, .want = &.{ 9000, history_32k } },
        .{ .most = 2, .want = &.{ 13000, history_32k } },
        .{ .shared = &.{13100}, .room = endpoint + (100 + 13100) + 13100, .want = &.{ 9000, 13100, history_32k } },
    };
    for (cases) |c| {
        var f: Fake = .{ .gpa = gpa };
        var s = pc.Store.init(gpa, f.snapshots(), metal, c.room);
        defer s.deinit();
        s.message_starts = &starts_32k;
        s.most = c.most;
        s.reservation_guard = .{ .ctx = &f, .needed = noneNeeded, .promised = c.promised };
        defer s.reservation_guard = null;
        const p = try s.beginUser(a, prompt, history_32k, 0, 0, c.shared, &.{}, null, &.{});
        try std.testing.expectEqualSlices(u32, c.want, p.marks);
        try std.testing.expect(has(p.marks, history_32k));
        try std.testing.expectEqual(@as(u64, 0), s.counts.evicted);
        try std.testing.expectEqual(fresh(prompt), f.pass(&s, prompt, p));
        try std.testing.expect(s.held + s.spare() <= s.budget);
        try std.testing.expectEqual(@as(u64, 0), s.counts.evicted);
        try std.testing.expectEqual(history_32k, s.find(prompt, &.{}, &.{}).?.at);
        try std.testing.expectEqual(c.want.len, s.entries.items.len);
    }
}

fn expectChunkedEarlier(messages: []const u32) !void {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const prompt = try tokens(a, len_32k, 3);
    const change = try edited(a, prompt, 13000);
    const chunks = [_]u32{
        2048,  4096,  6144,  8192,  10240, 12288, 13000, 15048,
        17096, 19144, 21192, 23240, 25288, 27336, 29384, 31432,
    };
    var f: Fake = .{ .gpa = gpa };
    var s = pc.Store.init(gpa, f.snapshots(), metal, 45900);
    defer s.deinit();
    s.message_starts = messages;
    s.reservation_guard = .{ .ctx = &f, .needed = noneNeeded };
    defer s.reservation_guard = null;
    const p = try s.beginUser(a, prompt, history_32k, 0, 0, &.{}, &chunks, null, &.{});
    try std.testing.expectEqualSlices(u32, &.{ 13000, history_32k }, p.marks);
    try std.testing.expectEqual(fresh(prompt), f.pass(&s, prompt, p));
    const q = try s.beginUser(a, change, history_32k, 0, 0, &.{}, &chunks, null, &.{});
    try std.testing.expectEqual(@as(u32, 13000), q.from);
    try std.testing.expectEqual(@as(u32, 13000), f.at);
    try std.testing.expectEqual(fresh(change), f.pass(&s, change, q));
}

test "an earlier affordable start at a physical chunk boundary outranks a cheaper start" {
    try expectChunkedEarlier(&starts_32k);
}

test "an earlier affordable start at a physical chunk boundary is the only affordable start" {
    try expectChunkedEarlier(starts_32k[3..]);
}
