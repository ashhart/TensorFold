//! Candidate rejection after Christopher Owen's spark-ds41f experiments/2026-10-19-sink-rejection-v2.
const std = @import("std");
const Segment = @import("iface.zig").Segment;
const Window = @import("lanes").backend.Window;

pub fn eligible(w: Window, seg: Segment) bool {
    // Forced rows already moved out of the stream queue can only occur among host tokens.
    if (w.held == 0 or w.tokens.len != 0 or w.early) return false;
    const s = w.stream;
    if (s.grammar != null or s.logprobs != null or s.force.items.len != 0) return false;
    if (seg.sampling) |sm| if (sm.temperature > 0) return false;
    return seg.parents == null and seg.tokens.len > 1 and s.prompt().len <= 256 and seg.draws[0] <= 512;
}

/// Row i predicts token i+1. A mismatch needs a probe, a match already has its own residual.
pub fn parent(tokens: []const u32, picks: []const u32, flags: []const bool) ?usize {
    for (tokens[1..], 0..) |draft, i| {
        if (picks[i] != draft or flags[i + 1]) return i;
    }
    return null; // No admitted row to probe a fully accepted window's bonus.
}

/// Never turn a mismatch into a match: the caller must discard the original suffix after a probe.
pub fn replace(probe: anytype, i: usize, draft: u32, pick: *u32) !void {
    const logits = try probe.scores(i);
    var excluded: [9]u32 = undefined;
    excluded[0] = draft;
    var token = pick.*;
    for (1..excluded.len) |n| {
        if (token != draft and !try probe.sunk(i + 1, token)) {
            pick.* = token;
            return;
        }
        excluded[n] = token;
        if (n + 1 < excluded.len) token = try alternative(logits, excluded[0 .. n + 1]);
    }
    // Exhausted the bounded search. Preserve the original choice and window, including its taps.
    try probe.restore();
}

fn alternative(values: []const f32, excluded: []const u32) !u32 {
    var best: f32 = -std.math.inf(f32);
    var id: u32 = 0;
    for (values, 0..) |v, i| {
        if (std.math.isNan(v) or v == std.math.inf(f32)) return error.NonFiniteLogit;
        if (v > best and std.mem.indexOfScalar(u32, excluded, @intCast(i)) == null) {
            best = v;
            id = @intCast(i);
        }
    }
    if (!std.math.isFinite(best)) return error.NoFiniteLogit;
    return id;
}

test "sink rejection: only a reachable child matters, never pending or a discarded suffix" {
    const tokens = [_]u32{ 40, 41, 42, 43 };
    const picks = [_]u32{ 41, 42, 43, 44 };
    try std.testing.expect(parent(&tokens, &picks, &.{ true, false, false, false }) == null);
    try std.testing.expectEqual(1, parent(&tokens, &picks, &.{ false, false, true, true }).?);
    try std.testing.expectEqual(0, parent(&tokens, &.{ 7, 42, 43, 44 }, &.{ false, false, true, true }).?);
}

const Fake = struct {
    calls: usize = 0,
    clean: ?u32 = null,
    restored: bool = false,

    pub fn scores(_: *Fake, row: usize) ![]const f32 {
        try std.testing.expectEqual(1, row);
        return &.{ 9, 8, 7, 7, 6, 5, 4, 3, 2, 1 };
    }

    pub fn sunk(f: *Fake, row: usize, token: u32) !bool {
        try std.testing.expectEqual(2, row);
        f.calls += 1;
        return f.clean != token;
    }

    pub fn restore(f: *Fake) !void {
        f.restored = true;
    }
};

test "sink rejection: use the original parent, preserve a clean mismatch and skip a discarded draft" {
    var p = Fake{ .clean = 0 };
    var pick: u32 = 0;
    try replace(&p, 1, 1, &pick);
    try std.testing.expectEqual(0, pick);
    try std.testing.expectEqual(1, p.calls);
    p = .{ .clean = 2 };
    try replace(&p, 1, 1, &pick);
    try std.testing.expectEqual(2, pick);
    try std.testing.expectEqual(2, p.calls);
    p = .{ .clean = 1 };
    pick = 0;
    try replace(&p, 1, 0, &pick);
    try std.testing.expectEqual(1, pick);
    try std.testing.expectEqual(1, p.calls);
}

test "sink rejection: bounded retries restore the original window" {
    var p = Fake{};
    var pick: u32 = 0;
    try replace(&p, 1, 1, &pick);
    try std.testing.expectEqual(0, pick);
    try std.testing.expectEqual(8, p.calls);
    try std.testing.expect(p.restored);
}

test "sink alternative resolves ties like greedy and refuses invalid logits" {
    try std.testing.expectEqual(@as(u32, 1), try alternative(&.{ 0, 2, 2, 4 }, &.{3}));
    try std.testing.expectError(error.NoFiniteLogit, alternative(&.{5}, &.{0}));
    try std.testing.expectError(error.NonFiniteLogit, alternative(&.{ 1, std.math.nan(f32) }, &.{0}));
    try std.testing.expectError(error.NonFiniteLogit, alternative(&.{ std.math.inf(f32), 2 }, &.{0}));
}

test "sink rejection: only unconstrained held drafts, including when the force queue has drained" {
    const a = std.testing.allocator;
    var s = try @import("lanes").Stream.init(a, .{ .id = "test", .prompt = &.{1}, .max_new = 12 });
    defer s.deinit(a);
    const ids = [_]u32{ 5, 6 };
    var w = Window{ .stream = &s, .pending = 5, .held = 1, .tokens = &.{}, .parents = null, .positions = &.{ 2, 3 } };
    var seg = Segment{ .slot = 0, .start = 1, .tokens = &ids, .parents = null, .draws = w.positions, .sampling = null };
    const opts = @import("lanes.zig").Options{ .shape = .{} };
    try std.testing.expect(!opts.sink_rejection and !seg.sink_rejection);
    try std.testing.expect(eligible(w, seg));
    seg.sampling = .{ .seed = 7 };
    try std.testing.expect(!eligible(w, seg));
    seg.sampling = null;
    w.early = true;
    try std.testing.expect(!eligible(w, seg));
    w.early = false;
    w.held = 0;
    w.tokens = ids[1..];
    try std.testing.expect(!eligible(w, seg));
    w.tokens = &.{};
    w.held = 1;
    seg.parents = &.{ -1, 0 };
    try std.testing.expect(!eligible(w, seg));
    seg.parents = null;
    seg.draws = &.{ 513, 514 };
    try std.testing.expect(!eligible(w, seg));
}
