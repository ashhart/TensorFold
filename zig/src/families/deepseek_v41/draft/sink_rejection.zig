//! Candidate rejection after Christopher Owen's spark-ds41f experiments/2026-10-19-sink-rejection-v2.
const std = @import("std");
const Segment = @import("iface.zig").Segment;
const Window = @import("lanes").backend.Window;

const max_prompt = 64;
const max_generated = 64;

pub fn bounds(s: *const @import("lanes").Stream) Segment.Sink {
    return .{ .eos = s.eos, .limit = s.prompt().len + max_generated };
}

pub const Stops = struct {
    model: u32,
    extra: []const u32,

    fn contains(s: Stops, token: u32) bool {
        return token == s.model or std.mem.indexOfScalar(u32, s.extra, token) != null;
    }
};

pub fn eligible(w: Window, seg: Segment) bool {
    // Forced rows already moved out of the stream queue can only occur among host tokens.
    if (w.held == 0 or w.tokens.len != 0 or w.early) return false;
    const s = w.stream;
    if (s.grammar != null or s.logprobs != null or s.force.items.len != 0) return false;
    if (seg.sampling) |sm| if (sm.temperature > 0) return false;
    return seg.parents == null and seg.tokens.len > 1 and s.prompt().len <= max_prompt and seg.draws[0] < bounds(s).limit;
}

/// Row i predicts token i+1. A mismatch needs a probe, a match already has its own residual.
pub fn parent(tokens: []const u32, picks: []const u32, flags: []const bool, stop: Stops) ?usize {
    for (tokens[1..], 0..) |draft, i| {
        if (stop.contains(picks[i])) return null;
        if (picks[i] != draft or flags[i + 1]) return i;
    }
    return null; // No admitted row to probe a fully accepted window's bonus.
}

/// Never turn a mismatch into a match: the caller must discard the original suffix after a probe.
pub fn replace(probe: anytype, i: usize, draft: u32, pick: *u32, stop: Stops) !void {
    if (stop.contains(pick.*)) return;
    if (pick.* != draft) {
        if (!try probe.sunk(i + 1, pick.*)) return;
        // The probe overwrote the logits. Recover the original parent before gathering scores across ranks.
        try probe.restore();
    }
    const logits = try probe.scores(i);
    var excluded: [9]u32 = undefined;
    excluded[0] = draft;
    excluded[1] = pick.*;
    for (2..excluded.len) |n| {
        const token = alternative(logits, excluded[0..n], stop) catch |err| switch (err) {
            error.NoFiniteLogit => break,
            else => return err,
        };
        if (!try probe.sunk(i + 1, token)) {
            pick.* = token;
            return;
        }
        excluded[n] = token;
    }
    // Exhausted the bounded search. Preserve the original choice and window, including its taps.
    try probe.restore();
}

fn alternative(values: []const f32, excluded: []const u32, stop: Stops) !u32 {
    var best: f32 = -std.math.inf(f32);
    var id: u32 = 0;
    for (values, 0..) |v, i| {
        if (std.math.isNan(v) or v == std.math.inf(f32)) return error.NonFiniteLogit;
        if (v > best and !stop.contains(@intCast(i)) and std.mem.indexOfScalar(u32, excluded, @intCast(i)) == null) {
            best = v;
            id = @intCast(i);
        }
    }
    if (!std.math.isFinite(best)) return error.NoFiniteLogit;
    return id;
}

const no_stops = Stops{ .model = 100, .extra = &.{} };

test "sink rejection: only a reachable child matters, never pending or a discarded suffix" {
    const tokens = [_]u32{ 40, 41, 42, 43 };
    const picks = [_]u32{ 41, 42, 43, 44 };
    try std.testing.expect(parent(&tokens, &picks, &.{ true, false, false, false }, no_stops) == null);
    try std.testing.expectEqual(1, parent(&tokens, &picks, &.{ false, false, true, true }, no_stops).?);
    try std.testing.expectEqual(0, parent(&tokens, &.{ 7, 42, 43, 44 }, &.{ false, false, true, true }, no_stops).?);
}

const Fake = struct {
    calls: usize = 0,
    clean: ?u32 = null,
    restores: usize = 0,
    captures: usize = 0,

    pub fn scores(f: *Fake, row: usize) ![]const f32 {
        if (f.calls != 0) try std.testing.expectEqual(1, f.restores);
        f.captures += 1;
        try std.testing.expectEqual(1, row);
        return &.{ 9, 8, 7, 7, 6, 5, 4, 3, 2, 1 };
    }

    pub fn sunk(f: *Fake, row: usize, token: u32) !bool {
        try std.testing.expectEqual(2, row);
        f.calls += 1;
        return f.clean != token;
    }

    pub fn restore(f: *Fake) !void {
        f.restores += 1;
    }
};

test "sink rejection: use the original parent, preserve a clean mismatch and skip a discarded draft" {
    var p = Fake{ .clean = 0 };
    var pick: u32 = 0;
    try replace(&p, 1, 1, &pick, no_stops);
    try std.testing.expectEqual(0, pick);
    try std.testing.expectEqual(1, p.calls);
    try std.testing.expectEqual(0, p.captures);
    try std.testing.expectEqual(0, p.restores);
    p = .{ .clean = 2 };
    try replace(&p, 1, 1, &pick, no_stops);
    try std.testing.expectEqual(2, pick);
    try std.testing.expectEqual(2, p.calls);
    try std.testing.expectEqual(1, p.captures);
    try std.testing.expectEqual(1, p.restores);
    p = .{ .clean = 1 };
    pick = 0;
    try replace(&p, 1, 0, &pick, no_stops);
    try std.testing.expectEqual(1, pick);
    try std.testing.expectEqual(1, p.calls);
}

test "sink rejection: bounded retries restore the original window" {
    var p = Fake{};
    var pick: u32 = 0;
    try replace(&p, 1, 1, &pick, no_stops);
    try std.testing.expectEqual(0, pick);
    try std.testing.expectEqual(8, p.calls);
    try std.testing.expectEqual(2, p.restores);
    p = .{};
    try replace(&p, 1, 0, &pick, no_stops);
    try std.testing.expectEqual(0, pick);
    try std.testing.expectEqual(7, p.calls);
    try std.testing.expectEqual(1, p.restores);
}

test "sink alternative resolves ties like greedy and refuses invalid logits" {
    try std.testing.expectEqual(@as(u32, 1), try alternative(&.{ 0, 2, 2, 4 }, &.{3}, no_stops));
    try std.testing.expectError(error.NoFiniteLogit, alternative(&.{5}, &.{0}, no_stops));
    try std.testing.expectError(error.NonFiniteLogit, alternative(&.{ 1, std.math.nan(f32) }, &.{0}, no_stops));
    try std.testing.expectError(error.NonFiniteLogit, alternative(&.{ std.math.inf(f32), 2 }, &.{0}, no_stops));
}

test "sink rejection: only unconstrained held drafts, including when the force queue has drained" {
    const a = std.testing.allocator;
    var s = try @import("lanes").Stream.init(a, .{ .id = "test", .prompt = &.{1}, .max_new = 12 });
    defer s.deinit(a);
    const ids = [_]u32{ 5, 6 };
    var w = Window{ .stream = &s, .pending = 5, .held = 1, .tokens = &.{}, .parents = null, .positions = &.{ 2, 3 } };
    var seg = Segment{ .slot = 0, .start = 1, .tokens = &ids, .parents = null, .draws = w.positions, .sampling = null };
    const opts = @import("lanes.zig").Options{ .shape = .{} };
    try std.testing.expect(!opts.sink_rejection and seg.sink == null);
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

test "sink rejection: stop tokens end the walk and are never promoted as alternates" {
    const stop = Stops{ .model = 1, .extra = &.{2} };
    try std.testing.expect(parent(&.{ 4, 1, 7 }, &.{ 1, 8, 9 }, &.{ false, true, true }, stop) == null);
    try std.testing.expect(parent(&.{ 4, 5 }, &.{ 2, 7 }, &.{ false, true }, stop) == null);
    var p = Fake{ .clean = 3 };
    var pick: u32 = 2;
    try replace(&p, 1, 5, &pick, stop);
    try std.testing.expectEqual(0, p.calls);
    pick = 0;
    try replace(&p, 1, 0, &pick, stop);
    try std.testing.expectEqual(3, pick);
    try std.testing.expectEqual(1, p.calls);
}

test "sink rejection: count full prompt tokens and bound generation relative to them" {
    const a = std.testing.allocator;
    const prompt: [256]u32 = @splat(1);
    for ([_]usize{ 1, 64, 65, 200 }) |len| {
        var s = try @import("lanes").Stream.init(a, .{ .id = "test", .prompt = prompt[0..len], .max_new = 100 });
        defer s.deinit(a);
        const draws = [_]u64{ len + 63, len + 64 };
        const w = Window{ .stream = &s, .pending = 1, .held = 1, .tokens = &.{}, .parents = null, .positions = &draws };
        var seg = Segment{ .slot = 0, .start = len + 62, .tokens = &.{ 1, 2 }, .parents = null, .draws = &draws, .sampling = null };
        try std.testing.expectEqual(len <= 64, eligible(w, seg));
        seg.draws = draws[1..];
        try std.testing.expect(!eligible(w, seg));
    }
}
