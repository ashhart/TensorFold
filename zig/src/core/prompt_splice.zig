//! Zero-RoPE delete-only KV splice alignment enforcing surviving tail >= min_tail (1027 for Inkling-2-Mini).
const std = @import("std");

/// One deleted token span `[start, end)` in the source snapshot's coordinate space.
pub const Hole = [2]u32;

/// Maximum disjoint deleted spans accepted in a single splice pass.
pub const max_holes: usize = 64;

/// Default contiguous anchor length required after each hole to resync reliably.
pub const default_min_anchor: u32 = 32;

/// Inkling-2-Mini safe tail margin: 1,024 (sliding window & rel-bias extent) + 3 (conv taps).
pub const inkling2_min_tail: u32 = 1027;

/// Maximum rightmost tail occurrences tried when the surviving tail repeats verbatim.
const max_tail_candidates: usize = 4;

pub const Plan = struct {
    holes_buf: [max_holes]Hole = undefined,
    holes_len: usize = 0,
    new_at: u32 = 0,
    deleted: u32 = 0,

    pub fn holes(self: *const Plan) []const Hole {
        return self.holes_buf[0..self.holes_len];
    }
};

/// Ring slot index for a surviving sliding-window row after shifting positions down by `delta`.
pub fn rotatedSlot(old_pos: u64, delta: u64, ring_size: u64) u64 {
    std.debug.assert(old_pos >= delta and ring_size > 0);
    return (old_pos - delta) % ring_size;
}

/// Detect delete-only disjoint holes ending <= K - min_tail with new_at < prompt.len (null on insert/subst/tail edit).
pub fn detect(
    kept: []const u32,
    prompt: []const u32,
    min_tail: u32,
    min_anchor: u32,
    allow_zero_delta: bool,
) ?Plan {
    if (min_tail == 0 or min_anchor == 0) return null;
    const k_len = kept.len;
    const tail_len: usize = min_tail;
    if (k_len < tail_len or prompt.len <= tail_len) return null;
    // Need new_at = tail_pos + tail_len < prompt.len and new_at <= k_len (< k_len unless allow_zero_delta).
    const max_new_at = @min(if (allow_zero_delta) k_len else k_len - 1, prompt.len - 1);
    if (max_new_at < tail_len) return null;

    const tail = kept[k_len - tail_len .. k_len];
    const last_tok = tail[tail_len - 1];
    const first_tok = tail[0];
    const mid_tok = tail[tail_len / 2];

    var tried: usize = 0;
    var pos: usize = max_new_at - tail_len;
    while (true) {
        if (prompt[pos + tail_len - 1] == last_tok and
            prompt[pos] == first_tok and
            prompt[pos + tail_len / 2] == mid_tok and
            std.mem.eql(u32, prompt[pos .. pos + tail_len], tail))
        {
            const new_at = pos + tail_len;
            if (alignPrefix(kept, prompt[0..new_at], tail_len, min_anchor, allow_zero_delta)) |plan| {
                return plan;
            }
            tried += 1;
            if (tried >= max_tail_candidates) return null;
        }
        if (pos == 0) break;
        pos -= 1;
    }
    return null;
}

fn alignPrefix(
    kept: []const u32,
    target: []const u32,
    tail_len: usize,
    min_anchor: u32,
    allow_zero_delta: bool,
) ?Plan {
    const k_len = kept.len;
    const new_at = target.len;
    if (new_at > k_len or new_at < tail_len) return null;
    const total_del = k_len - new_at;
    if (total_del == 0) {
        if (!allow_zero_delta) return null;
        if (!std.mem.eql(u32, kept, target)) return null;
        return .{ .holes_len = 0, .new_at = @intCast(new_at), .deleted = 0 };
    }

    const safe_end = k_len - tail_len;
    var plan: Plan = .{
        .new_at = @intCast(new_at),
        .deleted = @intCast(total_del),
    };
    var ki: usize = 0;
    var pi: usize = 0;
    var rem_del: usize = total_del;

    while (pi < new_at) {
        while (pi < new_at and ki < k_len and kept[ki] == target[pi]) {
            ki += 1;
            pi += 1;
        }
        if (pi == new_at) break;
        // Mismatch at (ki, pi): must be resolved strictly by deleting a span in `kept` ending <= safe_end.
        if (rem_del == 0 or plan.holes_len >= max_holes) return null;
        const max_next_ki = @min(ki + rem_del, safe_end);
        if (max_next_ki <= ki) return null;

        const anchor = @min(@as(usize, min_anchor), new_at - pi);
        if (anchor == 0) return null;
        const needle = target[pi .. pi + anchor];
        const n0 = needle[0];
        const n_last = needle[anchor - 1];

        var found: ?usize = null;
        var cand = ki + 1;
        while (cand <= max_next_ki) : (cand += 1) {
            if (cand + anchor > k_len) break;
            if (kept[cand] == n0 and kept[cand + anchor - 1] == n_last and
                std.mem.eql(u32, kept[cand .. cand + anchor], needle))
            {
                found = cand;
                break;
            }
        }
        const next_ki = found orelse return null;
        const skip = next_ki - ki;
        plan.holes_buf[plan.holes_len] = .{ @intCast(ki), @intCast(next_ki) };
        plan.holes_len += 1;
        rem_del -= skip;
        ki = next_ki;
    }

    if (ki != k_len or rem_del != 0 or plan.holes_len == 0) return null;
    // Sanity-verify every recorded hole is disjoint, strictly positive, and ends <= safe_end.
    var prev_end: u32 = 0;
    var sum_del: usize = 0;
    for (plan.holes()) |h| {
        if (h[0] < prev_end or h[1] <= h[0] or h[1] > safe_end) return null;
        sum_del += h[1] - h[0];
        prev_end = h[1];
    }
    if (sum_del != total_del) return null;
    return plan;
}

/// Zero-length no-op hole placed safely before the tail for bit-exact parity testing.
pub fn zeroHole(at: u32) [1]Hole {
    const mid = at / 2;
    return .{.{ mid, mid }};
}

fn makeDistinctTokens(a: std.mem.Allocator, n: usize, base: u32) ![]u32 {
    const out = try a.alloc(u32, n);
    for (out, 0..) |*t, i| t.* = base + @as(u32, @intCast(i));
    return out;
}

fn spliceTokens(a: std.mem.Allocator, kept: []const u32, holes: []const Hole, suffix: []const u32) ![]u32 {
    var out: std.ArrayList(u32) = .empty;
    errdefer out.deinit(a);
    var cur: usize = 0;
    for (holes) |h| {
        try out.appendSlice(a, kept[cur..h[0]]);
        cur = h[1];
    }
    try out.appendSlice(a, kept[cur..]);
    try out.appendSlice(a, suffix);
    return out.toOwnedSlice(a);
}

test "prompt_splice: detects single and multi-hole deletions with suffix and shorter compacted prompt" {
    const a = std.testing.allocator;
    const kept = try makeDistinctTokens(a, 4096, 100);
    defer a.free(kept);
    const suffix = [_]u32{ 990001, 990002, 990003, 990004, 990005 };

    // Single hole in the middle: compacted prompt (3501) is shorter than kept (4096).
    const h1 = [_]Hole{.{ 500, 1100 }};
    const p1 = try spliceTokens(a, kept, &h1, &suffix);
    defer a.free(p1);
    const plan1 = detect(kept, p1, inkling2_min_tail, default_min_anchor, false).?;
    try std.testing.expectEqual(@as(u32, 3496), plan1.new_at);
    try std.testing.expectEqual(@as(u32, 600), plan1.deleted);
    try std.testing.expectEqualSlices(Hole, &h1, plan1.holes());

    // Hole starting at index 0.
    const h0 = [_]Hole{.{ 0, 400 }};
    const p0 = try spliceTokens(a, kept, &h0, &suffix);
    defer a.free(p0);
    const plan0 = detect(kept, p0, inkling2_min_tail, default_min_anchor, false).?;
    try std.testing.expectEqual(@as(u32, 3696), plan0.new_at);
    try std.testing.expectEqualSlices(Hole, &h0, plan0.holes());

    // Multiple disjoint deleted spans.
    const hm = [_]Hole{ .{ 200, 550 }, .{ 900, 1400 }, .{ 2100, 2650 } };
    const pm = try spliceTokens(a, kept, &hm, &suffix);
    defer a.free(pm);
    const planm = detect(kept, pm, inkling2_min_tail, default_min_anchor, false).?;
    try std.testing.expectEqual(@as(u32, 4096 - 350 - 500 - 550), planm.new_at);
    try std.testing.expectEqual(@as(u32, 1400), planm.deleted);
    try std.testing.expectEqualSlices(Hole, &hm, planm.holes());
}

test "prompt_splice: boundary safety enforces strict tail >= 1027 and falls back for tail < 1027" {
    const a = std.testing.allocator;
    const kept = try makeDistinctTokens(a, 3000, 100);
    defer a.free(kept);
    const suffix = [_]u32{ 888001, 888002 };

    // Exact boundary: hole ends at 3000 - 1027 = 1973 -> surviving tail = 1027 -> MUST succeed.
    const ok_hole = [_]Hole{.{ 1500, 3000 - inkling2_min_tail }};
    const p_ok = try spliceTokens(a, kept, &ok_hole, &suffix);
    defer a.free(p_ok);
    const plan_ok = detect(kept, p_ok, inkling2_min_tail, default_min_anchor, false).?;
    try std.testing.expectEqualSlices(Hole, &ok_hole, plan_ok.holes());
    try std.testing.expectEqual(@as(u32, 3000 - (1973 - 1500)), plan_ok.new_at);

    // One token past boundary: surviving tail = 1026 < 1027 -> MUST fall back (null).
    const bad_hole = [_]Hole{.{ 1500, 3000 - (inkling2_min_tail - 1) }};
    const p_bad = try spliceTokens(a, kept, &bad_hole, &suffix);
    defer a.free(p_bad);
    try std.testing.expectEqual(@as(?Plan, null), detect(kept, p_bad, inkling2_min_tail, default_min_anchor, false));

    // No suffix token after spliced prefix (new_at == prompt.len) -> MUST fall back (null).
    const p_no_suffix = try spliceTokens(a, kept, &ok_hole, &.{});
    defer a.free(p_no_suffix);
    try std.testing.expectEqual(@as(?Plan, null), detect(kept, p_no_suffix, inkling2_min_tail, default_min_anchor, false));
}

test "prompt_splice: 0-length hole no-op behavior" {
    const a = std.testing.allocator;
    const kept = try makeDistinctTokens(a, 2048, 500);
    defer a.free(kept);
    const suffix = [_]u32{777001};
    const prompt = try spliceTokens(a, kept, &.{}, &suffix);
    defer a.free(prompt);

    // Disabled by default (exact prefix hit handles delta == 0).
    try std.testing.expectEqual(@as(?Plan, null), detect(kept, prompt, inkling2_min_tail, default_min_anchor, false));

    // Allowed when explicitly requested for 0-length hole parity testing.
    const zero_plan = detect(kept, prompt, inkling2_min_tail, default_min_anchor, true).?;
    try std.testing.expectEqual(@as(u32, 2048), zero_plan.new_at);
    try std.testing.expectEqual(@as(u32, 0), zero_plan.deleted);
    try std.testing.expectEqual(@as(usize, 0), zero_plan.holes().len);
    const zh = zeroHole(2048);
    try std.testing.expectEqual(@as(u32, 1024), zh[0][0]);
    try std.testing.expectEqual(@as(u32, 1024), zh[0][1]);
}

test "prompt_splice: rejects insertions, substitutions, and mixed delete+insert edits" {
    const a = std.testing.allocator;
    const kept = try makeDistinctTokens(a, 3000, 100);
    defer a.free(kept);
    const suffix = [_]u32{ 900001, 900002 };

    // Pure insertion in prefix.
    var inserted: std.ArrayList(u32) = .empty;
    defer inserted.deinit(a);
    try inserted.appendSlice(a, kept[0..500]);
    try inserted.appendSlice(a, &.{ 555555, 555556 });
    try inserted.appendSlice(a, kept[500..]);
    try inserted.appendSlice(a, &suffix);
    try std.testing.expectEqual(@as(?Plan, null), detect(kept, inserted.items, inkling2_min_tail, default_min_anchor, false));

    // Substitution in prefix.
    const subst = try spliceTokens(a, kept, &.{}, &suffix);
    defer a.free(subst);
    subst[600] = 999999;
    try std.testing.expectEqual(@as(?Plan, null), detect(kept, subst, inkling2_min_tail, default_min_anchor, false));

    // Deletion plus inserted marker: net shorter, MUST reject.
    var elided: std.ArrayList(u32) = .empty;
    defer elided.deinit(a);
    try elided.appendSlice(a, kept[0..500]);
    try elided.appendSlice(a, &.{ 444441, 444442, 444443 });
    try elided.appendSlice(a, kept[1000..]);
    try elided.appendSlice(a, &suffix);
    try std.testing.expectEqual(@as(?Plan, null), detect(kept, elided.items, inkling2_min_tail, default_min_anchor, false));
}

test "prompt_splice: sliding ring phase math preserves relative distance mod ring_size" {
    const ring: u64 = 2048; // Inkling-2-Mini sliding_ring
    const old_at: u64 = 15360;
    const delta: u64 = 1739; // Non-power-of-two, non-grid-aligned deletion
    const new_at = old_at - delta;
    // Every surviving sliding row at distance d in 1..1023 before old_at lands at (new_at - d) % ring.
    for (1..1024) |d| {
        const old_pos = old_at - d;
        const expected = (new_at - d) % ring;
        try std.testing.expectEqual(expected, rotatedSlot(old_pos, delta, ring));
    }
    // 0-length hole leaves every ring slot unchanged.
    for (1..1024) |d| {
        const old_pos = old_at - d;
        try std.testing.expectEqual(old_pos % ring, rotatedSlot(old_pos, 0, ring));
    }
}
