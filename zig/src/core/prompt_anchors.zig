//! Pre-reasoning and mutated-trailing-turn complete-message prefix anchors with uneconomical-split deferral.
const std = @import("std");
const Allocator = std.mem.Allocator;
const pc = @import("prompt_cache.zig");
const modes = @import("cache_modes.zig");
const interior = @import("prompt_interior.zig");
const forks = @import("prompt_cache_fork.zig");
const policy = @import("prompt_cache_policy.zig");

/// Applies environment defaults for message starts and lossless KV compression when a store opens.
pub fn configureRules(r: pc.Rules) pc.Rules {
    var out = @import("prompt_message_starts.zig").configured(r);
    out.lossless_compress = @import("prompt_cache_compress.zig").enabledFromEnv(out.lossless_compress);
    return out;
}

/// Clears per-lookup anchor, fork and reasoning-marker state on store reset.
pub fn reset(s: *pc.Store) void {
    s.reasoning_open_at = 0;
    s.reasoning_open_token = null;
    s.active_anchor_at = 0;
    s.active_anchor_key = 0;
    s.anchor_used_msg_slot = false;
    s.deferred_anchor_at = 0;
    s.active_fork_at = 0;
    s.active_fork_key = 0;
}

/// Releases all owned Store allocations, including the optional lossless RAM compression adapter.
pub fn deinitStore(s: *pc.Store) void {
    if (s.disk) |r| pc.rows.write.stop(r, pc.rows.write.nowNs());
    for (s.entries.items) |e| s.free(e);
    if (s.ram_compress) |rc| {
        s.gpa.destroy(rc);
        s.ram_compress = null;
    }
    s.entries.deinit(s.gpa);
    s.by_position.deinit(s.gpa);
    s.shared_keys.deinit(s.gpa);
    s.repeat_log.deinit(s.gpa);
    s.held = 0;
    if (s.confidential_keep) @import("prompt_cache_lifetime.zig").forgetGone(s);
}

/// A half-made recalled entry undone (`saved` once read); the lookup goes on with `have`.
pub fn dropRecalled(s: *pc.Store, e: *pc.Entry, have: ?*pc.Entry, saved: bool) ?*pc.Entry {
    if (saved) s.family.vtable.drop(s.family.ptr, e.saved);
    @import("prompt_cache_lifetime.zig").freeTokens(s, e.tokens);
    @import("prompt_cache_lifetime.zig").freeTokens(s, e.last);
    s.gpa.destroy(e);
    return have;
}

/// Whether this lookup's rewind prefix came up recently, then remember it as the newest (a repeat moves up).
pub fn noteRewind(s: *pc.Store) void {
    const key = s.active_rewind_key;
    s.active_rewind_repeat = false;
    if (key == 0) return;
    const seen = std.mem.indexOfScalar(u64, &s.recent_rewinds, key);
    s.active_rewind_repeat = seen != null;
    if (seen) |i| s.recent_rewinds[i] = 0;
    s.recent_rewinds[s.recent_next] = key;
    s.recent_next = @intCast((s.recent_next + 1) % s.recent_rewinds.len);
}

/// Greatest complete-message boundary in `messages` at or before `limit` (0 when none).
pub fn floorMessageStart(messages: []const u32, limit: u32) u32 {
    var best: u32 = 0;
    for (messages) |m| if (m > 0 and m <= limit and m > best) {
        best = m;
    };
    return best;
}

/// Token index of the latest reasoning-opening marker at or past `from` (0 when none).
pub fn findReasoningOpen(s: *const pc.Store, prompt: []const u32, from: u32) u32 {
    if (s.reasoning_open_at > 0 and s.reasoning_open_at < prompt.len) return s.reasoning_open_at;
    if (prompt.len == 0) return 0;
    if (s.rules.reasoning_open_tokens.len == 0 and s.reasoning_open_token == null) return 0;
    var i: usize = prompt.len;
    while (i > from) {
        i -= 1;
        if (s.reasoning_open_token) |tok| if (prompt[i] == tok) return if (i > 0) @intCast(i) else 0;
        if (std.mem.indexOfScalar(u32, s.rules.reasoning_open_tokens, prompt[i]) != null) {
            return if (i > 0) @intCast(i) else 0;
        }
    }
    return 0;
}

/// Complete-message boundary strictly before the reasoning header at `open_at`, honoring history, lookahead and grid.
pub fn preReasoningBoundary(s: *const pc.Store, open_at: u32, history: u32, starts: []const u32) u32 {
    if (open_at == 0) return 0;
    const max_pos = open_at -| s.rules.lookahead;
    if (max_pos == 0) return 0;
    var at = floorMessageStart(s.message_starts, max_pos);
    if (history > 0 and history <= max_pos and history > at) at = history;
    if (at == 0) at = max_pos;
    if (s.rules.planned) {
        at = if (starts.len == 0 and s.rules.grid > 0) at - at % s.rules.grid else @import("prompt_cuts.zig").floorStart(starts, at);
    }
    return at;
}

/// Minimum marginal new prefill tokens required to justify paying an extra interior split+copy at `at`.
pub fn splitCopyCost(r: pc.Rules, at: u32) u32 {
    const floor = if (r.min_interior_split_gain > 0) r.min_interior_split_gain else r.min_gap;
    const copy_cost: u32 = @intCast((@as(u64, at) * @as(u64, r.split_copy_cost_permille)) / 1000);
    return @max(floor, copy_cost);
}

/// True when marginal new prefill (`at - from`) covers the split+copy cost, or on a cold pre-reasoning anchor.
pub fn isEconomicalSplit(r: pc.Rules, from: u32, at: u32, is_pre_reasoning: bool) bool {
    if (at <= from) return false;
    const gain = at - from;
    if (from == 0 and is_pre_reasoning and r.min_interior_split_gain == 0) return true;
    return gain >= splitCopyCost(r, at);
}

fn tagExistingAnchor(s: *pc.Store, prompt: []const u32, at: u32, spans: []const modes.Span) bool {
    if (at == 0 or @as(usize, at) + s.rules.lookahead > prompt.len) return false;
    var found = false;
    for (s.entries.items) |kept| {
        if (kept.salt != s.salt) continue;
        if (interior.same(s, kept, prompt, at, s.rules.lookahead, spans)) {
            kept.anchor = true;
            found = true;
        }
    }
    return found;
}

const Candidate = struct {
    at: u32 = 0,
    is_pre_reasoning: bool = false,
    from_message_start: bool = false,
};

fn detectCandidate(
    s: *const pc.Store,
    prompt: []const u32,
    from: u32,
    history: u32,
    starts: []const u32,
    previous: []const u32,
) Candidate {
    const open_at = findReasoningOpen(s, prompt, from);
    if (open_at > 0) {
        if (s.rules.reasoning_strip_preserves_prefix and history > 0 and history <= open_at) {
            return .{};
        }
        const at = preReasoningBoundary(s, open_at, history, starts);
        if (at > 0 and at < prompt.len and @as(usize, at) + s.rules.lookahead <= prompt.len and s.usable(at, starts)) {
            const from_msg = std.mem.indexOfScalar(u32, s.message_starts, at) != null;
            return .{ .at = at, .is_pre_reasoning = true, .from_message_start = from_msg };
        }
    }
    if (s.message_starts.len == 0) return .{};
    const kept = if (previous.len > 0) previous else forks.longestShared(pc.Entry, s.entries.items, prompt, s.salt);
    if (kept.len == 0) return .{};
    const part: u32 = @intCast(std.mem.indexOfDiff(u32, kept, prompt) orelse @min(kept.len, prompt.len));
    if (part == 0 or part >= kept.len or part >= prompt.len) return .{};
    if (history > 0 and part >= history) return .{};
    const max_pos = part -| s.rules.lookahead;
    var at = floorMessageStart(s.message_starts, max_pos);
    if (at == 0) return .{};
    if (s.rules.planned) {
        at = if (starts.len == 0 and s.rules.grid > 0) at - at % s.rules.grid else @import("prompt_cuts.zig").floorStart(starts, at);
    }
    if (at == 0 or at >= prompt.len or @as(usize, at) + s.rules.lookahead > prompt.len or !s.usable(at, starts)) return .{};
    return .{ .at = at, .is_pre_reasoning = false, .from_message_start = std.mem.indexOfScalar(u32, s.message_starts, at) != null };
}

/// Adds or tags a pre-reasoning or mutated-turn complete-message anchor without double-charging split allowance.
pub fn add(
    s: *pc.Store,
    a: Allocator,
    prompt: []const u32,
    born: u32,
    from: u32,
    history: u32,
    starts: []const u32,
    spans: []const modes.Span,
    marks: []const u32,
    endpoint: u32,
    endpoint_bytes: u64,
    restored: ?*pc.Entry,
    previous: []const u32,
) ![]const u32 {
    s.active_anchor_at = 0;
    s.active_anchor_key = 0;
    s.anchor_used_msg_slot = false;
    s.deferred_anchor_at = 0;
    if (s.hold) return marks;
    const cand = detectCandidate(s, prompt, from, history, starts, previous);
    if (cand.at == 0) return marks;
    const at = cand.at;
    s.active_anchor_at = at;
    s.active_anchor_key = pc.Store.sharedKey(prompt[0 .. at + s.rules.lookahead]);
    if (tagExistingAnchor(s, prompt, at, spans)) return marks;
    if (at <= from) return marks;
    if (std.mem.indexOfScalar(u32, marks, at) != null) return marks;
    if (!isEconomicalSplit(s.rules, from, at, cand.is_pre_reasoning)) {
        s.deferred_splits += 1;
        s.deferred_anchor_at = at;
        if (from > 0) {
            s.active_anchor_at = from;
            s.active_anchor_key = pc.Store.sharedKey(prompt[0 .. from + s.rules.lookahead]);
            _ = tagExistingAnchor(s, prompt, from, spans);
        }
        return marks;
    }
    if (endpoint_bytes > 0 and endpoint_bytes > s.budget) return marks;
    var required: std.ArrayList(u32) = .empty;
    defer required.deinit(a);
    try required.appendSlice(a, marks);
    for ([_]u32{ if (endpoint_bytes > 0) endpoint else 0, s.active_rewind_at }) |p| {
        if (p > 0 and std.mem.indexOfScalar(u32, required.items, p) == null) try required.append(a, p);
    }
    var used: u64 = 0;
    var slots: usize = required.items.len;
    for (required.items) |p| {
        var bytes = s.family.vtable.bytes(s.family.ptr, p);
        for (s.entries.items) |e| if (interior.same(s, e, prompt, p, s.rules.lookahead, spans)) {
            bytes = @max(bytes, e.bytes);
            break;
        };
        used +|= bytes;
    }
    for (s.entries.items) |e| {
        if (e.expired) continue;
        const included = for (required.items) |p| {
            if (interior.same(s, e, prompt, p, s.rules.lookahead, spans)) break true;
        } else false;
        if (included) continue;
        const protected = if (s.reservation_guard) |g| g.protects(s, e) else false;
        if (e.borrowers == 0 and e != restored and !protected and policy.redundant(s, e, prompt, born)) continue;
        used +|= e.bytes;
        slots +|= 1;
    }
    if (s.family.vtable.trim == null) used +|= s.spare();
    const bytes = s.family.vtable.bytes(s.family.ptr, at);
    if (used > s.budget or bytes > s.budget - used or slots >= s.most) return marks;
    const out = try a.alloc(u32, marks.len + 1);
    @memcpy(out[0..marks.len], marks);
    out[marks.len] = at;
    std.mem.sort(u32, out, {}, std.sort.asc(u32));
    s.anchor_used_msg_slot = cand.from_message_start and at != endpoint and at != s.active_rewind_at;
    a.free(marks);
    return out;
}
