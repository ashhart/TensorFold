//! A bounded ladder of intermediate checkpoints under the history: a later, compacted prompt resumes inside its prefix.
const std = @import("std");
const pc = @import("prompt_cache.zig");
const modes = @import("cache_modes.zig");
const interior = @import("prompt_interior.zig");
const Allocator = std.mem.Allocator;
pub const Plan = struct { marks: []const u32, replacement: ?u32 = null };

/// Whether `at` belongs to the ladder: a power-of-two multiple of its spacing, under the prompt's history.
pub fn is(r: pc.Rules, prompt_len: usize, at: u32) bool {
    if (r.intermediate == 0 or r.intermediate_most == 0 or prompt_len < r.intermediate_min or at < r.intermediate_min) return false;
    if (at >= prompt_len or at % r.intermediate != 0) return false;
    return std.math.isPowerOfTwo(at / r.intermediate);
}

/// The largest `intermediate_most` ladder positions below `history`, ascending, away from `from` and `marks`.
pub fn cuts(a: Allocator, r: pc.Rules, prompt_len: usize, history: u32, from: u32, marks: []const u32) ![]u32 {
    if (r.intermediate == 0 or r.intermediate_most == 0 or prompt_len < r.intermediate_min or history == 0) return a.alloc(u32, 0);
    var all: std.ArrayList(u32) = .empty;
    defer all.deinit(a);
    var at = r.intermediate;
    while (at < history) {
        const outside = at < r.intermediate_min or at <= from or at + r.lookahead > prompt_len or history - at < r.min_gap;
        var skip = outside;
        if (!skip) skip = std.mem.indexOfScalar(u32, marks, at) != null;
        if (!skip) skip = for (marks) |m| {
            if (@max(m, at) - @min(m, at) < r.min_gap) break true;
        } else false;
        if (!skip) try all.append(a, at);
        if (at > history / 2) break;
        at *= 2;
    }
    if (all.items.len <= @as(usize, r.intermediate_most)) return all.toOwnedSlice(a);
    const first = all.items.len - r.intermediate_most;
    const out = try a.dupe(u32, all.items[first..]);
    return out;
}

/// Append the ladder's marks that fit beside the endpoint, rewind and existing marks; a new slice in `a`.
pub fn add(
    s: *pc.Store,
    a: Allocator,
    prompt: []const u32,
    from: u32,
    history: u32,
    starts: []const u32,
    spans: []const modes.Span,
    marks: []const u32,
    endpoint: u32,
    endpoint_bytes: u64,
    restored: ?*pc.Entry,
) !Plan {
    if (s.hold) return .{ .marks = marks };
    // Only a drafted lookup with a target-only endpoint gives a fitting full rung priority.
    const replace_endpoint = endpoint_bytes > 0 and s.draft_query and s.representationAware() and !s.draftableAt(endpoint, true);
    if (endpoint_bytes > s.budget and !replace_endpoint) return .{ .marks = marks };
    var filtered: std.ArrayList(u32) = .empty;
    defer filtered.deinit(a);
    if (replace_endpoint) for (marks) |at| {
        // Reserve the space for a full replacement before considering target-only marks.
        if (at != endpoint and s.draftableAt(at, true)) try filtered.append(a, at);
    };
    const base_marks = if (replace_endpoint) filtered.items else marks;
    const candidates = try cuts(a, s.rules, prompt.len, history, from, base_marks);
    defer a.free(candidates);
    if (candidates.len == 0) return .{ .marks = marks, .replacement = if (replace_endpoint) replacementAt(s, base_marks, from, endpoint, starts) else null };
    var required: std.ArrayList(u32) = .empty;
    defer required.deinit(a);
    try required.appendSlice(a, base_marks);
    const rewind = if (replace_endpoint and s.active_rewind_at == endpoint) 0 else s.active_rewind_at;
    for ([_]u32{ if (!replace_endpoint and endpoint_bytes > 0 and endpoint_bytes <= s.budget) endpoint else 0, rewind }) |p| {
        if (p > 0 and std.mem.indexOfScalar(u32, required.items, p) == null) try required.append(a, p);
    }
    var credits = try interior.creditRequired(s, a, prompt, required.items, spans, .first_existing, restored);
    defer credits.deinit(a);
    var used = credits.bytes;
    var slots: usize = required.items.len;
    // Other in-flight restores cannot be evicted. The current restore has not been borrowed by lookup yet.
    for (s.entries.items) |e| if (e.borrowers > 0 or e == restored) {
        if (!credits.includes(e)) {
            used +|= e.bytes;
            slots +|= 1;
        }
    };
    // A family without trim owns its spare storage until it reuses it; conservative admission leaves it charged.
    if (s.family.vtable.trim == null) used +|= s.spare();
    var added: usize = 0;
    var replacement = if (replace_endpoint) replacementAt(s, base_marks, from, endpoint, starts) else null;
    var out: std.ArrayList(u32) = .empty;
    defer out.deinit(a);
    try out.appendSlice(a, base_marks);
    for (0..candidates.len) |i| {
        // When replacing an incompatible endpoint, keep the closest usable checkpoint first.
        const at = if (replace_endpoint) candidates[candidates.len - 1 - i] else candidates[i];
        if (added == @as(usize, s.rules.intermediate_most) or slots >= s.most) break;
        if (!s.usable(at, starts)) continue;
        if (replace_endpoint and !s.draftableAt(at, true)) continue;
        const bytes = s.family.vtable.bytes(s.family.ptr, at);
        if (used > s.budget or bytes > s.budget - used) continue;
        try out.append(a, at);
        if (replace_endpoint and (replacement == null or at > replacement.?)) replacement = at;
        used +|= bytes;
        slots +|= 1;
        added += 1;
    }
    if (added == 0) return .{ .marks = marks, .replacement = replacement };
    std.mem.sort(u32, out.items, {}, std.sort.asc(u32));
    const kept = try out.toOwnedSlice(a);
    a.free(marks);
    return .{ .marks = kept, .replacement = replacement };
}

/// The deepest already planned compatible state before a target-only endpoint.
fn replacementAt(s: *const pc.Store, marks: []const u32, from: u32, endpoint: u32, starts: []const u32) ?u32 {
    var best: ?u32 = null;
    for (marks) |at| {
        if (at <= from or at >= endpoint or !s.usable(at, starts) or !s.draftableAt(at, true)) continue;
        if (best == null or at > best.?) best = at;
    }
    return best;
}
