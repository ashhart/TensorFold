//! A nonowning snapshot index: longest positions first, equal positions in the owner's insertion order.
const std = @import("std");
const pc = @import("prompt_cache.zig");
const modes = @import("cache_modes.zig");
const splice = @import("prompt_cache_splice.zig");
const cuts = @import("prompt_cuts.zig");
const images = @import("cache_images.zig");

/// The request's chunk start at or before `at`, or the family's grid when starts are absent.
pub fn startAt(s: *const pc.Store, starts: []const u32, at: u32) u32 {
    if (starts.len == 0 and s.rules.grid > 0) return at - at % s.rules.grid;
    return cuts.floorStart(starts, at);
}

/// The latest matching state at or under `at` within the family's minimum gap.
pub fn keptNear(s: *pc.Store, prompt: []const u32, starts: []const u32, spans: []const modes.Span, at: u32) ?u32 {
    var best: ?u32 = null;
    for (s.entries.items) |e| {
        if (e.expired or e.salt != s.salt or !s.draftCompatible(e) or e.at > at or at - e.at >= s.rules.min_gap or e.tokens.len > prompt.len or !s.usable(e.at, starts)) continue;
        if (!std.mem.eql(u32, prompt[0..e.tokens.len], e.tokens) or !modes.equal(e.decode_spans, spans, e.at) or !images.matches(s, e)) continue;
        if (best == null or e.at > best.?) best = e.at;
    }
    return best;
}

/// Whether a state kept by another pass at `at` would serve this request as `find` does.
pub fn wouldServe(s: *const pc.Store, prompt: []const u32, starts: []const u32, spans: []const modes.Span, kept: []const u32, kept_spans: []const modes.Span, at: u32) bool {
    const n = @as(usize, at) + s.rules.lookahead;
    if (at >= prompt.len or n > prompt.len or n > kept.len or !s.usable(at, starts)) return false;
    return std.mem.eql(u32, prompt[0..n], kept[0..n]) and modes.equal(kept_spans, spans, at);
}

/// The longest kept token prefix with matching canonical spans through its position, leaving at least one row.
pub fn find(s: *pc.Store, prompt: []const u32, starts: []const u32, spans: []const modes.Span) ?*pc.Entry {
    return findFor(s, prompt, starts, spans, s.draft_query);
}

/// `find` with the request's drafter requirement supplied by the caller, outside lookup's temporary scope.
pub fn findFor(s: *pc.Store, prompt: []const u32, starts: []const u32, spans: []const modes.Span, drafted: bool) ?*pc.Entry {
    std.debug.assert(s.by_position.items.len == s.entries.items.len); // add and Store.remove keep them equal
    for (s.by_position.items[below(s, prompt.len)..]) |e| { // longest first: the first match is the scan's winner
        if (e.expired or e.salt != s.salt or e.tokens.len == 0 or !s.draftCompatibleFor(e, drafted) or e.tokens.len > prompt.len or e.at >= prompt.len) continue;
        const n = e.tokens.len;
        if (prompt[n - 1] != e.tokens[n - 1] or !splice.usableEntry(s, e, starts)) continue;
        if (!std.mem.eql(u32, prompt[0..n], e.tokens)) continue;
        if (!modes.equal(e.decode_spans, spans, e.at) or !images.matches(s, e)) continue;
        return e;
    }
    return null;
}

/// Publish in both containers only after both allocations succeed; the caller owns `entry` on failure.
pub fn add(s: *pc.Store, entry: *pc.Entry) !void {
    try s.entries.ensureUnusedCapacity(s.gpa, 1);
    try s.by_position.ensureUnusedCapacity(s.gpa, 1);
    s.entries.appendAssumeCapacity(entry);
    s.serials += 1; // every entry the store holds is named by its own serial, never 0 (Store.reborrow)
    entry.serial = s.serials;
    s.by_position.insertAssumeCapacity(below(s, entry.at), entry); // after every state as long: insertion order
}

/// Remove the nonowning pointer before its owner can be freed; no allocation or backend operation.
pub fn remove(s: *pc.Store, entry: *pc.Entry) void {
    const at = std.mem.indexOfScalar(*pc.Entry, s.by_position.items, entry) orelse unreachable;
    _ = s.by_position.orderedRemove(at);
}

/// The first index whose state is shorter than `at` rows: every state ahead of it is at least that long.
fn below(s: *const pc.Store, at: usize) usize {
    var lo: usize = 0;
    var hi = s.by_position.items.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (s.by_position.items[mid].at >= at) lo = mid + 1 else hi = mid;
    }
    return lo;
}
