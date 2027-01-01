//! One optional state inside the last user message, without adding a prompt chunk or displacing its other marks.
const std = @import("std");
const pc = @import("prompt_cache.zig");
const cuts = @import("prompt_cuts.zig");
const modes = @import("cache_modes.zig");

/// Leave this many tokens outside the snapshot's key for a replacement question and the template's closing text.
pub const QUESTION_TOKENS: u32 = 2048;
/// Short messages keep the existing endpoint/rewind policy and pay no additional copy.
pub const MIN_MESSAGE_TOKENS: u32 = 8192;

/// Latest existing cold cut; supplied turn cuts win only where the family already cuts its cold pass there.
pub fn cut(r: pc.Rules, len: usize, from: u32, end: u32, user: u32, starts: []const u32, spans: []const modes.Span, marks: []const u32) u32 {
    if (user == 0 or end > len or end <= user or end - user < MIN_MESSAGE_TOKENS) return 0;
    return boundary(r, len, from, user, starts, spans, marks, end -| QUESTION_TOKENS -| r.lookahead);
}

fn boundary(r: pc.Rules, len: usize, from: u32, user: u32, starts: []const u32, spans: []const modes.Span, marks: []const u32, limit: u32) u32 {
    var at: u32 = 0;
    if (r.planned) {
        at = if (starts.len == 0 and r.grid > 0) limit - limit % r.grid else cuts.floorStart(starts, limit);
    } else if (!r.chunk_marks) {
        // A tap bank can keep marks without splitting. Request starts end chunks in both bank and fallback paths.
        at = if (r.chunk_starts) cuts.floorStart(starts, limit) else 0;
    } else if (r.chunk > 0) {
        var anchor = from;
        for (marks) |m| if (m > anchor and m <= limit) {
            anchor = m;
        };
        at = cuts.chunkEnd(r.chunk, anchor, limit, len, if (r.chunk_starts) starts else &.{}, if (r.chunk_starts) spans else &.{});
    }
    return if (at > user and at > from and at < len and at <= limit) at else 0;
}

pub fn same(s: *const pc.Store, e: *const pc.Entry, prompt: []const u32, at: u32, lookahead: u32, spans: []const modes.Span) bool {
    return !e.expired and e.salt == s.salt and e.at == at and e.tokens.len == @as(usize, at) + lookahead and
        e.tokens.len <= prompt.len and std.mem.eql(u32, e.tokens, prompt[0..e.tokens.len]) and
        modes.equal(e.decode_spans, spans, at) and @import("cache_images.zig").matches(s, e);
}

pub const LegacyCredit = enum { first_existing, prospective };

/// The one existing physical image credited to each prospective logical checkpoint.
pub const Credits = struct {
    entries: std.ArrayList(*pc.Entry) = .empty,
    bytes: u64 = 0,
    physical: bool = false,
    store: ?*const pc.Store = null,
    prompt: []const u32 = &.{},
    required: []const u32 = &.{},
    spans: []const modes.Span = &.{},

    pub fn deinit(c: *Credits, a: std.mem.Allocator) void {
        c.entries.deinit(a);
        c.* = .{};
    }

    pub fn includes(c: *const Credits, e: *const pc.Entry) bool {
        if (c.physical) return std.mem.indexOfScalar(*pc.Entry, c.entries.items, @constCast(e)) != null;
        const s = c.store orelse return false;
        for (c.required) |at| if (same(s, e, c.prompt, at, s.rules.lookahead, c.spans)) return true;
        return false;
    }
};

/// Price prospective marks and any additional borrowed images still kept alive.
pub fn creditRequired(
    s: *pc.Store,
    a: std.mem.Allocator,
    prompt: []const u32,
    required: []const u32,
    spans: []const modes.Span,
    legacy: LegacyCredit,
    restored: ?*pc.Entry,
) !Credits {
    var out: Credits = .{ .physical = s.representationAware(), .store = s, .prompt = prompt, .required = required, .spans = spans };
    errdefer out.deinit(a);
    for (required) |at| {
        var bytes = s.family.vtable.bytes(s.family.ptr, at);
        if (out.physical) {
            var selected: ?*pc.Entry = null;
            var selected_priority: u8 = std.math.maxInt(u8);
            for (s.entries.items) |e| {
                if (!same(s, e, prompt, at, s.rules.lookahead, spans) or
                    !s.representationSufficientFor(e, at, s.draft_query)) continue;
                const candidate_priority: u8 = if (e == restored or e.borrowers > 0)
                    0
                else if (s.reservation_guard) |guard|
                    if (guard.protects(s, e)) 1 else 2
                else
                    2;
                if (selected == null or candidate_priority < selected_priority or
                    (candidate_priority == selected_priority and e.bytes < selected.?.bytes))
                {
                    selected = e;
                    selected_priority = candidate_priority;
                }
            }
            if (selected) |e| {
                bytes = @max(bytes, e.bytes);
                try out.entries.append(a, e);
            }
        } else if (legacy == .first_existing) {
            // Preserve the pre-representation-aware accounting and its first-match rule.
            for (s.entries.items) |e| if (same(s, e, prompt, at, s.rules.lookahead, spans)) {
                bytes = @max(bytes, e.bytes);
                break;
            };
        }
        out.bytes +|= bytes;
    }
    return out;
}

/// Takes ownership of marks only on success. Endpoint, rewind, other marks and outstanding borrows have priority.
pub fn add(s: *pc.Store, a: std.mem.Allocator, prompt: []const u32, from: u32, end: u32, user: u32, starts: []const u32, spans: []const modes.Span, marks: []const u32, endpoint: u32, endpoint_bytes: u64, restored: ?*pc.Entry) ![]const u32 {
    var at = cut(s.rules, prompt.len, from, end, user, starts, spans, marks);
    if (at == 0 or s.hold) return marks;
    if (s.rules.edit_cache orelse false) {
        if (editLimit(s, prompt, from, user, at, spans)) |limit| {
            const earlier = boundary(s.rules, prompt.len, from, user, starts, spans, marks, limit);
            if (earlier > 0 and s.usable(earlier, starts) and wellSpaced(s.rules.min_gap, earlier, from, marks)) at = earlier;
        }
    }
    if (std.mem.indexOfScalar(u32, marks, at) != null) return marks;
    var required: std.ArrayList(u32) = .empty;
    defer required.deinit(a);
    try required.appendSlice(a, marks);
    for ([_]u32{ if (endpoint_bytes > 0 and endpoint_bytes <= s.budget) endpoint else 0, s.active_rewind_at }) |p| {
        if (p > 0 and std.mem.indexOfScalar(u32, required.items, p) == null) try required.append(a, p);
    }
    var credits = try creditRequired(s, a, prompt, required.items, spans, .first_existing, restored);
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
    const bytes = s.family.vtable.bytes(s.family.ptr, at);
    if (used > s.budget or bytes > s.budget - used or slots >= s.most) return marks;
    const out = try a.alloc(u32, marks.len + 1);
    @memcpy(out[0..marks.len], marks);
    out[marks.len] = at;
    std.mem.sort(u32, out, {}, std.sort.asc(u32));
    a.free(marks);
    return out;
}

// An earlier edit guides placement only. The store still checks every token and the full state identity on restore.
fn editLimit(s: *const pc.Store, prompt: []const u32, from: u32, user: u32, at: u32, spans: []const modes.Span) ?u32 {
    const n = @as(usize, at) + s.rules.lookahead;
    var remaining: usize = 8;
    var best: ?u32 = null;
    for (s.by_position.items) |e| {
        if (e.at < at or remaining == 0) break;
        if (e.expired or e.salt != s.salt or e.tokens.len < n or !@import("cache_images.zig").matches(s, e)) continue;
        remaining -= 1;
        const diff = std.mem.indexOfDiff(u32, e.tokens[0..n], prompt[0..n]) orelse return null;
        const limit: u32 = @intCast(diff -| s.rules.lookahead);
        if (limit <= @max(from, user) or !modes.equal(e.decode_spans, spans, limit)) continue;
        best = @max(best orelse 0, limit);
    }
    return best;
}

fn wellSpaced(gap: u32, at: u32, from: u32, marks: []const u32) bool {
    if (at -| from < gap) return false;
    for (marks) |m| if (@max(at, m) - @min(at, m) < @max(1, gap)) return false;
    return true;
}
