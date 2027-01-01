//! Why a prompt resumed no further (#3686): one reason a request, decided after the store chose, reading only.
const std = @import("std");
const lanes = @import("lanes");
const pc = @import("prompt_cache.zig");
const modes = @import("cache_modes.zig");
const images = @import("cache_images.zig");

/// One reason a request; the lanes backend's same names, so a backend can report them (#3686).
pub const Reason = lanes.why.Reason;
pub const reasons = lanes.why.reasons;
pub const SLACK = lanes.why.SLACK;
pub const Why = lanes.why.Why;

/// The states removed or refused lately, oldest overwritten: a later miss names them instead of `cold`.
pub const Gone = struct {
    recs: [SIZE]Rec = @splat(.{}),
    next: u8 = 0,
    pub const SIZE = 64;
    pub const Rec = struct { key: u64 = 0, n: u32 = 0, at: u32 = 0, last: u32 = 0, mid: u32 = 0, reason: Reason = .cold };

    /// `tokens` (a state's, through its lookahead) at `at` went for `reason`; the same state again only renames it.
    pub fn note(g: *Gone, tokens: []const u32, at: u32, key: u64, reason: Reason) void {
        if (tokens.len == 0) return;
        for (&g.recs) |*r| if (r.n == tokens.len and r.at == at and r.key == key) {
            r.reason = reason;
            return;
        };
        g.recs[g.next] = .{ .key = key, .n = @intCast(tokens.len), .at = at, .last = tokens[tokens.len - 1], .mid = tokens[tokens.len / 2], .reason = reason };
        g.next = @intCast((@as(usize, g.next) + 1) % SIZE);
    }

    /// The deepest record past `from` on `prompt`'s token path; two tokens filter before any hash.
    pub fn match(g: *const Gone, s: *const pc.Store, prompt: []const u32, from: u32, spans: []const modes.Span) ?Rec {
        var best: ?Rec = null;
        for (g.recs) |r| {
            if (r.n == 0 or r.at <= from or r.n > prompt.len or (best != null and r.at <= best.?.at)) continue;
            if (prompt[r.n - 1] != r.last or prompt[r.n / 2] != r.mid or queryKey(s, prompt[0..r.n], r.at, spans) != r.key) continue;
            best = r;
        }
        return best;
    }
};

/// A kept state's key includes every field the exact reuse match reads.
pub fn entryKey(e: *const pc.Entry) u64 {
    return namespaceKey(e.tokens, e.at, e.image_frame, e.salt, e.decode_spans, e.images);
}

/// The scoped query key uses spans through the state and images through its lookahead tokens.
pub fn queryKey(s: *const pc.Store, tokens: []const u32, at: u32, spans: []const modes.Span) u64 {
    return namespaceKey(tokens, at, s.image_frame, s.salt, spans, s.image_query orelse &.{});
}

fn namespaceKey(tokens: []const u32, at: u32, frame: u32, salt: ?u64, spans: []const modes.Span, pictures: anytype) u64 {
    var h = std.hash.Wyhash.init(frame);
    h.update(std.mem.asBytes(&@as(u8, @intFromBool(salt != null))));
    if (salt) |value| h.update(std.mem.asBytes(&value));
    h.update(std.mem.sliceAsBytes(tokens));
    var count: u32 = 0;
    for (spans) |span| count += @intFromBool(span[0] < at);
    h.update(std.mem.asBytes(&count));
    for (spans) |span| if (span[0] < at) {
        const clipped: modes.Span = .{ span[0], @min(span[1], at) };
        h.update(std.mem.asBytes(&clipped));
    };
    count = 0;
    for (pictures) |i| count += @intFromBool(i.at < tokens.len);
    h.update(std.mem.asBytes(&count));
    for (pictures) |i| if (i.at < tokens.len) {
        h.update(std.mem.asBytes(&i.at));
        h.update(std.mem.asBytes(&i.tokens));
        h.update(std.mem.asBytes(&i.gh));
        h.update(std.mem.asBytes(&i.gw));
        h.update(std.mem.asBytes(&i.hash));
    };
    return h.final();
}

/// A keep that kept nothing at `at`: a later prompt on this path says `not_kept`.
pub fn refused(s: *pc.Store, prompt: []const u32, at: u32, spans: []const modes.Span) void {
    const n = @as(usize, at) + s.rules.lookahead;
    if (at > 0 and n <= prompt.len and !s.confidential_keep) s.gone.note(prompt[0..n], at, queryKey(s, prompt[0..n], at, spans), .not_kept);
}

/// A disk or spill restore that failed at `at`: record `restore_failed` so `why` and `miss` never report `cold`.
pub fn restoreFailed(s: *pc.Store, prompt: []const u32, len: usize, at: u32, key: u64) void {
    if (at == 0 or len == 0 or len > prompt.len or s.confidential_keep) return;
    s.ring.note(s.salt, prompt[0..len], at, .restore_failed);
    s.gone.note(prompt[0..len], at, key, .restore_failed);
}

/// Why `prompt` resumes at `e` and no further. Runs after the store chose `e`; reads entries and allocates nothing.
pub fn diagnose(s: *const pc.Store, prompt: []const u32, starts: []const u32, spans: []const modes.Span, e: ?*const pc.Entry) Why {
    const from: u32 = if (e) |x| x.at else 0;
    var w: Why = .{ .reason = .none, .shared = from, .resumed = from };
    for (s.by_position.items) |k| { // a deeper state whose tokens match, refused by a reuse check: longest first
        if (k.at <= from) break;
        const m = @min(k.tokens.len, prompt.len);
        if (k.expired or k.salt != s.salt or m == 0 or k.tokens[m - 1] != prompt[m - 1] or !std.mem.eql(u32, k.tokens[0..m], prompt[0..m])) continue;
        w.reason = if (k.at >= prompt.len or k.tokens.len > prompt.len) .ends_inside else if (!s.draftCompatible(k)) .incompatible else if (!@import("prompt_cache_splice.zig").usableEntry(s, k, starts)) .off_grid else if (!modes.equal(k.decode_spans, spans, k.at))
            .rows_changed
        else if (k.image_frame != s.image_frame) .frame_changed else if (!images.equal(k.images, s.image_query orelse &.{}, @intCast(k.tokens.len))) .image_changed else continue;
        w.shared = @intCast(@min(k.at, prompt.len));
        return w;
    }
    const gone = s.gone.match(s, prompt, from, spans);
    if (gone) |r| w.shared = r.at;
    var best: ?*const pc.Entry = null; // the kept prompt sharing the most, as the fork rule scans
    for (s.entries.items) |k| {
        const n = w.shared;
        // Cannot share more.
        if (k.expired or k.recalled or k.salt != s.salt or k.last.len <= n or n >= prompt.len or k.last[n] != prompt[n]) continue;
        const d: u32 = @intCast(std.mem.indexOfDiff(u32, k.last, prompt) orelse @min(k.last.len, prompt.len));
        if (d > n) {
            w.shared = d;
            best = k;
        }
    }
    if (best == null) if (gone) |r| {
        w.reason = r.reason;
        return w;
    };
    const n = w.shared;
    if (n - from < SLACK) {
        w.reason = if (from > 0) .none else if (prompt.len < s.rules.min_prompt or prompt.len <= s.rules.lookahead) .too_short else .cold;
        return w;
    }
    const k = best.?;
    if (n >= k.last.len or n >= prompt.len) {
        w.reason = .between_marks;
        return w;
    }
    w.reason = if (imageAt(s, n)) .image_changed else if (inReply(s, prompt, n)) .reply_changed else .prompt_changed;
    return w;
}

/// Whether a kept state parts from `prompt` at `n` inside the reply it was born with.
fn inReply(s: *const pc.Store, prompt: []const u32, n: u32) bool {
    for (s.entries.items) |k| if (!k.expired and k.salt == s.salt and k.born <= n and n < k.tokens.len and k.tokens[n] != prompt[n] and std.mem.eql(u32, k.tokens[0..n], prompt[0..n])) return true;
    return false;
}

/// Whether one of the request's images covers token `n`.
fn imageAt(s: *const pc.Store, n: u32) bool {
    for (s.image_query orelse &.{}) |i| if (i.at <= n and n < i.at + i.tokens) return true;
    return false;
}
