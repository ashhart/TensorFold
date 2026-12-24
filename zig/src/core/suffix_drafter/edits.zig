//! Where the reply stands in the text it is copying, across edits, and the replacements it has already made.
const std = @import("std");
const automaton = @import("automaton.zig");
const odds = @import("odds.zig");

const none = automaton.none;
const kept_edits = 16;
/// Tokens an edit may skip in the source or add to the reply before the source is given up.
const reach: u32 = 32;
/// Tokens a remembered edit may replace, and may put in their place.
const span: u32 = 8;
/// An exact match this long starts a new source when there is none, or when the last one was left at an edit.
const anchor: u32 = 4;
/// A new edit starts at this rate and drafts while it holds it: one miss silences it, one hit brings it back.
const trusted: u32 = odds.one * 3 / 10;

/// The source tokens at `from` came out as the reply tokens at `to`; both are places in the committed text.
pub const Edit = struct { from: u32, from_len: u32, to: u32, to_len: u32, rate: u32 = trusted };
const Gap = struct { source: u32, reply: u32 };

pub const Edits = struct {
    kept: [kept_edits]Edit = undefined,
    count: usize = 0,
    /// Where the reply starts. What was done to prompt text says nothing about text quoted from the reply.
    reply: u32 = 0,
    /// The source token expected next, and how many have matched since the reply last met the source.
    source: u32 = none,
    run: u32 = 0,
    gap: ?Gap = null,
    rates: odds.Rates = .{},

    /// Starts a reply at this place in the text, with no source yet.
    pub fn begin(self: *Edits, reply: u32) void {
        self.reply = reply;
        self.drop();
    }

    fn drop(self: *Edits) void {
        self.source = none;
        self.run = 0;
        self.gap = null;
    }

    /// Whether the source goes on somewhere else than the exact match does, with the better record of the two.
    pub fn ahead(self: *const Edits, match: automaton.Match, rate: u32) bool {
        if (self.source == none or self.gap != null or self.source == match.end) return false;
        return self.rates.at(self.run) > rate;
    }

    /// Takes the text's newest token: along the source, or into a gap that closes where the two meet again.
    pub fn follow(self: *Edits, text: []const u32, match: automaton.Match) void {
        const last: u32 = @intCast(text.len - 1);
        const token = text[last];
        if (self.source != none and self.gap == null) {
            if (self.find(text[0..last], self.source)) |i| {
                const edit = &self.kept[i];
                const want = if (edit.to_len > 0) text[edit.to] else text[self.source + edit.from_len];
                edit.rate = odds.moved(edit.rate, want == token, 2);
            }
            const hit = text[self.source] == token;
            self.rates.learn(self.run, hit);
            if (hit) {
                self.source += 1;
                self.run += 1;
            } else self.gap = .{ .source = self.source, .reply = last };
        }
        if (self.gap) |gap| self.close(text, gap);
        // a source that still holds is kept: a longer match elsewhere is often the last edit's, not this one's
        if (match.len < anchor or (self.source != none and self.gap == null)) return;
        self.source = match.end;
        self.run = match.len;
        self.gap = null;
    }

    /// Finds the reply's newest tokens a little further on in the source; what lies between is the edit.
    fn close(self: *Edits, text: []const u32, gap: Gap) void {
        const len: u32 = @intCast(text.len);
        var best: u32 = 0;
        var meet: u32 = 0;
        // a source in the prompt goes on in the prompt, not in the reply that follows it
        const stop = if (gap.source < self.reply) self.reply else gap.reply;
        for (gap.source + 1..@min(gap.source + reach, stop) + 1) |end| {
            const most = @min(end - gap.source, len - gap.reply);
            var same: u32 = 0;
            while (same < most and text[end - 1 - same] == text[len - 1 - same]) same += 1;
            if (same > best) {
                best = same;
                meet = @intCast(end);
            }
        }
        if (best == 0) {
            if (len - gap.reply > reach) self.drop();
            return;
        }
        const edit: Edit = .{
            .from = gap.source,
            .from_len = meet - best - gap.source,
            .to = gap.reply,
            .to_len = len - best - gap.reply,
        };
        if (edit.from_len <= span and edit.to_len <= span) self.remember(text, edit);
        self.source = meet;
        self.run = best;
        self.gap = null;
    }

    /// The replacement to draft at a source position, if an edit that applies there has earned it.
    pub fn replacement(self: *const Edits, text: []const u32, at: u32) ?Edit {
        const i = self.find(text, at) orelse return null;
        return if (self.kept[i].rate >= trusted) self.kept[i] else null;
    }

    fn find(self: *const Edits, text: []const u32, at: u32) ?usize {
        for (self.kept[0..self.count], 0..) |edit, i| {
            if ((edit.from >= self.reply) == (at >= self.reply) and applies(text, edit, at)) return i;
        }
        return null;
    }

    /// Newest first. The same edit made again keeps the rate it has earned.
    fn remember(self: *Edits, text: []const u32, new: Edit) void {
        var edit = new;
        var i: usize = 0;
        while (i < self.count) : (i += 1) {
            const old = self.kept[i];
            if (old.from_len != new.from_len or !applies(text, old, new.from)) continue;
            const again = std.mem.eql(u32, text[old.to..][0..old.to_len], text[new.to..][0..new.to_len]);
            if (again) edit.rate = old.rate;
            break;
        }
        if (i == self.count and self.count < kept_edits) self.count += 1;
        i = @min(i, kept_edits - 1);
        while (i > 0) : (i -= 1) self.kept[i] = self.kept[i - 1];
        self.kept[0] = edit;
    }
};

/// Whether the text at a source position reads as it did where the edit was made, from one token before it.
fn applies(text: []const u32, edit: Edit, at: u32) bool {
    // a source starts where a match ended, so there always is a token before it
    if (at + edit.from_len >= text.len) return false;
    // an insertion replaces nothing, so the token it went in front of stands in
    const size = @max(edit.from_len, 1) + 1;
    return std.mem.eql(u32, text[at - 1 ..][0..size], text[edit.from - 1 ..][0..size]);
}
