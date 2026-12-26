//! Copy drafts with no draft model: the longest earlier match and the edits since, priced by how often they held.
const std = @import("std");
const automaton = @import("automaton.zig");
const odds = @import("odds.zig");
const Edits = @import("edits.zig").Edits;

/// The chance of being kept a row must have when the caller has no timed row cost: one in ten.
pub const default_price: u32 = odds.one / 10;

pub const Limits = struct {
    /// Every token the stream can hold: workspace text, prompt and reply.
    tokens: usize,
    /// The most tokens one draft offers.
    drafts: usize = 32,
    /// The shortest match that drafts.
    floor: u32 = 1,
};

/// One stream's drafter. It reads committed tokens and offers guesses; what is committed is the target's to say.
pub const Drafter = struct {
    index: automaton.Automaton,
    edits: Edits = .{},
    rates: odds.Rates = .{},
    out: []u32,

    pub fn init(gpa: std.mem.Allocator, limits: Limits) !Drafter {
        if (limits.drafts == 0) return error.InvalidCapacity;
        var index = try automaton.Automaton.init(gpa, limits.tokens, limits.floor);
        errdefer index.deinit();
        return .{ .index = index, .out = try gpa.alloc(u32, limits.drafts) };
    }

    pub fn deinit(self: *Drafter) void {
        self.index.gpa.free(self.out);
        self.index.deinit();
        self.* = undefined;
    }

    /// Workspace text or prompt, in pieces of any size while the prompt pass runs. The reply starts after it.
    pub fn feed(self: *Drafter, tokens: []const u32) error{Full}!void {
        for (tokens) |token| try self.index.append(token);
        self.edits.begin(self.index.len);
    }

    /// Reply tokens the target committed, whoever drafted them. Each one first scores what a copy would have said.
    pub fn commit(self: *Drafter, tokens: []const u32) error{Full}!void {
        for (tokens) |token| {
            const match = self.index.longest;
            if (match.len > 0) self.rates.learn(match.len, self.index.text[match.end] == token);
            try self.index.append(token);
            self.edits.follow(self.index.tokens(), self.index.longest);
        }
    }

    /// Up to `most` guesses for what follows the text and `tail`, while each is at least `price` likely to hold.
    pub fn propose(self: *Drafter, tail: []const u32, most: usize, price: u32) []const u32 {
        const text = self.index.tokens();
        const match = self.index.longestAfter(tail);
        var at = match.end;
        var matched = match.len;
        var rates: *const odds.Rates = &self.rates;
        if (tail.len == 0 and self.edits.ahead(match, rates.at(matched))) {
            at = self.edits.source;
            matched = self.edits.run;
            rates = &self.edits.rates;
        } else if (matched == 0) return self.out[0..0];
        const room = @min(most, self.out.len);
        const known = text.len + tail.len;
        var chance = odds.one;
        var replaced = automaton.none;
        var count: usize = 0;
        while (count < room) {
            const edit = if (at == replaced) null else self.edits.replacement(text, at);
            if (edit) |e| {
                chance = odds.both(chance, e.rate);
                if (chance < price) break;
                const new = text[e.to..][0..@min(e.to_len, room - count)];
                @memcpy(self.out[count..][0..new.len], new);
                count += new.len;
                at += e.from_len;
                replaced = at;
                continue;
            }
            if (at >= known + count) break;
            chance = odds.both(chance, rates.at(matched));
            if (chance < price) break;
            // a source that reaches the end of what is known reads on in the draft itself
            self.out[count] = if (at < known) self.index.read(tail, at) else self.out[at - known];
            count += 1;
            at += 1;
            matched += 1;
        }
        return self.out[0..count];
    }
};
