//! Online suffix automaton over committed tokens: the longest earlier copy of the context is always at hand.
const std = @import("std");

/// No state, no edge, no copy.
pub const none: u32 = std.math.maxInt(u32);
/// State ids and table slots stay far below `none` at this many tokens.
pub const max_tokens: usize = 1 << 24;
pub const max_floor: u32 = 8;
/// Suffixes whose newest copy one append refreshes; deeper ones on periodic text keep an older, still real copy.
const stamp_limit: u32 = 64;
/// Suffixes a query tries for one token before it reports no match.
const walk_limit: u32 = 256;

/// The longest suffix that has an earlier copy, and where the newest copy's continuation starts in the text.
pub const Match = struct { len: u32 = 0, end: u32 = 0 };

/// Strings that end at the same places. A state up to the capacity is the text's prefix of that many tokens.
const State = struct { link: u32 = none, end: u32 = 0, edges: u32 = none, len: u32 = 0 };
/// An edge its state did not open with; `next` chains one state's edges so that a split can copy them.
const Edge = struct { state: u32 = none, token: u32 = 0, target: u32 = 0, next: u32 = none };
/// The state that holds one string of `floor` tokens: this table stands in for every shorter suffix.
const Gram = struct { tag: u32 = 0, state: u32 = none };
const Found = struct { slot: usize, tag: u32 };

pub const Automaton = struct {
    gpa: std.mem.Allocator,
    /// The shortest match it reports. A higher floor builds with less work and finds copies later.
    floor: u32,
    text: []u32,
    states: []State,
    edges: []Edge,
    grams: []Gram,
    len: u32 = 0,
    splits: u32 = 0,
    longest: Match = .{},

    /// Every array has its worst-case size here, so no later call allocates or runs out before the text does.
    pub fn init(gpa: std.mem.Allocator, capacity: usize, floor: u32) !Automaton {
        if (capacity == 0 or capacity > max_tokens) return error.InvalidCapacity;
        if (floor == 0 or floor > max_floor) return error.InvalidCapacity;
        const text = try gpa.alloc(u32, capacity);
        errdefer gpa.free(text);
        const states = try gpa.alloc(State, 2 * capacity + 1);
        errdefer gpa.free(states);
        const edges = try gpa.alloc(Edge, 2 * capacity + capacity / 2 + 1);
        errdefer gpa.free(edges);
        const grams = try gpa.alloc(Gram, 2 * capacity);
        var self: Automaton = .{
            .gpa = gpa,
            .floor = floor,
            .text = text,
            .states = states,
            .edges = edges,
            .grams = grams,
        };
        self.reset();
        return self;
    }

    pub fn deinit(self: *Automaton) void {
        self.gpa.free(self.grams);
        self.gpa.free(self.edges);
        self.gpa.free(self.states);
        self.gpa.free(self.text);
        self.* = undefined;
    }

    pub fn reset(self: *Automaton) void {
        @memset(self.edges, .{});
        @memset(self.grams, .{});
        self.states[0] = .{};
        self.len = 0;
        self.splits = 0;
        self.longest = .{};
    }

    pub fn tokens(self: *const Automaton) []const u32 {
        return self.text[0..self.len];
    }

    /// Token `i` of the text followed by `tail`.
    pub fn read(self: *const Automaton, tail: []const u32, i: usize) u32 {
        return if (i < self.len) self.text[i] else tail[i - self.len];
    }

    /// Adds one committed token; `longest` then answers for the whole text.
    pub fn append(self: *Automaton, token: u32) error{Full}!void {
        if (self.len == self.text.len) return error.Full;
        const last = self.len;
        const now = last + 1;
        self.text[last] = token;
        self.len = now;
        self.states[now] = .{ .end = now, .len = now };
        self.longest = .{};
        if (now < self.floor) return;
        var from = self.states[last].link;
        var to: u32 = none;
        while (from != none) : (from = self.states[from].link) {
            to = self.follow(from, token);
            if (to != none) break;
            self.put(from, token, now);
        }
        if (to == none) {
            const found = self.find(&.{}, now);
            to = self.grams[found.slot].state;
            if (to == none) {
                self.grams[found.slot] = .{ .tag = found.tag, .state = now };
                return;
            }
        }
        const size = if (from == none) self.floor else self.states[from].len + 1;
        const link = if (self.states[to].len == size) to else self.split(from, token, to, size);
        self.states[now].link = link;
        self.longest = .{ .len = size, .end = self.states[link].end };
        var suffix = link;
        var left = stamp_limit;
        while (suffix != none and left > 0) : (left -= 1) {
            self.states[suffix].end = now;
            suffix = self.states[suffix].link;
        }
    }

    /// The longest suffix of the text followed by `tail` that the text holds. A query: the tail is never indexed.
    pub fn longestAfter(self: *const Automaton, tail: []const u32) Match {
        if (tail.len == 0) return self.longest;
        var state = if (self.len < self.floor) none else self.len;
        var len = self.len;
        for (tail, self.len + 1..) |token, end| {
            var tried: u32 = 0;
            while (state != none) : (tried += 1) {
                if (tried == walk_limit) return .{};
                const to = self.follow(state, token);
                if (to != none) {
                    state = to;
                    len += 1;
                    break;
                }
                state = self.states[state].link;
                if (state != none) len = self.states[state].len;
            } else if (end >= self.floor) {
                state = self.grams[self.find(tail, end).slot].state;
                len = self.floor;
            }
        }
        return if (state == none) .{} else .{ .len = len, .end = self.states[state].end };
    }

    /// The state a token leads to, or `none`. A prefix's own next token is in the text, not in the table.
    fn follow(self: *const Automaton, state: u32, token: u32) u32 {
        if (state < self.len and self.text[state] == token) return state + 1;
        const slot = self.stored(state, token) orelse return none;
        return self.edges[slot].target;
    }

    fn home(self: *const Automaton, state: u32, token: u32) usize {
        return place(mix(mix(0, state), token), self.edges.len);
    }

    fn stored(self: *const Automaton, state: u32, token: u32) ?usize {
        if (self.states[state].edges == none) return null;
        var slot = self.home(state, token);
        while (self.edges[slot].state != none) : (slot = after(slot, self.edges.len)) {
            if (self.edges[slot].state == state and self.edges[slot].token == token) return slot;
        }
        return null;
    }

    fn put(self: *Automaton, state: u32, token: u32, target: u32) void {
        var slot = self.home(state, token);
        while (self.edges[slot].state != none) slot = after(slot, self.edges.len);
        self.edges[slot] = .{ .state = state, .token = token, .target = target, .next = self.states[state].edges };
        self.states[state].edges = @intCast(slot);
    }

    /// Moves the strings of `old` up to `size` tokens to a state of their own, for every suffix that led to them.
    fn split(self: *Automaton, from: u32, token: u32, old: u32, size: u32) u32 {
        const new: u32 = @intCast(self.text.len + 1 + self.splits);
        self.splits += 1;
        const was = self.states[old];
        self.states[new] = .{ .link = was.link, .end = was.end, .len = size };
        if (old < self.len) self.put(new, self.text[old], old + 1);
        var slot = was.edges;
        while (slot != none) {
            const edge = self.edges[slot];
            self.put(new, edge.token, edge.target);
            slot = edge.next;
        }
        self.states[old].link = new;
        var suffix = from;
        while (suffix != none) : (suffix = self.states[suffix].link) {
            const at = self.stored(suffix, token) orelse break;
            if (self.edges[at].target != old) break;
            self.edges[at].target = new;
        }
        // a state with no link holds its own floor-length string, and that string has just moved
        if (was.link == none) self.grams[self.find(&.{}, self.len).slot].state = new;
        return new;
    }

    /// The slot of the `floor` tokens that end at `end` in the text followed by `tail`: theirs, or a free one.
    fn find(self: *const Automaton, tail: []const u32, end: usize) Found {
        const start = end - self.floor;
        var hash: u64 = 0;
        for (start..end) |i| hash = mix(hash, self.read(tail, i));
        const tag: u32 = @truncate(hash);
        var slot = place(hash, self.grams.len);
        while (self.grams[slot].state != none) : (slot = after(slot, self.grams.len)) {
            if (self.grams[slot].tag != tag) continue;
            const copy = self.states[self.grams[slot].state].end - self.floor;
            for (start..end, copy..) |i, j| {
                if (self.read(tail, i) != self.text[j]) break;
            } else break;
        }
        return .{ .slot = slot, .tag = tag };
    }
};

fn mix(hash: u64, value: u32) u64 {
    const product = (hash ^ value) *% 0x9e3779b97f4a7c15;
    return product ^ (product >> 32);
}

/// A hash's slot in a table of any size.
fn place(hash: u64, slots: usize) usize {
    return @intCast(((hash >> 32) * @as(u64, slots)) >> 32);
}

fn after(slot: usize, slots: usize) usize {
    return if (slot + 1 == slots) 0 else slot + 1;
}
