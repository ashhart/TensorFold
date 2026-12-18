//! Dormant indexed verbatim-suffix copy drafter: the longest earlier match of the context's end, newest on ties.
const std = @import("std");

pub const Error = error{ BadParams, CapacityExceeded } || std.mem.Allocator.Error;

pub const Params = struct {
    /// off: `propose` answers nothing and `skips` is false; nothing serves with it on yet
    enabled: bool = false,
    /// tokens of the context's end an earlier match must share exactly before it is extended (2 to 16)
    anchor: u32 = 4,
    /// the least matched length a proposal needs (at least `anchor`)
    min_match: u32 = 6,
    /// the longest match compared, which bounds a proposal's work (at least `min_match`)
    max_match: u32 = 64,
    /// earlier occurrences of the anchor a proposal compares, newest first (at least 1)
    chain: u32 = 16,
    /// tokens the index holds; every buffer is sized from it at init and appends never allocate
    capacity: u32 = 1 << 16,
    /// a verbatim match this long may carry a round without the model drafter's chain (0: never)
    skip_match: u32 = 0,
    /// copied tokens a skip also needs: min(asked, skip_span)
    skip_span: u32 = 6,
    /// initial cooldown rounds after a rejected skip-chain verify (0: backoff disabled)
    skip_backoff_initial: u32 = 0,
    /// maximum cooldown rounds after repeated rejected skip-chain verifies (0: default 32 when enabled)
    skip_backoff_max: u32 = 0,
};

/// The history's continuation [end, end + count) after an earlier match of `len` tokens ending at `end`.
pub const Match = struct { end: u32, len: u32, count: u32 };

const none = std.math.maxInt(u32);
const max_capacity = 1 << 28;

pub const CopyIndex = struct {
    gpa: std.mem.Allocator,
    params: Params,
    tokens: []u32,
    /// prev[e]: the next older end whose anchor equals end e's (none: the oldest)
    prev: []u32,
    /// one end a distinct anchor, the newest; open addressing on the anchor's exact tokens
    heads: []u32,
    len: u32 = 0,
    skip_cooldown: u32 = 0,
    skip_wait: u32 = 0,

    pub fn init(gpa: std.mem.Allocator, params: Params) Error!CopyIndex {
        try check(params);
        const tokens = try gpa.alloc(u32, params.capacity);
        errdefer gpa.free(tokens);
        const prev = try gpa.alloc(u32, params.capacity + 1);
        errdefer gpa.free(prev);
        const heads = try gpa.alloc(u32, tableSize(params.capacity));
        @memset(heads, none);
        return .{ .gpa = gpa, .params = params, .tokens = tokens, .prev = prev, .heads = heads };
    }

    pub fn deinit(c: *CopyIndex) void {
        c.gpa.free(c.tokens);
        c.gpa.free(c.prev);
        c.gpa.free(c.heads);
        c.* = undefined;
    }

    /// The bytes an index of these params holds, all of them from init.
    pub fn bytes(params: Params) u64 {
        return 4 * (@as(u64, params.capacity) * 2 + 1 + tableSize(params.capacity));
    }

    pub fn history(c: *const CopyIndex) []const u32 {
        return c.tokens[0..c.len];
    }

    /// Appends one token and indexes the anchor it ends; a full index refuses and keeps its state.
    pub fn append(c: *CopyIndex, token: u32) Error!void {
        if (c.len == c.params.capacity) return error.CapacityExceeded;
        c.tokens[c.len] = token;
        c.len += 1;
        if (c.len < c.params.anchor) return;
        const slot = c.find(c.len);
        c.prev[c.len] = c.heads[slot];
        c.heads[slot] = c.len;
    }

    /// Appends every token or, when they do not all fit, none.
    pub fn extend(c: *CopyIndex, tokens: []const u32) Error!void {
        if (tokens.len > c.params.capacity - c.len) return error.CapacityExceeded;
        for (tokens) |t| try c.append(t);
    }

    /// The longest match of the history's end among its anchor's `chain` newest earlier ends, the newest on ties.
    pub fn propose(c: *const CopyIndex, max: u32) ?Match {
        const p = c.params;
        if (!p.enabled or max == 0 or c.len < p.anchor) return null;
        var best: Match = .{ .end = 0, .len = 0, .count = 0 };
        var e = c.prev[c.len];
        var seen: u32 = 0;
        while (e != none and seen < p.chain) : (seen += 1) {
            const l = c.backward(e);
            if (l > best.len) best = .{ .end = e, .len = l, .count = 0 };
            e = c.prev[e];
        }
        if (best.len < p.min_match) return null;
        best.count = @min(c.len - best.end, max);
        return best;
    }

    /// The proposal's tokens, verbatim from the history.
    pub fn copy(c: *const CopyIndex, m: Match) []const u32 {
        return c.tokens[m.end..][0..m.count];
    }

    /// Whether `m` can carry a round of `asked` tokens alone: a long verbatim match, enough copied, no one-token loop.
    pub fn skips(c: *const CopyIndex, m: Match, asked: u32) bool {
        const p = c.params;
        if (!p.enabled or p.skip_match == 0 or c.skip_cooldown > 0 or m.len < p.skip_match or asked == 0) return false;
        const last = c.tokens[c.len - 1];
        if (allOf(c.tokens[c.len - p.skip_match .. c.len], last)) return false;
        if (m.count < @min(asked, p.skip_span)) return false;
        return !allOf(c.copy(m), last);
    }

    /// Record a skip-chain verify outcome: zero accepted backs off exponentially; >=1 resets.
    pub fn observeSkipVerify(c: *CopyIndex, accepted: u32) void {
        const initial = c.params.skip_backoff_initial;
        if (initial == 0) return;
        if (accepted > 0) {
            c.skip_cooldown = 0;
            c.skip_wait = 0;
            return;
        }
        const cap = if (c.params.skip_backoff_max > 0) c.params.skip_backoff_max else @max(initial, 32);
        const next = if (c.skip_wait == 0) initial else @min(c.skip_wait *| 2, cap);
        c.skip_wait = next;
        c.skip_cooldown = next;
    }

    /// Advance one non-skip decode round, ticking down any active skip-chain cooldown.
    pub fn observeRound(c: *CopyIndex) void {
        c.skip_cooldown -|= 1;
    }

    /// Tokens before ends e and len that agree, up to max_match and never before the history's start.
    fn backward(c: *const CopyIndex, e: u32) u32 {
        var l: u32 = 0;
        while (l < c.params.max_match and l < e and c.tokens[e - 1 - l] == c.tokens[c.len - 1 - l]) l += 1;
        return l;
    }

    /// The head slot of end `end`'s anchor: the slot holding an end with the same anchor tokens, else an empty one.
    fn find(c: *const CopyIndex, end: u32) usize {
        const a = c.params.anchor;
        const key = c.tokens[end - a .. end];
        const mask = c.heads.len - 1;
        var i: usize = @intCast(std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(key)) & mask);
        while (c.heads[i] != none) : (i = (i + 1) & mask) {
            const h = c.heads[i];
            if (std.mem.eql(u32, c.tokens[h - a .. h], key)) return i;
        }
        return i;
    }
};

fn allOf(tokens: []const u32, t: u32) bool {
    for (tokens) |x| if (x != t) return false;
    return true;
}

/// Twice the capacity rounded up to a power of two: distinct anchors fill at most half the table.
fn tableSize(capacity: u32) usize {
    return std.math.ceilPowerOfTwoAssert(usize, @as(usize, capacity) * 2);
}

fn check(p: Params) Error!void {
    if (p.anchor < 2 or p.anchor > 16 or p.min_match < p.anchor or p.max_match < p.min_match) return error.BadParams;
    if (p.chain == 0 or p.capacity == 0 or p.capacity > max_capacity) return error.BadParams;
    if (p.skip_match != 0 and p.skip_match < p.min_match) return error.BadParams;
    if (p.skip_backoff_initial == 0 and p.skip_backoff_max != 0) return error.BadParams;
    if (p.skip_backoff_max != 0 and p.skip_backoff_max < p.skip_backoff_initial) return error.BadParams;
}
