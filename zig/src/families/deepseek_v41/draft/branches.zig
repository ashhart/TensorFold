//! Tree verify windows on a chain-only target: siblings run lazily as fresh chain windows on the slot itself, exact.
const lanes = @import("lanes");
const iface = @import("iface.zig");
const universal = @import("core").spec_tree_universal;

pub const max_rows = 64;
pub const unrun = universal.resolve.unrun;

pub const Error = universal.resolve.Error || error{NoTree};

/// A target's chain operations on one slot.
pub const Chains = struct {
    ptr: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        /// Chain window: `tokens` at `start` (row r at start + r, choice keyed at draws[r]); unresolved keeps all rows.
        run: *const fn (ptr: *anyopaque, slot: u32, start: u64, tokens: []const u32, draws: []const u64, sampling: ?lanes.Sampling, choices: []u32) anyerror!void,
        /// Drop the slot's pending chain window without committing a row (the slot stays at its start).
        drop: *const fn (ptr: *anyopaque, slot: u32) anyerror!void,
        scored: ?*const fn (*anyopaque, iface.Segment, []u32) anyerror!void = null,
    };
};

/// One slot's resolved tree window: the last chain's rows (tree row ids) and each tree row's row in it.
pub const Resolver = struct {
    live: bool = false,
    /// the last chain: rows[i] is the tree row at chain row i
    rows: [max_rows]u8 = undefined,
    n: u8 = 0,
    /// tree row -> its row in the last chain (none: not in it); the taps' map for lanes' ingest
    of: [max_rows]u32 = undefined,
    tree_rows: u8 = 0,
    stats: Stats = .{},

    pub const Stats = struct { trees: u64 = 0, chains: u64 = 0, rerun_rows: u64 = 0, deep: u64 = 0 };

    /// Resolve tree window `s` (parents set) through `ch` into `choices`; the accepted path's chain stays pending.
    pub fn window(r: *Resolver, ch: Chains, s: iface.Segment, choices: []u32) !void {
        const n = s.tokens.len;
        const parents = s.parents orelse return error.NoTree;
        if (n > max_rows or choices.len < n) return error.TreeRows;
        var v: universal.Resolver = try .init(s.tokens, parents);
        try v.tree.checkDraws(s.draws);
        r.live = false;
        r.stats.trees += 1;
        var chain: [1]universal.Chain = undefined;
        var tok: [max_rows]u32 = undefined;
        var draws: [max_rows]u64 = undefined;
        var picks: [max_rows]u32 = undefined;
        var scores: [max_rows]lanes.logprob.Row = undefined;
        if (s.logrows.len != (if (s.logprobs != null) n else @as(usize, 0))) return error.LogprobRow;
        while (true) {
            const held = v.accepted().len; // chain rows already on the path (run again in front of a branch)
            r.stats.deep += @intFromBool(held > 1); // a branch below row 0
            if (held > 0) try ch.vtable.drop(ch.ptr, s.slot);
            const rows = v.wave(&chain, 0)[0].rows();
            const m = rows.len;
            @memcpy(r.rows[0..m], rows);
            for (rows, tok[0..m], draws[0..m]) |row, *t, *d| {
                t.* = s.tokens[row];
                d.* = s.draws[row];
            }
            if (s.logprobs) |k| {
                const scored = ch.vtable.scored orelse return error.LogprobsUnsupported;
                try scored(ch.ptr, .{ .slot = s.slot, .start = s.start, .tokens = tok[0..m], .draws = draws[0..m], .sampling = s.sampling, .parents = null, .logprobs = k, .logrows = scores[0..m] }, picks[0..m]);
                for (rows, scores[0..m]) |row, score| s.logrows[row] = score;
            } else try ch.vtable.run(ch.ptr, s.slot, s.start, tok[0..m], draws[0..m], s.sampling, picks[0..m]);
            r.stats.chains += 1;
            r.stats.rerun_rows += held;
            try v.take(&chain[0], picks[0..m]);
            r.n = @intCast(m);
            if (v.advance()) break;
        }
        @memcpy(choices[0..n], v.picks[0..n]);
        @memset(r.of[0..n], unrun);
        for (r.rows[0..r.n], 0..) |row, i| r.of[row] = @intCast(i);
        r.tree_rows = @intCast(n);
        r.live = true;
    }

    /// The kept path (tree rows, row 0 first) as the last chain's accepted count; the map stays until the next window.
    pub fn keep(r: *Resolver, path: []const u32) !u32 {
        if (!r.live) return error.NoTree;
        if (path.len == 0 or path.len > r.n) return error.NotResolved;
        for (path, 0..) |row, i| if (row >= r.tree_rows or r.of[row] != i) return error.NotResolved;
        return @intCast(path.len - 1);
    }

    /// Tree row -> taps row of the last chain (unrun: not in it), while the tree is the slot's last window.
    pub fn map(r: *const Resolver) ?[]const u32 {
        return if (r.live) r.of[0..r.tree_rows] else null;
    }

    /// The slot moved on (a chain window, a prefill, a release): its taps are no longer the tree's.
    pub fn clear(r: *Resolver) void {
        r.live = false;
    }
};
