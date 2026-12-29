//! Draft trees in shared NVFP4 verify rounds: which engines take them, and each held node's estimated landing chance.
const std = @import("std");
const lanes = @import("lanes");
const tree_mod = @import("cuda_tree.zig");

const VTable = lanes.backend.Backend.VTable;
const Stream = lanes.Stream;
const max_nodes = tree_mod.max_tree_rows - 1;

/// Whether an engine's shared rounds take trees: NVFP4 alone verifies several, and only a shared draft pass grows them.
pub fn supported(engine: anytype) bool {
    const dr = engine.drafter orelse return false;
    return engine.w.nvfp4 != null and engine.takesTrees() and dr.pair != null;
}

/// `base` with the node chances a shared round prices a held tree by.
pub fn withChances(comptime Target: type, comptime base: VTable) VTable {
    var v = base;
    v.probabilities = struct {
        fn call(ptr: *anyopaque, s: *Stream, out: []f64) anyerror!bool {
            const x: *Target = @ptrCast(@alignCast(ptr));
            const l = x.lanes_map.getPtr(s) orelse return false;
            if (!l.held_is_tree or out.len > l.held_count) return false;
            const rates: []const f64 = if (s.depth) |st| st.p else &tree_mod.df_prior;
            return l.ranks.chances(l.held_parents[0..l.held_count], rates, out);
        }
    }.call;
    return v;
}

/// Which sibling lands when one does: the walk emits a parent's children likeliest first, so a rank is their order.
pub const Ranks = struct {
    /// Landed children by rank, from a prior of eight; an estimate, for pricing alone.
    landed: [6]f64 = .{ 6.4, 1.1, 0.3, 0.1, 0.05, 0.05 },

    const decay = 0.95;

    fn weight(r: *const Ranks, rank: usize) f64 {
        return r.landed[@min(rank, r.landed.len - 1)];
    }

    /// Learn from a verified window's row parents (row 0: -1) and its kept rows.
    pub fn note(r: *Ranks, row_parents: []const i32, path: []const u32) void {
        for (path[@min(1, path.len)..]) |row| {
            const rank = earlier(row_parents, row);
            for (&r.landed) |*n| n.* *= decay;
            r.landed[@min(rank, r.landed.len - 1)] += 1;
        }
    }

    /// The first nodes' chances: a level's sum to its depth rates' product, shared by parent, then rank.
    pub fn chances(r: *const Ranks, parents: []const i32, rates: []const f64, out: []f64) bool {
        const n = parents.len;
        if (n > max_nodes or out.len > n or rates.len == 0) return false;
        var level: [max_nodes]usize = undefined;
        var share: [max_nodes]f64 = undefined;
        var chance: [max_nodes]f64 = @splat(0);
        for (parents, 0..) |q, i| {
            if (q >= @as(i32, @intCast(i)) or q < -1) return false;
            level[i] = if (q < 0) 0 else level[@intCast(q)] + 1;
            var all: f64 = 0;
            var rank: usize = 0;
            for (parents) |p| if (p == q) {
                all += r.weight(rank);
                rank += 1;
            };
            share[i] = r.weight(earlier(parents, i)) / all;
        }
        var reach: f64 = 1;
        for (0..n) |d| {
            // the parents' chances, each counted once however many children it has
            var above: f64 = 0;
            for (parents, 0..) |q, i| if (level[i] == d) {
                above += share[i] * of(&chance, q);
            };
            if (above <= 0) break;
            reach *= std.math.clamp(rates[@min(d, rates.len - 1)], 0, 1);
            const lands = @min(1, reach / above);
            for (parents, 0..) |q, i| if (level[i] == d) {
                chance[i] = of(&chance, q) * share[i] * lands;
            };
        }
        @memcpy(out, chance[0..out.len]);
        return true;
    }
};

fn of(chance: *const [max_nodes]f64, parent: i32) f64 {
    return if (parent < 0) 1 else chance[@intCast(parent)];
}

/// A node's rank: the siblings before it.
fn earlier(parents: []const i32, i: usize) usize {
    var n: usize = 0;
    for (parents[0..i]) |p| n += @intFromBool(p == parents[i]);
    return n;
}
