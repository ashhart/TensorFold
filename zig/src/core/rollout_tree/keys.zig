//! The seed each branch draws with: a function of the tree's seed and the branch's place, never of when it ran.
const std = @import("std");
const sampling = @import("lanes").sampling;

/// The seeds a request may name: 63 bits, as a JSON client sends them.
const mask = (@as(u64, 1) << 63) - 1;

/// A branch's seed, and how many branches lead to it from the trunk, whose depth is 0.
pub const Key = struct {
    seed: u64,
    depth: u32 = 0,

    /// Branch `index` of this one: 0 goes on with its seed, as the next turn of a chat does; the others draw anew.
    pub fn branch(k: Key, index: u32) Key {
        var seed = k.seed;
        if (index > 0) {
            // mix(0) is 0: unmixed, branch 7 of seed 7 would hand its own branches the seeds of the trunk's
            if (k.depth > 0) seed = sampling.mix(seed +% @as(u64, k.depth) *% 0x9E3779B97F4A7C15);
            seed = sampling.mix(seed ^ index) & mask;
        }
        return .{ .seed = seed, .depth = k.depth + 1 };
    }
};

/// The key of the branch at `path`, the indexes from the trunk down: all a reader needs to check a receipt's seed.
pub fn at(seed: u64, path: []const u32) Key {
    var k: Key = .{ .seed = seed };
    for (path) |index| k = k.branch(index);
    return k;
}

const t = std.testing;

test "the trunk's branches draw as the n choices of one request do, and a line of zeros keeps one seed" {
    const seed: u64 = 1234567;
    // the server's side of this line is `seedOf` in server/choices.zig
    for (1..16) |i| try t.expectEqual(sampling.mix(seed ^ i) & mask, at(seed, &.{@intCast(i)}).seed);
    try t.expectEqual(seed, at(seed, &.{ 0, 0, 0, 0 }).seed);
    try t.expectEqual(@as(u64, 6441526355612431854), at(seed, &.{ 0, 0, 5, 0, 1, 7 }).seed);
}

test "two lines of branches share no seed, small seeds and small indexes included" {
    for ([_]u64{ 0, 1, 3, 7, 1234567 }) |seed| {
        var seen: std.AutoHashMapUnmanaged(u64, void) = .empty;
        defer seen.deinit(t.allocator);
        try seen.put(t.allocator, seed, {});
        for (0..3) |zeros| for (1..9) |i| {
            var path: [4]u32 = @splat(0);
            path[zeros] = @intCast(i);
            const own = at(seed, path[0 .. zeros + 1]).seed;
            try t.expectEqual(own, at(seed, path[0 .. zeros + 2]).seed); // its branch 0 goes on with it
            for (0..5) |j| {
                path[zeros + 1] = @intCast(j);
                const next = at(seed, path[0 .. zeros + 2]).seed;
                try t.expect(!seen.contains(next));
                try seen.put(t.allocator, next, {});
            }
        };
    }
}
