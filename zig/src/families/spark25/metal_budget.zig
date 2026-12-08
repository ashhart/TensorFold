//! What a Spark2.5 load on Metal may hold: core's load budget over Spark2.5's caches and stacked weights.
const std = @import("std");
const st = @import("metal_state.zig");
const load = @import("../../core/load_budget.zig");

pub const default_share = load.default_share;
pub const margin = load.margin;
pub const caches = load.caches;

/// What a loaded `model` keeps resident besides caches: its shards, its stacked matrices and the windows' scratch.
pub fn resident(model: anytype) u64 {
    return model.checkpoint.residentBytes() + model.weights.stacked_bytes + scratch;
}

/// The decode window's and the prompt chunk's buffers.
pub const scratch: u64 = st.scratchBytes(st.batch_rows) + st.scratchBytes(st.prompt_rows);

fn cacheBytes(_: void, n: usize) usize {
    return st.cacheBytes(n);
}

/// The longest context one stream's caches fit in `bytes`, at most `most`.
pub fn longest(bytes: u64, most: usize) usize {
    return load.longest({}, cacheBytes, bytes, most);
}

test "spark metal budget: a share of RAM less the weights, a set limit capped at the working set, bad text refused" {
    const gib: u64 = 1 << 30;
    try std.testing.expectEqual(@as(u64, 192 * gib - 6 * gib - margin), try caches(256 * gib, 240 * gib, null, 6 * gib));
    try std.testing.expectEqual(@as(u64, 0), try caches(256 * gib, 240 * gib, null, 191 * gib));
    try std.testing.expectEqual(@as(u64, 64 * gib - 6 * gib - margin), try caches(256 * gib, 240 * gib, "68.719476736", 6 * gib));
    try std.testing.expectError(error.BadLoadLimit, caches(256 * gib, 240 * gib, "lots", 6 * gib));
    try std.testing.expectError(error.BadLoadLimit, caches(256 * gib, 240 * gib, "900", 6 * gib));
    try std.testing.expectError(error.BadLoadLimit, caches(256 * gib, 240 * gib, "1e30", 6 * gib));
    try std.testing.expectEqual(@as(usize, 4096), longest(st.cacheBytes(4096), 1 << 20));
}

test "spark metal budget: the stacked matrices count as resident, so a load limit they push over leaves no caches" {
    const gib: u64 = 1 << 30;
    const Fake = struct {
        checkpoint: struct {
            bytes: usize,
            pub fn residentBytes(c: @This()) usize {
                return c.bytes;
            }
        },
        weights: struct { stacked_bytes: u64 },
    };
    const m: Fake = .{ .checkpoint = .{ .bytes = 1 * gib }, .weights = .{ .stacked_bytes = gib / 2 } };
    try std.testing.expectEqual(@as(u64, 1 * gib + gib / 2 + scratch), resident(m));
    const old = m.checkpoint.residentBytes() + scratch; // the accounting before: the shards and scratch only
    try std.testing.expectEqual(try caches(32 * gib, 24 * gib, null, old) - gib / 2, try caches(32 * gib, 24 * gib, null, resident(m)));
    // a limit with room for the shards, scratch and one token's caches, but not for the stacks as well
    const room = old + margin + st.cacheBytes(1) + gib / 8;
    const text = try std.fmt.allocPrint(std.testing.allocator, "{d}", .{@as(f64, @floatFromInt(room)) / 1e9});
    defer std.testing.allocator.free(text);
    try std.testing.expect(longest(try caches(32 * gib, 24 * gib, text, old), 1 << 20) > 0);
    try std.testing.expectEqual(@as(usize, 0), longest(try caches(32 * gib, 24 * gib, text, resident(m)), 1 << 20));
}
