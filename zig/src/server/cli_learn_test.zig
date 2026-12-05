//! --learn-reclaim-others does what TENSORFOLD_LEARN_RECLAIM_OTHERS=1 does: other identities count under --learn-gib.
const std = @import("std");
const cli = @import("cli.zig");
const env = @import("sys").env;
const name = "TENSORFOLD_LEARN_RECLAIM_OTHERS";

test "--learn-reclaim-others: off unless given, and given it sets the row every learned store reads" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var u: cli.Usage = .{};
    _ = env.unsetenv(name);
    defer _ = env.unsetenv(name);
    _ = try cli.parse(a, &.{ "m", "--learn-gib", "8" }, &u);
    try std.testing.expect(!@import("lanes").learned_dirs.reclaimOthers());
    _ = try cli.parse(a, &.{ "m", "--learn-gib", "8", "--learn-reclaim-others" }, &u);
    try std.testing.expect(@import("lanes").learned_dirs.reclaimOthers());
}
