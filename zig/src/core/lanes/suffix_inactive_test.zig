const std = @import("std");
const Suffix = @import("proposer.zig").SuffixLookup;

test "suffix vote: disabled admission has no vote callback even with a poisoned source" {
    var lookup = try Suffix.init(std.testing.allocator, .{});
    defer lookup.deinit();
    lookup.last_source = .vote;
    const off = lookup.proposer();
    try std.testing.expect(off.vtable.voted == null);
    try std.testing.expect(!off.eligible(8));
    lookup.params.vote_below = 8;
    const on = lookup.proposer();
    try std.testing.expect(on.vtable.voted != null);
    try std.testing.expect(on.eligible(8));
}
