//! Opt-in SSD admission: a chained page key must be kept twice before its first write.
const std = @import("std");
const sys = @import("sys");
const Name = @import("rows_chain.zig").Name;

pub const SecondSight = struct {
    const capacity = 256;
    const Seen = struct { name: Name, used: u64 };
    entries: [capacity]?Seen = @splat(null),
    clock: u64 = 0,
    configured: bool = false,
    enabled: bool = false,

    /// The default returns false before any key accounting or allocation.
    pub fn enabledNow(s: *SecondSight) bool {
        if (!s.configured) {
            s.configured = true;
            s.enabled = sys.environment.read(bool, "TENSORFOLD_ROWS_SECOND_SIGHT", false) catch false;
        }
        return s.enabled;
    }

    /// First sight stays in RAM; second and later sights are admissible. The oldest key is bounded out.
    pub fn admit(s: *SecondSight, name: Name) bool {
        std.debug.assert(s.enabledNow());
        s.clock +%= 1;
        var oldest: usize = 0;
        var oldest_used: u64 = std.math.maxInt(u64);
        var empty: ?usize = null;
        for (&s.entries, 0..) |*slot, i| {
            if (slot.* != null) {
                const seen = &slot.*.?;
                if (std.mem.eql(u8, &seen.name, &name)) {
                    seen.used = s.clock;
                    return true;
                }
                if (seen.used < oldest_used) {
                    oldest = i;
                    oldest_used = seen.used;
                }
            } else if (empty == null) empty = i;
        }
        s.entries[empty orelse oldest] = .{ .name = name, .used = s.clock };
        return false;
    }
};

test "second sight: one keep is RAM-only, the second writes, and the ledger is bounded" {
    var s: SecondSight = .{ .configured = true, .enabled = true };
    const a: Name = @splat(1);
    const b: Name = @splat(2);
    const a1 = s.admit(a);
    const b1 = s.admit(b);
    const a2 = s.admit(a);
    const a3 = s.admit(a);
    const b2 = s.admit(b);
    try std.testing.expectEqual(false, a1);
    try std.testing.expectEqual(false, b1);
    try std.testing.expectEqual(true, a2);
    try std.testing.expectEqual(true, a3);
    try std.testing.expectEqual(true, b2);
    for (0..SecondSight.capacity) |i| {
        var name: Name = @splat(0);
        std.mem.writeInt(u64, name[0..8], @as(u64, i + 3), .little);
        _ = s.admit(name);
    }
    try std.testing.expectEqual(false, s.admit(a));
}

test "second sight: the full page name isolates checkpoint, arithmetic, salt and starts" {
    var s: SecondSight = .{ .configured = true, .enabled = true };
    const chain = @import("rows_chain.zig");
    const tokens = [_]u32{ 4, 8, 15, 16 };
    const starts = [_]u32{2};
    const one = chain.state(.{ .identity = 1, .block = 256, .lookahead = 0, .planned = true }, &tokens, &.{}, &starts, 4);
    const other = chain.state(.{ .identity = 2, .block = 256, .lookahead = 0, .planned = true }, &tokens, &.{}, &starts, 4);
    const one1 = s.admit(one);
    const other1 = s.admit(other);
    const one2 = s.admit(one);
    const other2 = s.admit(other);
    try std.testing.expectEqual(false, std.mem.eql(u8, &one, &other));
    try std.testing.expectEqual(false, one1);
    try std.testing.expectEqual(false, other1);
    try std.testing.expectEqual(true, one2);
    try std.testing.expectEqual(true, other2);
}
