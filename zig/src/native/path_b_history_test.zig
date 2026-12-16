const testing = @import("std").testing;
const History = @import("path_b_history.zig").History;

test "a bounded window tolerates wrap and a shorter next stream" {
    var h = History{};
    var ids: [16417]u32 = undefined;
    for (&ids, 0..) |*item, i| item.* = @intCast(i % 7);
    for ([_]usize{ 3, 99, 8200, 16417, 15 }) |n| {
        const out = h.predict(ids[0..n], 128);
        if (n < 7) {
            try testing.expectEqual(0, out.len);
            continue;
        }
        try testing.expectEqual(63, out.len);
        for (out, 0..) |v, i| try testing.expectEqual((n + i) % 7, v);
    }
}

test "rejected guesses pause only their own length band" {
    var h = History{};
    const seq = [_]u32{ 8, 9, 7, 8, 9 };
    for (0..3) |_| {
        const out = h.predict(&seq, 2);
        try testing.expectEqual(2, out.len);
        h.observe(2, 0);
    }
    for (0..6) |_| try testing.expectEqual(0, h.predict(&seq, 2).len);
    try testing.expectEqual(0, h.predict(&seq, 0).len);
    try testing.expectEqual(2, h.predict(&seq, 2).len);
    h.observe(2, 1);
    try testing.expectEqual(2, h.predict(&seq, 2).len);
}
