const std = @import("std");
const t = std.testing;
const guard = @import("non_bos_guard.zig");

test "non-BOS guard: exact opt-in parsing and named invalid values" {
    for ([_]?[]const u8{ null, "", "0" }) |raw| try t.expect(!try guard.parse(raw));
    try t.expect(try guard.parse("1"));
    for ([_][]const u8{ "2", "true", "01", " 1", "1 ", " ", "\t", "false", "-1" }) |raw|
        try t.expectError(error.InvalidDsNonBosGuard, guard.parse(raw));
}

test "non-BOS guard: enabled geometry refuses either dimension independently" {
    try guard.geometry(true, 40, 384);
    for ([_]u32{ 0, 39, 41 }) |layers| try t.expectError(error.DsNonBosGuardRequires1214Geometry, guard.geometry(true, layers, 384));
    for ([_]u32{ 0, 383, 385 }) |experts| try t.expectError(error.DsNonBosGuardRequires1214Geometry, guard.geometry(true, 40, experts));
    try guard.geometry(false, 1, 1);
}

test "non-BOS guard: all 22 experts in 19 layers, original and unmasked bits unchanged" {
    const pairs = [_][2]u32{ .{ 15, 355 }, .{ 16, 3 }, .{ 18, 147 }, .{ 20, 180 }, .{ 21, 320 }, .{ 22, 121 }, .{ 23, 268 }, .{ 24, 339 }, .{ 25, 244 }, .{ 26, 170 }, .{ 27, 223 }, .{ 28, 7 }, .{ 29, 18 }, .{ 29, 243 }, .{ 30, 50 }, .{ 31, 370 }, .{ 33, 332 }, .{ 34, 344 }, .{ 35, 282 }, .{ 35, 316 }, .{ 35, 364 }, .{ 37, 290 } };
    var original: [384]f32 = undefined;
    for (&original, 0..) |*v, i| v.* = @bitCast(@as(u32, @intCast(i)) *% 0x00345123);
    original[0] = @bitCast(@as(u32, 0x80000000));
    original[1] = @bitCast(@as(u32, 0x7fc01234));
    const before = original;
    var changed: usize = 0;
    var affected: usize = 0;
    for (0..43) |layer| {
        var result: [384]f32 = undefined;
        try guard.copy(@intCast(layer), &original, &result);
        var count: usize = 0;
        for (original, result, 0..) |old, value, expert| {
            const want = for (pairs) |pair| {
                if (pair[0] == layer and pair[1] == expert) break true;
            } else false;
            try t.expectEqual(want, guard.masked(@intCast(layer), @intCast(expert)));
            try t.expectEqual(@as(u32, @bitCast(if (want) @as(f32, -10000) else old)), @as(u32, @bitCast(value)));
            count += @intFromBool(want);
        }
        changed += count;
        affected += @intFromBool(count > 0);
        try t.expectEqual(count > 0, guard.affected(@intCast(layer)));
        try t.expectEqualSlices(u8, std.mem.asBytes(&before), std.mem.asBytes(&original));
    }
    try t.expectEqual(@as(usize, 22), changed);
    try t.expectEqual(@as(usize, 19), affected);
    var short: [383]f32 = undefined;
    try t.expectError(error.InvalidDsNonBosBiasWidth, guard.copy(15, &original, &short));
}

test "non-BOS guard: absolute positions survive every prompt chunk seam and decode" {
    for ([_]u32{ 1, 2, 3, 16, 64 }) |chunk| {
        var start: u32 = 0;
        while (start < 129) : (start += chunk) {
            for (start..@min(129, start + chunk)) |pos| {
                try t.expectEqual(pos > 0, guard.useMasked(true, 15, pos));
                try t.expect(!guard.useMasked(false, 15, pos));
                try t.expect(!guard.useMasked(true, 40, pos));
            }
        }
    }
    try t.expect(!guard.useMasked(true, 15, 0));
    try t.expect(guard.useMasked(true, 15, std.math.maxInt(u64)));
}

test "non-BOS guard: Metal spans keep multiple slot roots and large prompt rows" {
    for ([_]u64{ 0, 1, 0x8000000000000021, std.math.maxInt(u64) }) |roots| {
        var start: u32 = 0;
        while (start < 2050) {
            const end = guard.span(2050, start, roots);
            try t.expect(end > start and end <= 2050);
            for (start..end) |row| try t.expectEqual(start < 64 and roots & (@as(u64, 1) << @intCast(start)) != 0, row < 64 and roots & (@as(u64, 1) << @intCast(row)) != 0);
            start = end;
        }
    }
}
