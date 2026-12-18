//! Exact finite-scan words and greedy outcomes, shared by host controls and the paired device runner.
const std = @import("std");

pub const none = std.math.maxInt(u32);
pub const Snapshot = struct { words: [3]u32, token: ?u32 };
pub const Kind = enum { clean, nan, pinf, ninf, multiple, zeros, negative };
pub const counts = [_]usize{ 2, 254, 256, 258, 4094, 4096, 4098, 8194, 248320, 1048576 };

pub fn fill(row: []u16, kind: Kind) void {
    @memset(row, 0xbf80);
    row[row.len / 2] = 0x40a0;
    row[row.len - 1] = 0x40a0;
    switch (kind) {
        .clean => {},
        .nan => row[row.len - 1] = 0x7f81,
        .pinf => row[row.len / 2] = 0x7f80,
        .ninf => row[1] = 0xff80,
        .multiple => {
            const payloads = [_]u16{ 0x7f81, 0xff80, 0x7f80, 0xffc1, 0x7fff, 0xffff };
            for ([_]usize{ 31, 63, 127, 255, 256, 4095, 4096, 8192 }, 0..) |i, k|
                if (i < row.len) {
                    row[i] = payloads[k % payloads.len];
                };
            row[row.len - 1] = 0xff81;
        },
        .zeros => {
            row[row.len / 2] = 0xbf80;
            row[0] = 0x8000;
            row[row.len - 1] = 0;
        },
        .negative => {
            row[row.len - 1] = 0xbf80;
            row[row.len / 2] = 0xbf00;
        },
    }
}

// The scan classifies BF16 bits; argreduce ignores NaNs and resolves equal maxima by ascending index.
pub fn expected(row: []const u16) Snapshot {
    var bad: u32 = none;
    var index: u32 = none;
    var best = -std.math.floatMax(f32);
    for (row, 0..) |bits, i| {
        if ((bits & 0x7f80) == 0x7f80 and bad == none) bad = @intCast(i);
        const value: f32 = @bitCast(@as(u32, bits) << 16);
        if (value > best or (value == best and i < index)) {
            best = value;
            index = @intCast(i);
        }
    }
    return .{ .words = .{ @intFromBool(bad != none), bad, index }, .token = if (bad == none) index else null };
}

pub fn check(row: []const u16, got: Snapshot) !void {
    const want = expected(row);
    if (got.words[0] != want.words[0]) return error.WrongFiniteFlag;
    if (got.words[1] != want.words[1]) return error.WrongFirstBad;
    if (got.words[2] != want.words[2]) return error.WrongIndex;
    if (got.token != want.token) return error.WrongDecode;
}

pub fn pair(row: []const u16, tree: Snapshot, subgroup: Snapshot) !void {
    try check(row, tree);
    try check(row, subgroup);
    if (!std.mem.eql(u32, &tree.words, &subgroup.words) or tree.token != subgroup.token)
        return error.PairMismatch;
}

test "raw scan controls reject wrong flag and first_bad while retaining refusal" {
    var row: [8194]u16 = undefined;
    fill(&row, .multiple);
    const good = expected(&row);
    try std.testing.expectEqual(@as(u32, 31), good.words[1]);
    try std.testing.expectEqual(@as(?u32, null), good.token);
    try pair(&row, good, good);
    var wrong = good;
    wrong.words[0] = 2;
    try std.testing.expectError(error.WrongFiniteFlag, check(&row, wrong));
    try std.testing.expectError(error.WrongFiniteFlag, pair(&row, wrong, wrong));
    try std.testing.expectError(error.WrongFiniteFlag, pair(&row, good, wrong));
    try std.testing.expectError(error.WrongFiniteFlag, pair(&row, wrong, good));
    wrong = good;
    wrong.words[1] = 4096;
    try std.testing.expectError(error.WrongFirstBad, check(&row, wrong));
    try std.testing.expectError(error.WrongFirstBad, pair(&row, wrong, wrong));
    try std.testing.expectError(error.WrongFirstBad, pair(&row, good, wrong));
    try std.testing.expectError(error.WrongFirstBad, pair(&row, wrong, good));
}

test "clean reset rejects stale dirty words, raw token and decoded outcome controls" {
    var row: [4098]u16 = undefined;
    fill(&row, .multiple);
    const dirty = expected(&row);
    fill(&row, .clean);
    const clean = expected(&row);
    try std.testing.expectEqualSlices(u32, &.{ 0, none, 2049 }, &clean.words);
    try pair(&row, clean, clean);
    try std.testing.expectError(error.WrongFiniteFlag, check(&row, dirty));
    var wrong = clean;
    wrong.words[1] = 31;
    try std.testing.expectError(error.WrongFirstBad, check(&row, wrong));
    wrong = clean;
    wrong.words[2] += 1;
    try std.testing.expectError(error.WrongIndex, check(&row, wrong));
    wrong = clean;
    wrong.token = null;
    try std.testing.expectError(error.WrongDecode, check(&row, wrong));
}

test "fixtures cover tail lanes, subgroup and workgroup offenders, NaNs, infinities and zero ties" {
    const a = std.testing.allocator;
    for (counts) |n| {
        const row = try a.alloc(u16, n);
        defer a.free(row);
        inline for (std.meta.tags(Kind)) |kind| {
            fill(row, kind);
            const want = expected(row);
            const dirty = kind == .nan or kind == .pinf or kind == .ninf or kind == .multiple;
            try std.testing.expectEqual(@as(u32, @intFromBool(dirty)), want.words[0]);
            const first: u32 = switch (kind) {
                .nan => @intCast(n - 1),
                .pinf => @intCast(n / 2),
                .ninf => 1,
                .multiple => @intCast(@min(31, n - 1)),
                else => none,
            };
            try std.testing.expectEqual(first, want.words[1]);
            if (!dirty) try std.testing.expectEqual(@as(?u32, @intCast(if (kind == .zeros) 0 else n / 2)), want.token);
        }
    }
}
