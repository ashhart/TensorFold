//! Fixed-size verify windows shared by the two tensor parallel ranks.
const std = @import("std");
const Batch = @This();

pub const max_windows = 4;
pub const width = 8;
/// The most rows a round's windows hold together.
pub const max_rows = max_windows * width;
pub const Part = struct { id: u64, pos: usize, offset: usize, n: usize, half: bool };

windows: [max_windows]Part = undefined,
ids: [max_windows * width]u32 = undefined,
len: usize = 0,
rows: usize = 0,

pub const Format = enum(i64) {
    mxfp4,
    a8,

    pub fn of(w: *const @import("weights.zig").Weights) ?Format {
        const routed = w.config.layers - w.config.moe.dense_layers;
        if (routed == 0) return null;
        const tfq = w.tfq6Layers();
        if (tfq == 0) return .mxfp4;
        return if (tfq == routed and w.tfq6A8() == routed) .a8 else null;
    }
};

pub fn parts(b: *const Batch) []const Part {
    return b.windows[0..b.len];
}

pub fn tokens(b: *const Batch, p: Part) []const u32 {
    return b.ids[p.offset..][0..p.n];
}

pub fn add(b: *Batch, id: u64, pos: usize, input: []const u32, half: bool) !void {
    if (b.len == max_windows or input.len == 0 or input.len > width or id > std.math.maxInt(i64) or pos > std.math.maxInt(i64)) return error.BadPlan;
    for (b.parts()) |p| if (p.id == id) return error.BadPlan;
    b.windows[b.len] = .{ .id = id, .pos = pos, .offset = b.rows, .n = input.len, .half = half };
    @memcpy(b.ids[b.rows..][0..input.len], input);
    b.len += 1;
    b.rows += input.len;
}

pub fn write(b: *const Batch, gpa: std.mem.Allocator, words: *std.ArrayList(i64)) !void {
    if (b.len < 2) return error.BadPlan;
    try words.ensureUnusedCapacity(gpa, 1 + 4 * b.len + b.rows);
    words.appendAssumeCapacity(@intCast(b.len));
    for (b.parts()) |p| {
        words.appendSliceAssumeCapacity(&.{ @intCast(p.id), @intCast(p.pos), @intCast(p.n), @intFromBool(p.half) });
        for (b.tokens(p)) |id| words.appendAssumeCapacity(id);
    }
}

pub fn read(args: []const i64) !Batch {
    if (args.len == 0 or args[0] < 2 or args[0] > max_windows) return error.BadPlan;
    var b: Batch = .{};
    var rest = args[1..];
    for (0..@intCast(args[0])) |_| {
        if (rest.len < 4 or rest[0] < 0 or rest[1] < 0 or rest[2] < 1 or rest[2] > width or (rest[3] != 0 and rest[3] != 1)) return error.BadPlan;
        const n: usize = @intCast(rest[2]);
        if (rest.len < 4 + n) return error.BadPlan;
        var ids: [width]u32 = undefined;
        for (rest[4..][0..n], 0..) |v, i| ids[i] = std.math.cast(u32, v) orelse return error.BadPlan;
        try b.add(@intCast(rest[0]), @intCast(rest[1]), ids[0..n], rest[3] == 1);
        rest = rest[4 + n ..];
    }
    if (rest.len != 0) return error.BadPlan;
    return b;
}

const t = std.testing;

test "verify windows keep lane identity, offsets and head choices through the wire" {
    var g: Batch = .{};
    const input = [_]u32{ 5, 0, 3, 4, 201215, 7, 8, 9 };
    for ([_]usize{ 1, 8, 3, 5 }, 0..) |n, i| try g.add(4 - i, 17, input[0..n], i % 2 == 0);
    try t.expectEqual(17, g.rows);
    var words: std.ArrayList(i64) = .empty;
    defer words.deinit(t.allocator);
    try g.write(t.allocator, &words);
    const back = try Batch.read(words.items);
    for (back.parts(), 0..) |p, i| {
        try t.expectEqual(4 - i, p.id);
        try t.expectEqual(17, p.pos);
        try t.expectEqual(([_]usize{ 0, 1, 9, 12 })[i], p.offset);
        try t.expectEqual(i % 2 == 0, p.half);
        try t.expectEqualSlices(u32, g.tokens(g.parts()[i]), back.tokens(p));
    }
    for (0..words.items.len) |n| try t.expectError(error.BadPlan, Batch.read(words.items[0..n]));
    try words.append(t.allocator, 0);
    try t.expectError(error.BadPlan, Batch.read(words.items));
}

test "every row count stays in bounds; bad windows never consume rows" {
    const ids: [9]u32 = @splat(2);
    for (1..33) |total| {
        var b: Batch = .{};
        while (b.rows < total) try b.add(20 - b.len, b.rows, ids[0..@min(8, total - b.rows)], false);
        try t.expectEqual(total, b.rows);
        try t.expectError(error.BadPlan, b.add(20, 0, ids[0..1], false));
        try t.expectError(error.BadPlan, b.add(33, 0, &.{}, false));
        try t.expectError(error.BadPlan, b.add(33, 0, &ids, false));
        if (b.len == 4) try t.expectError(error.BadPlan, b.add(33, 0, ids[0..1], false));
        try t.expectEqual(total, b.rows);
        if (b.len < 2) continue;
        var words: std.ArrayList(i64) = .empty;
        defer words.deinit(t.allocator);
        try b.write(t.allocator, &words);
        try t.expectEqual(1 + 4 * b.len + total, words.items.len);
        try t.expectEqual(total, (try Batch.read(words.items)).rows);
    }
}

test "invalid lane, width, flag, token and arity on the wire are rejected" {
    const good = [_]i64{ 2, 1, 0, 1, 0, 0, 2, 1, 1, 1, 77 };
    for ([_]usize{ 0, 0, 3, 3, 4, 5, 6, 7, 8 }, [_]i64{ 1, 5, 0, 9, 2, 1 << 32, 1, -1, std.math.maxInt(i64) }) |at, value| {
        var bad = good;
        bad[at] = value;
        try t.expectError(error.BadPlan, Batch.read(&bad));
    }
}
