//! NF4 n-gram rows: the threaded prefill batch gives each row's own bits, and the named pages cover what a row reads.
const std = @import("std");
const serve = @import("utq_serve.zig");
const t = std.testing;

test "Qwen4 PLE read-ahead: a threaded NF4 batch gives every row's own bits, bad ids and bad scales refused" {
    const cols = 128;
    const rows = 40;
    var codes: [3][rows * cols / 2]u8 = undefined;
    var scales: [3][rows * 4]u8 = undefined;
    var prng: std.Random.DefaultPrng = .init(7);
    const random = prng.random();
    for (&codes, &scales) |*c, *s| {
        random.bytes(c);
        for (0..rows * 2) |g| std.mem.writeInt(u16, s[g * 2 ..][0..2], @bitCast(@as(f16, @floatCast(random.float(f32) + 0.01))), .little);
    }
    var code_shards = [_][]const u8{ &codes[0], &codes[1], &codes[2] };
    var scale_shards = [_][]const u8{ &scales[0], &scales[1], &scales[2] };
    const table: serve.CachedUtqPle = .{ .code_shards = &code_shards, .scale_shards = &scale_shards, .rows_per_shard = rows, .cols = cols };
    var ids: [1031]usize = undefined;
    for (&ids) |*id| id.* = random.uintLessThan(usize, 3 * rows);
    const got = try t.allocator.alloc(u16, ids.len * cols);
    defer t.allocator.free(got);
    for ([_]usize{ 1, 16, 511, 512, ids.len }) |n| {
        @memset(got, 0xffff);
        try serve.lookupUtqNf4Batch(table, ids[0..n], got[0 .. n * cols]);
        var one: [cols]u16 = undefined;
        for (ids[0..n], 0..) |id, i| {
            try serve.lookupUtqNf4Row(table, id, &one);
            try t.expectEqualSlices(u16, &one, got[i * cols ..][0..cols]);
        }
    }
    const pair = try serve.rowParts(table, rows + 3);
    try t.expectEqual(@intFromPtr(&codes[1]) + 3 * cols / 2, @intFromPtr(pair[0].ptr));
    try t.expectEqual(@intFromPtr(&scales[1]) + 3 * 4, @intFromPtr(pair[1].ptr));
    try t.expect(pair[0].len == cols / 2 and pair[1].len == 4);
    try t.expectError(error.Qwen4LookupShape, serve.lookupUtqNf4Batch(table, ids[0..2], got[0..cols]));
    ids[1000] = 3 * rows;
    try t.expectError(error.Qwen4LookupShape, serve.lookupUtqNf4Batch(table, &ids, got));
    ids[1000] = 5;
    std.mem.writeInt(u16, scales[0][5 * 4 ..][0..2], 0x7c00, .little);
    try t.expectError(error.InvalidAuxScale, serve.lookupUtqNf4Batch(table, &ids, got));
}
