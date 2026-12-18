const std = @import("std");
const testing = std.testing;
const keys = @import("graph_key.zig");
const graphs = @import("graph_pool.zig");
const replay = @import("replay_plan.zig");
const f = @import("fixtures.zig");

test "decode graph key: every signature dimension fails closed" {
    const original = f.key();
    var ledger: f.Ledger = .{};
    var pool = try graphs.Pool.init(testing.allocator, 1, 1, 1, &ledger, f.Ledger.destroy);
    defer pool.deinit() catch unreachable;
    try pool.install(try f.plan(original), 1);
    try f.qualify(&pool, original);
    var output: [replay.max_patches]replay.Patch = undefined;
    inline for (@typeInfo(keys.Signature).@"struct".field_names) |field_name| {
        var changed = original;
        const target = &@field(changed.signature, field_name);
        switch (@typeInfo(@FieldType(keys.Signature, field_name))) {
            .@"enum" => target.* = @fromBackingInt(@intCast(1 - @backingInt(target.*))),
            .int => target.* += 1,
            else => unreachable,
        }
        try testing.expect(!original.eql(changed));
        try testing.expect(original.hash() != changed.hash());
        try testing.expectEqual(replay.Reason.miss, pool.prepare(changed, f.values(0), &output).eager);
    }
    inline for (@typeInfo(keys.Buffer).@"struct".field_names) |field_name| {
        for (0..original.buffer_count) |index| {
            var changed = original;
            @field(changed.buffers[index], field_name) += 8;
            try testing.expect(!original.eql(changed));
            try testing.expect(original.hash() != changed.hash());
            try testing.expectEqual(replay.Reason.miss, pool.prepare(changed, f.values(0), &output).eager);
        }
    }
    var resized = original;
    resized.buffer_count -= 1;
    try testing.expect(!original.eql(resized));
    try testing.expectEqual(replay.Reason.miss, pool.prepare(resized, f.values(0), &output).eager);
    var reordered = original;
    std.mem.swap(keys.Buffer, &reordered.buffers[0], &reordered.buffers[1]);
    try testing.expect(!original.eql(reordered));
    try testing.expect(original.hash() != reordered.hash());
}

test "decode graph key: canonical bytes ignore padding and unused capacity" {
    const original = f.key();
    var rebuilt = try keys.Key.init(original.signature, original.buffers[0..original.buffer_count]);
    rebuilt.buffers[keys.max_buffers - 1] = .{ .address = 9, .bytes = 7, .generation = 4 };
    try testing.expect(original.eql(rebuilt));
    try testing.expectEqual(original.hash(), rebuilt.hash());
    var serialized = std.hash.Wyhash.init(0xdec0de_0001);
    serialized.update("decode-graph-key-v1");
    serialized.update(&.{ 0, 1 });
    const wide = [_]u64{ 1, 1, 128, 128 };
    for (wide) |value| {
        var bytes: [8]u8 = undefined;
        std.mem.writeInt(u64, &bytes, value, .little);
        serialized.update(&bytes);
    }
    serialized.update(&.{ 0, 0, 0, 0, 1 });
    serialized.update(&.{ 1, 0, 0, 0, 0, 0, 0, 0 });
    for ([_]u32{ 80, 1024, 8, 1, 128 }) |value| {
        var bytes: [4]u8 = undefined;
        std.mem.writeInt(u32, &bytes, value, .little);
        serialized.update(&bytes);
    }
    serialized.update(&.{ 0xef, 0xcd, 0xab, 0x89, 0x67, 0x45, 0x23, 1, 0, 0, 0, 0, 0, 0, 0, 0, 2 });
    for ([_]u64{ 0x10000, 4096, 1, 0x20000, 8192, 2 }) |value| {
        var bytes: [8]u8 = undefined;
        std.mem.writeInt(u64, &bytes, value, .little);
        serialized.update(&bytes);
    }
    try testing.expectEqual(serialized.final(), original.hash());
}

test "decode graph key: hash collision cannot select a different executable" {
    const original = f.key();
    var changed = original;
    changed.signature.execution_signature += 1;
    var ledger: f.Ledger = .{};
    var pool = try graphs.Pool.init(testing.allocator, 1, 1, 1, &ledger, f.Ledger.destroy);
    defer pool.deinit() catch unreachable;
    try pool.install(try f.plan(original), 1);
    try f.qualify(&pool, original);
    pool.entries[0].?.hash = changed.hash();
    var output: [5]replay.Patch = undefined;
    try testing.expectEqual(replay.Reason.miss, pool.prepare(changed, f.values(0), &output).eager);
}

test "decode graph key: deterministic corpus and invalid identities" {
    const original = f.key();
    var hashes: [4096]u64 = undefined;
    for (&hashes, 0..) |*hash, index| {
        var k = original;
        k.signature.execution_signature += index;
        hash.* = k.hash();
    }
    std.mem.sort(u64, &hashes, {}, std.sort.asc(u64));
    for (hashes[1..], hashes[0 .. hashes.len - 1]) |a, b| try testing.expect(a != b);
    try testing.expectError(error.InvalidBuffers, keys.Key.init(original.signature, &.{}));
    var k = original;
    k.buffers[0].address = std.math.maxInt(u64);
    try testing.expectError(error.InvalidBuffers, k.validate());
    k = original;
    k.buffers[0].generation = 0;
    try testing.expect(!k.eql(k));
    k = original;
    k.buffer_count = 255;
    try testing.expect(!k.eql(k));
    k = original;
    k.signature.batch_size = 0;
    try testing.expectError(error.InvalidBatch, k.validate());
    k = original;
    k.signature.kv_heads = 0;
    try testing.expectError(error.InvalidGeometry, k.validate());
    k = original;
    k.signature.kv_heads = 3;
    try testing.expectError(error.InvalidSignature, k.validate());
}
