//! TFQ5 pulls refuse weights, scales and files the manifest gives no hash for, on whole and split nodes alike.
const std = @import("std");
const tfq5_fmt = @import("tfq3_format").tfq5;
const pull_tfq5 = @import("pull_tfq5.zig");
const plan = pull_tfq5.plan;
const fixture = @import("pull_tfq5_test.zig");

test "pull tfq5: a part without a manifest hash is refused, and cuts stay inside the verified part" {
    try std.testing.expectError(error.ChecksumMissing, plan.verifyHash("abc", null));
    try std.testing.expectError(error.ChecksumMismatch, plan.verifyHash("abc", plan.xxh64("abd")));
    _ = try plan.verifyHash("abc", plan.xxh64("abc"));
    try std.testing.expectEqualStrings("bc", try plan.cut("abcd", 1, 2));
    try std.testing.expectError(error.InvalidTfq5Manifest, plan.cut("abcd", 3, 2));
    try std.testing.expectError(error.InvalidTfq5Manifest, plan.cut("abcd", 5, 0));
}

test "pull tfq5: unhashed weights, scales or files fail the pull on whole and split nodes" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var fx = try fixture.buildFixtureRepo(a, io);
    defer fx.deinit();
    const cwd = std.Io.Dir.cwd();
    const mp = try std.fs.path.join(a, &.{ fx.root, "tfq_profiles.json" });
    const original = try cwd.readFileAlloc(io, mp, a, .limited(16 << 20));
    const Case = struct { keys: []const []const u8, node: plan.NodeSpec };
    const whole: plan.NodeSpec = .{};
    const half: plan.NodeSpec = .{ .rank = 0, .world = 2 };
    const cases = [_]Case{
        .{ .keys = &.{ "\"weight_xxh64\":", "\"block_xxh64\":" }, .node = whole },
        .{ .keys = &.{ "\"weight_xxh64\":", "\"block_xxh64\":" }, .node = half },
        .{ .keys = &.{"\"scales_xxh64\":"}, .node = half },
        .{ .keys = &.{"\"xxh64\":"}, .node = whole }, // the tables and residual files
    };
    for (cases, 0..) |c, i| {
        var text: []const u8 = original;
        for (c.keys) |key| {
            const renamed = try std.mem.replaceOwned(u8, a, key, "xxh64", "nohash"); // distinct keys, no duplicates
            const next = try std.mem.replaceOwned(u8, a, text, key, renamed);
            try std.testing.expect(!std.mem.eql(u8, next, text));
            text = next;
        }
        const f = try cwd.createFile(io, mp, .{ .truncate = true });
        try f.writePositionalAll(io, text, 0);
        f.close(io);
        const out = try std.fs.path.join(a, &.{ fx.root, try std.fmt.allocPrint(a, "out_unhashed{d}", .{i}) });
        try std.testing.expectError(error.ChecksumMissing, pull_tfq5.executePull(a, io, null, .{ .local = fx.root }, .{ .profile = "3.0b", .node = c.node, .dir = out }));
    }
}

test "pull tfq5: a split node checks the whole tensor's scales against their hash" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var fx = try fixture.buildFixtureRepo(a, io);
    defer fx.deinit();
    const cwd = std.Io.Dir.cwd();
    const shard = try std.fs.path.join(a, &.{ fx.root, "tier_3.0b.tffp5" });
    const raw = try cwd.readFileAlloc(io, shard, a, .limited(16 << 20));
    const parsed = try tfq5_fmt.validateTfp5Shard(raw);
    raw[@intCast(parsed.header.off_scales + 1)] ^= 0x01;
    const f = try cwd.createFile(io, shard, .{ .truncate = true });
    try f.writePositionalAll(io, raw, 0);
    f.close(io);
    for ([_]u32{ 0, 1 }) |rank| {
        const out = try std.fs.path.join(a, &.{ fx.root, try std.fmt.allocPrint(a, "out_scales{d}", .{rank}) });
        try std.testing.expectError(error.ChecksumMismatch, pull_tfq5.executePull(a, io, null, .{ .local = fx.root }, .{ .profile = "3.0b", .node = .{ .rank = rank, .world = 2 }, .dir = out }));
    }
}
