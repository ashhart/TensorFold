//! Optional vocabulary-column partitioning: each rank retains the checkpoint bits for its own output rows.
const std = @import("std");
const Tensor = @import("core").safetensors.Tensor;
const environment = @import("sys").environment;

/// TF_FLASHNEXT_SHARD_HEAD: unset, blank or 0 keeps the whole output head on each rank, 1 keeps only its half.
pub fn setting(value: ?[]const u8) !bool {
    return environment.value(bool, "TF_FLASHNEXT_SHARD_HEAD", value, false);
}

pub fn enabled() !bool {
    return environment.read(bool, "TF_FLASHNEXT_SHARD_HEAD", false);
}

pub fn shard(t: Tensor, world: usize, rank: usize) !Tensor {
    if ((world != 2 and world != 4) or rank >= world or t.rank != 2 or t.dtype != .bf16 or t.dim(0) == 0 or t.dim(0) % (world * 128) != 0)
        return error.BadHeadSharding;
    const bytes = try std.math.mul(usize, try std.math.mul(usize, t.dim(0), t.dim(1)), 2);
    if (t.bytes.len != bytes) return error.UnexpectedTensor;
    var out = t;
    out.shape[0] /= world;
    out.bytes = t.bytes[rank * (bytes / world) ..][0 .. bytes / world];
    return out;
}

test "head partitions preserve every BF16 byte in global vocabulary order" {
    var bytes: [256 * 64 * 2]u8 = undefined;
    for (&bytes, 0..) |*v, i| v.* = @truncate(i * 17 + i / 251);
    const t: Tensor = .{ .dtype = .bf16, .rank = 2, .shape = .{ 256, 64, 0, 0, 0 }, .bytes = &bytes };
    const a = try shard(t, 2, 0);
    const b = try shard(t, 2, 1);
    try std.testing.expectEqual(@as(usize, 128), a.dim(0));
    try std.testing.expectEqualSlices(u8, bytes[0 .. bytes.len / 2], a.bytes);
    try std.testing.expectEqualSlices(u8, bytes[bytes.len / 2 ..], b.bytes);
    var bytes4: [512 * 64 * 2]u8 = undefined;
    for (&bytes4, 0..) |*v, i| v.* = @truncate(i * 19 + i / 251);
    const t4: Tensor = .{ .dtype = .bf16, .rank = 2, .shape = .{ 512, 64, 0, 0, 0 }, .bytes = &bytes4 };
    for (0..4) |rk| {
        const s4 = try shard(t4, 4, rk);
        try std.testing.expectEqual(@as(usize, 128), s4.dim(0));
        try std.testing.expectEqualSlices(u8, bytes4[rk * (bytes4.len / 4) ..][0 .. bytes4.len / 4], s4.bytes);
    }
    try std.testing.expectError(error.BadHeadSharding, shard(t4, 4, 4));
    try std.testing.expectError(error.BadHeadSharding, shard(t, 4, 0));
    try std.testing.expectError(error.BadHeadSharding, shard(t, 1, 0));
    try std.testing.expectError(error.BadHeadSharding, shard(t, 2, 2));
    var bad = t;
    bad.shape[0] = 255;
    try std.testing.expectError(error.BadHeadSharding, shard(bad, 2, 0));
    bad = t;
    bad.bytes = bytes[1..];
    try std.testing.expectError(error.UnexpectedTensor, shard(bad, 2, 0));
    try std.testing.expect(!try setting(null));
    try std.testing.expect(!try setting("0"));
    try std.testing.expect(try setting("1"));
    // an empty or whitespace-only value is unset, so it keeps the default off, as every other setting here does
    try std.testing.expect(!try setting(""));
    try std.testing.expect(!try setting(" \t"));
    try std.testing.expectError(error.InvalidEnvironment, setting("2"));
    try std.testing.expectError(error.InvalidEnvironment, setting("on"));
}

test "head split: the production reader takes its own environment, blank as unset and junk refused" {
    const env = @import("sys").env;
    defer _ = env.unsetenv("TF_FLASHNEXT_SHARD_HEAD");
    _ = env.unsetenv("TF_FLASHNEXT_SHARD_HEAD");
    try std.testing.expect(!try enabled());
    _ = env.setenv("TF_FLASHNEXT_SHARD_HEAD", "1", 1);
    try std.testing.expect(try enabled());
    _ = env.setenv("TF_FLASHNEXT_SHARD_HEAD", "0", 1);
    try std.testing.expect(!try enabled());
    _ = env.setenv("TF_FLASHNEXT_SHARD_HEAD", "", 1);
    try std.testing.expect(!try enabled());
    _ = env.setenv("TF_FLASHNEXT_SHARD_HEAD", " \t", 1);
    try std.testing.expect(!try enabled());
    _ = env.setenv("TF_FLASHNEXT_SHARD_HEAD", "on", 1);
    try std.testing.expectError(error.InvalidEnvironment, enabled());
    try std.testing.expectError(error.InvalidEnvironment, setting("2"));
}
