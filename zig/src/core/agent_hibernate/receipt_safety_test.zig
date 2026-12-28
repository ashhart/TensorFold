//! Receipt float-to-integer bounds and the signing key file's owner-only, no-symlink handling.
const std = @import("std");
const builtin = @import("builtin");
const receipt = @import("receipt.zig");
const t = std.testing;

test "receipt: scaled floats refuse NaN, infinities, negatives and values past u64" {
    try t.expectEqual(@as(?u64, 1500), receipt.scaledU64(1.5, 1000.0));
    try t.expectEqual(@as(?u64, 0), receipt.scaledU64(0.0, 1000.0));
    for ([_]f64{ std.math.nan(f64), std.math.inf(f64), -std.math.inf(f64), -1.0, 1e300, 18446744073709551616.0 }) |bad|
        try t.expectEqual(@as(?u64, null), receipt.scaledU64(bad, 1.0));
    try t.expectEqual(@as(?u64, null), receipt.scaledU64(1e16, 1e6));
}

test "receipt: temperature scaling saturates instead of overflowing" {
    try t.expectEqual(@as(u64, 700_000), receipt.floatToE6(0.7));
    try t.expectEqual(@as(u64, 0), receipt.floatToE6(std.math.nan(f64)));
    try t.expectEqual(@as(u64, 0), receipt.floatToE6(-3.0));
    try t.expectEqual(std.math.maxInt(u64), receipt.floatToE6(1e300));
}

test "receipt: a new signing key file is 0600, reused on reload, and never read through a symlink" {
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", t.allocator);
    defer t.allocator.free(dir);
    const key = try std.fs.path.join(t.allocator, &.{ dir, "receipt.key" });
    defer t.allocator.free(key);
    const first = try receipt.loadOrCreateKeyPair(t.allocator, io, key);
    const again = try receipt.loadOrCreateKeyPair(t.allocator, io, key);
    try t.expectEqualSlices(u8, &first.public_key.toBytes(), &again.public_key.toBytes());
    if (builtin.os.tag == .windows) return;
    const st = try tmp.dir.statFile(io, "receipt.key", .{});
    try t.expectEqual(@as(std.posix.mode_t, 0o600), st.permissions.toMode() & 0o777);
    try tmp.dir.symLink(io, "receipt.key", "linked.key", .{});
    const linked = try std.fs.path.join(t.allocator, &.{ dir, "linked.key" });
    defer t.allocator.free(linked);
    try t.expect(std.meta.isError(receipt.loadOrCreateKeyPair(t.allocator, io, linked)));
}
