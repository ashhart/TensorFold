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

test "tfsnap thaw rejects oversized or inconsistent section lengths before allocating" {
    const format = @import("format.zig");
    const Sha256 = std.crypto.hash.sha2.Sha256;
    const makeSnap = struct {
        fn build(kv_layout: u8, kv_raw_len: u64, kv_pages: u32) [format.header_bytes + 32]u8 {
            var buf: [format.header_bytes + 32]u8 = @splat(0);
            buf[0..4].* = format.magic;
            std.mem.writeInt(u16, buf[4..6], format.version, .little);
            buf[8] = 0; // cpu_gguf_f32
            buf[9] = kv_layout;
            std.mem.writeInt(u64, buf[56..64], kv_raw_len, .little);
            std.mem.writeInt(u32, buf[64..68], kv_pages, .little);
            var digest: [32]u8 = undefined;
            Sha256.hash(buf[0..format.header_bytes], &digest, .{});
            buf[format.header_bytes..][0..32].* = digest;
            return buf;
        }
    }.build;

    var backing: [4096]u8 = undefined;
    var fba = std.heap.FixedBufferAllocator.init(&backing);
    const a = fba.allocator();

    // Zero pages with 64 GiB kv_raw_len must reject before attempting any allocation.
    const zero_pages = makeSnap(0, @as(u64, 1) << 36, 0);
    try t.expectError(error.InvalidSnapshotHeader, format.thaw(a, &zero_pages, null, null));

    // One page claiming 1 GiB raw_len on a 288-byte snapshot must reject before allocating.
    fba.reset();
    const huge_one_page = makeSnap(0, @as(u64, 1) << 30, 1);
    try t.expectError(error.InvalidSnapshotHeader, format.thaw(a, &huge_one_page, null, null));

    // Odd page count for f32_split16 must reject before allocating raw_len.
    fba.reset();
    const odd_split = makeSnap(2, 65536, 1);
    try t.expectError(error.InvalidSnapshotHeader, format.thaw(a, &odd_split, null, null));

    // Page count past max_pages must reject before allocating.
    fba.reset();
    const too_many_pages = makeSnap(0, 65536, @intCast(format.max_pages + 1));
    try t.expectError(error.TooManySnapshotPages, format.thaw(a, &too_many_pages, null, null));

    // 4 pages claiming 16 KiB on a 288-byte snapshot must fail TruncatedSnapshot before allocating.
    fba.reset();
    const truncated_pages = makeSnap(0, 16384, 4);
    try t.expectError(error.TruncatedSnapshot, format.thaw(a, &truncated_pages, null, null));
}
