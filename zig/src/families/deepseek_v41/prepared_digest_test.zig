//! Longer fixtures for the prepared digest cache: reuse, invalidation, fail-closed errors and v3 identity.
const std = @import("std");
const pack_mod = @import("pack.zig");
const prepared = @import("prepared.zig");
const digests = @import("core").digest_cache;
const Io = std.Io;
const Sha256 = std.crypto.hash.sha2.Sha256;
const names = [_][]const u8{ "a.safetensors", "b.safetensors" };

const Fixture = struct {
    dir: [:0]u8,
    images: [2][]u8,

    fn init(a: std.mem.Allocator, io: Io, tmp: *std.testing.TmpDir) !Fixture {
        try tmp.dir.createDir(io, "pack", .default_dir);
        const first = try pack_mod.image(a, &.{
            .{ .name = "a.weight", .dtype = "BF16", .shape = &.{65537}, .fill = 3 },
        });
        errdefer a.free(first);
        const second = try pack_mod.image(a, &.{
            .{ .name = "b.weight", .dtype = "BF16", .shape = &.{ 8, 4 }, .fill = 11 },
        });
        errdefer a.free(second);
        // Created in reverse of sorted order; the framework must still frame sorted names.
        try tmp.dir.writeFile(io, .{ .sub_path = "pack/b.safetensors", .data = second });
        try tmp.dir.writeFile(io, .{ .sub_path = "pack/a.safetensors", .data = first });
        const dir = try tmp.dir.realPathFileAlloc(io, "pack", a);
        return .{ .dir = dir, .images = .{ first, second } };
    }

    fn deinit(f: *Fixture, a: std.mem.Allocator) void {
        a.free(f.dir);
        for (f.images) |image| a.free(image);
    }

    fn totalBytes(f: *const Fixture) u64 {
        return @as(u64, @intCast(f.images[0].len + f.images[1].len));
    }

    fn shardPath(f: *const Fixture, a: std.mem.Allocator, i: usize) ![]u8 {
        return std.fs.path.join(a, &.{ f.dir, names[i] });
    }

    fn v3Oracle(f: *const Fixture) [32]u8 {
        return oracleV3(f.images[0], f.images[1]);
    }

    fn swappedOracle(f: *const Fixture) [32]u8 {
        return oracleV3(f.images[1], f.images[0]);
    }

    fn v2Oracle(f: *const Fixture) [32]u8 {
        return oracleV2(f.images[0], f.images[1]);
    }
};

fn oracleV3(first: []const u8, second: []const u8) [32]u8 {
    var h = Sha256.init(.{});
    h.update("TensorFold dsv41 pack v3");
    var len: [8]u8 = undefined;
    const images = [_][]const u8{ first, second };
    for (names, images) |name, bytes| {
        var sha: [32]u8 = undefined;
        Sha256.hash(bytes, &sha, .{});
        std.mem.writeInt(u64, &len, @intCast(name.len), .little);
        h.update(&len);
        h.update(name);
        std.mem.writeInt(u64, &len, @intCast(bytes.len), .little);
        h.update(&len);
        h.update(&sha);
    }
    return h.finalResult();
}

fn oracleV2(first: []const u8, second: []const u8) [32]u8 {
    var h = Sha256.init(.{});
    var len: [8]u8 = undefined;
    const images = [_][]const u8{ first, second };
    for (names, images) |name, bytes| {
        std.mem.writeInt(u64, &len, @intCast(name.len), .little);
        h.update(&len);
        h.update(name);
        std.mem.writeInt(u64, &len, @intCast(bytes.len), .little);
        h.update(&len);
        h.update(bytes);
    }
    return h.finalResult();
}

fn Counting(comptime ShardReader: type) type {
    return struct {
        inner: ShardReader,
        calls: *usize,
        bytes: *u64,

        pub fn read(c: @This(), file: Io.File, size: u64) !digests.Value {
            c.calls.* += 1;
            const value = try c.inner.read(file, size);
            c.bytes.* += size;
            return value;
        }
    };
}

const Rejecting = struct {
    calls: *usize,

    pub fn read(r: @This(), _: Io.File, _: u64) !digests.Value {
        r.calls.* += 1;
        return error.UnexpectedPayloadRead;
    }
};

fn counting(
    comptime packDigestWithCache: anytype,
    comptime ShardReader: type,
    io: Io,
    p: *const pack_mod.Pack,
    cache: digests.Cache,
    calls: *usize,
    bytes: *u64,
) ![32]u8 {
    return packDigestWithCache(io, p, cache, Counting(ShardReader){ .inner = ShardReader{ .io = io }, .calls = calls, .bytes = bytes });
}

fn cachePath(a: std.mem.Allocator, io: Io, tmp: *std.testing.TmpDir, sub: []const u8) ![]u8 {
    const base = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(base);
    return std.fs.path.join(a, &.{ base, sub });
}

fn persistent() bool {
    const os = @import("builtin").os.tag;
    return os == .linux or os == .macos;
}

pub fn reuse(comptime packDigestWithCache: anytype, comptime ShardReader: type) !void {
    if (!persistent()) return error.SkipZigTest;
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var f = try Fixture.init(a, io, &tmp);
    defer f.deinit(a);
    var p = try pack_mod.Pack.open(a, io, f.dir);
    defer p.deinit();
    const v3 = f.v3Oracle();
    const v2 = f.v2Oracle();
    const public = try prepared.packDigest(io, &p);
    try std.testing.expectEqualSlices(u8, &v3, &public);
    try std.testing.expect(!std.mem.eql(u8, &v2, &public));
    const root = try cachePath(a, io, &tmp, "cache");
    defer a.free(root);
    try std.testing.expectError(error.FileNotFound, tmp.dir.openDir(io, "cache", .{}));
    const cache: digests.Cache = .{ .root = root };
    var calls: usize = 0;
    var bytes: u64 = 0;
    const cold = try counting(packDigestWithCache, ShardReader, io, &p, cache, &calls, &bytes);
    try std.testing.expectEqual(@as(usize, 2), calls);
    try std.testing.expectEqual(f.totalBytes(), bytes);
    try std.testing.expectEqualSlices(u8, &v3, &cold);
    try std.testing.expect(!std.mem.eql(u8, &v2, &cold));
    var reopened = try pack_mod.Pack.open(a, io, f.dir);
    defer reopened.deinit();
    const fresh: digests.Cache = .{ .root = root };
    var rejected: usize = 0;
    const warm = try packDigestWithCache(io, &reopened, fresh, Rejecting{ .calls = &rejected });
    try std.testing.expectEqual(@as(usize, 0), rejected);
    try std.testing.expectEqualSlices(u8, &v3, &warm);
    for (0..2) |i| {
        const path = try f.shardPath(a, i);
        defer a.free(path);
        const known = (try cache.lookup(a, io, path)) orelse return error.ExpectedCacheHit;
        var sha: [32]u8 = undefined;
        Sha256.hash(f.images[i], &sha, .{});
        try std.testing.expectEqualSlices(u8, &sha, &known.value.sha256);
    }
    const empty_root = try cachePath(a, io, &tmp, "empty-cache");
    defer a.free(empty_root);
    var empty_calls: usize = 0;
    try std.testing.expectError(error.UnexpectedPayloadRead, packDigestWithCache(io, &reopened, .{ .root = empty_root }, Rejecting{ .calls = &empty_calls }));
    try std.testing.expectEqual(@as(usize, 1), empty_calls);
}

pub fn invalidate(comptime packDigestWithCache: anytype, comptime ShardReader: type) !void {
    if (!persistent()) return error.SkipZigTest;
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var f = try Fixture.init(a, io, &tmp);
    defer f.deinit(a);
    var pack = try pack_mod.Pack.open(a, io, f.dir);
    defer pack.deinit();
    const cache_root = try cachePath(a, io, &tmp, "cache");
    defer a.free(cache_root);
    const cache: digests.Cache = .{ .root = cache_root };
    var calls: usize = 0;
    var bytes: u64 = 0;
    const original = try counting(packDigestWithCache, ShardReader, io, &pack, cache, &calls, &bytes);
    const original_oracle = f.v3Oracle();
    try std.testing.expectEqualSlices(u8, &original_oracle, &original);
    try std.testing.expectEqual(@as(usize, 2), calls);
    try std.testing.expectEqual(f.totalBytes(), bytes);
    const key: prepared.Key = .{ .rank = 0, .world = 1, .o_groups = 1, .blocks = &.{}, .dspark = false };
    var old_cache = try prepared.Cache.open(a, io, "/nonexistent-prepared", original, key, false, false);
    defer old_cache.deinit();
    const path_a = try f.shardPath(a, 0);
    defer a.free(path_a);
    const path_b = try f.shardPath(a, 1);
    defer a.free(path_b);
    const handle = try tmp.dir.openFile(io, "pack/a.safetensors", .{ .mode = .read_write });
    defer handle.close(io);
    const old_key = try digests.Key.of(handle, io);
    const stat = try handle.stat(io);
    const last = old_key.size - 1;
    var original_byte: [1]u8 = undefined;
    try std.testing.expectEqual(@as(usize, 1), try handle.readPositionalAll(io, &original_byte, last));
    var changed_byte = [1]u8{original_byte[0] ^ 1};
    var new_key = old_key;
    const deadline: i96 = Io.Clock.awake.now(io).toNanoseconds() + 3 * std.time.ns_per_s;
    while (true) {
        try handle.writePositionalAll(io, &changed_byte, last);
        try handle.setTimestamps(io, .{ .access_timestamp = .unchanged, .modify_timestamp = .{ .new = stat.mtime } });
        new_key = try digests.Key.of(handle, io);
        if (new_key.ctime != old_key.ctime) break;
        if (Io.Clock.awake.now(io).toNanoseconds() >= deadline) return error.CtimeDidNotAdvance;
        try Io.sleep(io, .fromMilliseconds(10), .awake);
    }
    try std.testing.expectEqual(old_key.device, new_key.device);
    try std.testing.expectEqual(old_key.inode, new_key.inode);
    try std.testing.expectEqual(old_key.size, new_key.size);
    try std.testing.expectEqual(old_key.mtime, new_key.mtime);
    try std.testing.expect(new_key.ctime != old_key.ctime);
    const after_stat = try handle.stat(io);
    try std.testing.expectEqual(stat.mtime, after_stat.mtime);
    try std.testing.expectEqual(stat.size, after_stat.size);
    f.images[0][f.images[0].len - 1] = changed_byte[0];
    try std.testing.expect(try cache.lookup(a, io, path_a) == null);
    const other = (try cache.lookup(a, io, path_b)) orelse return error.ExpectedUnchangedShardHit;
    var other_sha: [32]u8 = undefined;
    Sha256.hash(f.images[1], &other_sha, .{});
    try std.testing.expectEqualSlices(u8, &other_sha, &other.value.sha256);
    calls = 0;
    bytes = 0;
    const changed = try counting(packDigestWithCache, ShardReader, io, &pack, cache, &calls, &bytes);
    try std.testing.expectEqual(@as(usize, 1), calls);
    try std.testing.expectEqual(@as(u64, @intCast(f.images[0].len)), bytes);
    const changed_oracle = f.v3Oracle();
    try std.testing.expectEqualSlices(u8, &changed_oracle, &changed);
    try std.testing.expect(!std.mem.eql(u8, &original_oracle, &changed));
    var new_cache = try prepared.Cache.open(a, io, "/nonexistent-prepared", changed, key, false, false);
    defer new_cache.deinit();
    try std.testing.expect(!std.mem.eql(u8, old_cache.root, new_cache.root));
    calls = 0;
    bytes = 0;
    const warm_changed = try counting(packDigestWithCache, ShardReader, io, &pack, cache, &calls, &bytes);
    try std.testing.expectEqual(@as(usize, 0), calls);
    try std.testing.expectEqual(@as(u64, 0), bytes);
    try std.testing.expectEqualSlices(u8, &changed_oracle, &warm_changed);
    var restored_byte = [1]u8{original_byte[0]};
    var restored_key = new_key;
    const restore_deadline: i96 = Io.Clock.awake.now(io).toNanoseconds() + 3 * std.time.ns_per_s;
    while (true) {
        try handle.writePositionalAll(io, &restored_byte, last);
        try handle.setTimestamps(io, .{ .access_timestamp = .unchanged, .modify_timestamp = .{ .new = stat.mtime } });
        restored_key = try digests.Key.of(handle, io);
        if (restored_key.ctime != new_key.ctime) break;
        if (Io.Clock.awake.now(io).toNanoseconds() >= restore_deadline) return error.CtimeDidNotAdvance;
        try Io.sleep(io, .fromMilliseconds(10), .awake);
    }
    f.images[0][f.images[0].len - 1] = original_byte[0];
    try std.testing.expect(restored_key.ctime != new_key.ctime);
    calls = 0;
    bytes = 0;
    const restored = try counting(packDigestWithCache, ShardReader, io, &pack, cache, &calls, &bytes);
    try std.testing.expectEqual(@as(usize, 1), calls);
    try std.testing.expectEqual(@as(u64, @intCast(f.images[0].len)), bytes);
    const restored_oracle = f.v3Oracle();
    try std.testing.expectEqualSlices(u8, &original_oracle, &restored_oracle);
    try std.testing.expectEqualSlices(u8, &restored_oracle, &restored);
    var restored_cache = try prepared.Cache.open(a, io, "/nonexistent-prepared", restored, key, false, false);
    defer restored_cache.deinit();
    try std.testing.expectEqualStrings(old_cache.root, restored_cache.root);
    try Io.Dir.rename(tmp.dir, "pack/a.safetensors", tmp.dir, "pack/swap.tmp", io);
    try Io.Dir.rename(tmp.dir, "pack/b.safetensors", tmp.dir, "pack/a.safetensors", io);
    try Io.Dir.rename(tmp.dir, "pack/swap.tmp", tmp.dir, "pack/b.safetensors", io);
    try std.testing.expectError(error.CheckpointChanged, packDigestWithCache(io, &pack, cache, ShardReader{ .io = io }));
    var reopened = try pack_mod.Pack.open(a, io, f.dir);
    defer reopened.deinit();
    calls = 0;
    bytes = 0;
    const after_rename = try counting(packDigestWithCache, ShardReader, io, &reopened, cache, &calls, &bytes);
    const swapped = f.swappedOracle();
    try std.testing.expectEqualSlices(u8, &swapped, &after_rename);
}

pub fn disabled(comptime packDigestWithCache: anytype, comptime ShardReader: type) !void {
    if (!persistent()) return error.SkipZigTest;
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var f = try Fixture.init(a, io, &tmp);
    defer f.deinit(a);
    var pack = try pack_mod.Pack.open(a, io, f.dir);
    defer pack.deinit();
    const v3 = f.v3Oracle();
    const public = try prepared.packDigest(io, &pack);
    try std.testing.expectEqualSlices(u8, &v3, &public);
    const null_identity = try prepared.packIdentity(io, &pack, null);
    try std.testing.expectEqualSlices(u8, &public, &null_identity);
    for (0..2) |_| {
        var calls: usize = 0;
        var bytes: u64 = 0;
        const digest = try counting(packDigestWithCache, ShardReader, io, &pack, .{ .root = null }, &calls, &bytes);
        try std.testing.expectEqual(@as(usize, 2), calls);
        try std.testing.expectEqual(f.totalBytes(), bytes);
        try std.testing.expectEqualSlices(u8, &v3, &digest);
        try std.testing.expectEqualSlices(u8, &public, &digest);
    }
    const pinned_root = try cachePath(a, io, &tmp, "pinned-cache");
    defer a.free(pinned_root);
    const pinned: digests.Cache = .{ .root = pinned_root, .pin = .{ .id = null } };
    for (0..2) |i| {
        const path = try f.shardPath(a, i);
        defer a.free(path);
        const seeded = try pinned.get(a, io, path, false, ShardReader{ .io = io });
        try std.testing.expect(!seeded.hit);
    }
    {
        const index = try std.fs.path.join(a, &.{ pinned_root, "index.bin" });
        defer a.free(index);
        const bytes = try Io.Dir.cwd().readFileAlloc(io, index, a, .limited(digests.max_bytes));
        defer a.free(bytes);
        bytes[12 + 56] ^= 1;
        try Io.Dir.cwd().writeFile(io, .{ .sub_path = index, .data = bytes });
    }
    var corrupt_calls: usize = 0;
    var corrupt_bytes: u64 = 0;
    try std.testing.expectError(error.CorruptDigestCache, counting(packDigestWithCache, ShardReader, io, &pack, pinned, &corrupt_calls, &corrupt_bytes));
    try std.testing.expectEqual(@as(usize, 0), corrupt_calls);
    try tmp.dir.writeFile(io, .{ .sub_path = "blocker", .data = "not a directory" });
    const bad_root = try cachePath(a, io, &tmp, "blocker/cache");
    defer a.free(bad_root);
    const bad_cache: digests.Cache = .{ .root = bad_root };
    const first_path = try f.shardPath(a, 0);
    defer a.free(first_path);
    const direct = bad_cache.get(a, io, first_path, false, ShardReader{ .io = io });
    if (direct) |_| return error.ExpectedBrokenRootFailure else |direct_err| {
        try std.testing.expectError(direct_err, packDigestWithCache(io, &pack, bad_cache, ShardReader{ .io = io }));
    }
    const deleted_root = try cachePath(a, io, &tmp, "deleted-cache");
    defer a.free(deleted_root);
    const deleted_cache: digests.Cache = .{ .root = deleted_root };
    var warm_calls: usize = 0;
    var warm_bytes: u64 = 0;
    _ = try counting(packDigestWithCache, ShardReader, io, &pack, deleted_cache, &warm_calls, &warm_bytes);
    try std.testing.expectEqual(@as(usize, 2), warm_calls);
    try tmp.dir.deleteFile(io, "pack/b.safetensors");
    var gone_calls: usize = 0;
    var gone_bytes: u64 = 0;
    try std.testing.expectError(error.FileNotFound, counting(packDigestWithCache, ShardReader, io, &pack, deleted_cache, &gone_calls, &gone_bytes));
}

pub fn identity(comptime packDigestWithCache: anytype, comptime ShardReader: type, comptime sources: anytype) !void {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const key: prepared.Key = .{ .rank = 0, .world = 1, .o_groups = 1, .blocks = &.{}, .dspark = false };
    const digest: [32]u8 = @splat(0x5a);
    const dir = "/nonexistent-prepared";
    const splits = [_]u32{ 0, 1, 1, 0, 0, 0, 1 };
    var legacy_h = Sha256.init(.{});
    legacy_h.update("TFDSV41P");
    legacy_h.update(std.mem.asBytes(&@as(u32, 2)));
    for (sources) |s| legacy_h.update(s);
    legacy_h.update(&digest);
    legacy_h.update(std.mem.asBytes(&splits));
    const legacy_hex = std.fmt.bytesToHex(legacy_h.finalResult(), .lower);
    const legacy = try std.fmt.allocPrint(a, "{s}/{s}/rank0", .{ dir, &legacy_hex });
    defer a.free(legacy);
    var v3_h = Sha256.init(.{});
    v3_h.update("TFDSV41P");
    v3_h.update(std.mem.asBytes(&@as(u32, 3)));
    for (sources) |s| v3_h.update(s);
    v3_h.update(&digest);
    v3_h.update(std.mem.asBytes(&splits));
    const v3_hex = std.fmt.bytesToHex(v3_h.finalResult(), .lower);
    const expected = try std.fmt.allocPrint(a, "{s}/{s}/rank0", .{ dir, &v3_hex });
    defer a.free(expected);
    var opened = try prepared.Cache.open(a, io, dir, digest, key, false, false);
    defer opened.deinit();
    try std.testing.expectEqualStrings(expected, opened.root);
    try std.testing.expect(!std.mem.eql(u8, legacy, opened.root));
    if (!persistent()) return error.SkipZigTest;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var f = try Fixture.init(a, io, &tmp);
    defer f.deinit(a);
    var pack = try pack_mod.Pack.open(a, io, f.dir);
    defer pack.deinit();
    const new_digest = try packDigestWithCache(io, &pack, .{ .root = null }, ShardReader{ .io = io });
    const v3 = f.v3Oracle();
    const v2 = f.v2Oracle();
    try std.testing.expectEqualSlices(u8, &v3, &new_digest);
    try std.testing.expect(!std.mem.eql(u8, &v2, &new_digest));
    const without_cache = try prepared.packIdentity(io, &pack, null);
    try std.testing.expectEqualSlices(u8, &new_digest, &without_cache);
    const identity_root = try cachePath(a, io, &tmp, "identity-cache");
    defer a.free(identity_root);
    var with_cache = try prepared.Cache.open(a, io, identity_root, new_digest, key, false, false);
    defer with_cache.deinit();
    const cached = try prepared.packIdentity(io, &pack, &with_cache);
    try std.testing.expectEqualSlices(u8, &new_digest, &cached);
}
