//! Volume-scoped digest records survive a remount's new st_dev, and other volumes or the shared index never lend them.
const std = @import("std");
const builtin = @import("builtin");
const cache = @import("digest_cache.zig");
const descriptor = @import("digest_key.zig");
const t = std.testing;
const Io = std.Io;
const one: [16]u8 = @splat(0xa1);
const two: [16]u8 = @splat(0xb2);

const Reader = struct {
    calls: *usize,
    shared: bool = false,
    pub fn read(r: Reader, file: Io.File, size: u64) !cache.Value {
        r.calls.* += 1;
        var bytes: [64]u8 = undefined;
        const n = try file.readPositionalAll(t.io, bytes[0..@intCast(size)], 0);
        var value: cache.Value = .{ .sha256 = undefined, .shared = if (r.shared) @splat(7) else null };
        std.crypto.hash.sha2.Sha256.hash(bytes[0..n], &value.sha256, .{});
        return value;
    }
};

const Case = struct {
    root: []const u8,
    path: []const u8,
    file: Io.File,
    calls: usize = 0,

    fn init(a: std.mem.Allocator, tmp: *t.TmpDir) !Case {
        try tmp.dir.writeFile(t.io, .{ .sub_path = "file", .data = "first" });
        const base = try tmp.dir.realPathFileAlloc(t.io, ".", a);
        const file = try tmp.dir.openFile(t.io, "file", .{ .mode = .read_write });
        return .{ .root = try std.fs.path.join(a, &.{ base, "cache" }), .path = try std.fs.path.join(a, &.{ base, "file" }), .file = file };
    }

    fn on(c: *const Case, id: ?[16]u8) cache.Cache {
        return .{ .root = c.root, .pin = .{ .id = id } };
    }

    fn get(c: *Case, id: ?[16]u8, shared: bool) !cache.Result {
        return c.on(id).get(t.allocator, t.io, c.path, shared, Reader{ .calls = &c.calls, .shared = shared });
    }
};

fn index(a: std.mem.Allocator, dir: []const u8) ![]u8 {
    return Io.Dir.cwd().readFileAlloc(t.io, try std.fs.path.join(a, &.{ dir, "index.bin" }), a, .limited(cache.max_bytes));
}

fn records(a: std.mem.Allocator, dir: []const u8) ![]const cache.Record {
    return (try cache.decode(a, try index(a, dir))).items;
}

fn legacy(a: std.mem.Allocator, root: []const u8, list: []const cache.Record) !void {
    try Io.Dir.cwd().createDirPath(t.io, root);
    try Io.Dir.cwd().writeFile(t.io, .{ .sub_path = try std.fs.path.join(a, &.{ root, "index.bin" }), .data = try cache.encode(a, list) });
}

test "digest volume: a UUID volume publishes device-free records in its own index and hits with the live key" {
    if (!descriptor.persistent) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var c = try Case.init(a, &tmp);
    defer c.file.close(t.io);
    const live = try cache.Key.of(c.file, t.io);
    const first = try c.get(one, false);
    try t.expect(!first.hit and c.calls == 1 and first.key.equal(live));
    const kept = try records(a, try cache.volumeRoot(a, c.root, one));
    try t.expectEqual(@as(usize, 1), kept.len);
    try t.expectEqual(@as(u64, 0), kept[0].key.device);
    try t.expectEqual(live.inode, kept[0].key.inode);
    try t.expectError(error.FileNotFound, index(a, c.root));
    const found = (try c.on(one).lookupFile(a, t.io, c.file)).?;
    try t.expect(found.key.equal(live));
    try t.expectEqual(first.value.sha256, found.value.sha256);
    try t.expect((try c.on(one).checkedFile(a, t.io, c.file)) != null);
    try t.expect((try c.get(one, false)).hit and c.calls == 1);
}

test "digest volume: another volume or the shared index never lends a volume's record" {
    if (!descriptor.persistent) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var c = try Case.init(a, &tmp);
    defer c.file.close(t.io);
    _ = try c.get(one, false);
    try t.expect(try c.on(two).lookupFile(a, t.io, c.file) == null);
    try t.expect(try c.on(two).checkedFile(a, t.io, c.file) == null);
    try t.expect(try c.on(null).lookupFile(a, t.io, c.file) == null);
    try t.expect(!(try c.get(two, false)).hit and c.calls == 2);
    try t.expect(!(try c.get(null, false)).hit and c.calls == 3);
}

test "digest volume: the shared index lends only an exact device match and is never written for a UUID volume" {
    if (!descriptor.persistent) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var c = try Case.init(a, &tmp);
    defer c.file.close(t.io);
    const live = try cache.Key.of(c.file, t.io);
    const value: cache.Value = .{ .sha256 = @splat(5) };
    try legacy(a, c.root, &.{.{ .key = live, .value = value }});
    try t.expectEqual(value.sha256, (try c.on(one).lookupFile(a, t.io, c.file)).?.value.sha256);
    try t.expect((try c.get(one, false)).hit and c.calls == 0);
    var renumbered = live;
    renumbered.device += 2;
    try legacy(a, c.root, &.{.{ .key = renumbered, .value = value }});
    const before = try index(a, c.root);
    try t.expect(try c.on(one).lookupFile(a, t.io, c.file) == null);
    try t.expect(try c.on(one).checkedFile(a, t.io, c.file) == null);
    try t.expect(!(try c.get(one, false)).hit and c.calls == 1);
    try t.expectEqualSlices(u8, before, try index(a, c.root));
    try t.expectEqual(@as(usize, 1), (try records(a, try cache.volumeRoot(a, c.root, one))).len);
}

test "digest volume: a shared record of the same inode with other stamps needs verification" {
    if (!descriptor.persistent) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var c = try Case.init(a, &tmp);
    defer c.file.close(t.io);
    var old = try cache.Key.of(c.file, t.io);
    old.mtime -= 1_000_000_000;
    try legacy(a, c.root, &.{.{ .key = old, .value = .{ .sha256 = @splat(5) } }});
    try t.expectError(error.DigestFileChanged, c.on(one).checkedFile(a, t.io, c.file));
    try t.expect(try c.on(one).lookupFile(a, t.io, c.file) == null);
}

test "digest volume: a shared record without a projection never answers a projection request" {
    if (!descriptor.persistent) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var c = try Case.init(a, &tmp);
    defer c.file.close(t.io);
    try legacy(a, c.root, &.{.{ .key = try cache.Key.of(c.file, t.io), .value = .{ .sha256 = @splat(5) } }});
    const got = try c.get(one, true);
    try t.expect(!got.hit and got.value.shared != null and c.calls == 1);
}

test "digest volume: a volume record whose file changed needs verification" {
    if (!descriptor.persistent) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var c = try Case.init(a, &tmp);
    defer c.file.close(t.io);
    const first = try c.get(one, false);
    try c.file.setTimestamps(t.io, .{ .modify_timestamp = .{ .new = .fromNanoseconds(@intCast(first.key.mtime + 1_000_000_000)) } });
    try t.expectError(error.DigestFileChanged, c.on(one).checkedFile(a, t.io, c.file));
    try t.expect(try c.on(one).lookupFile(a, t.io, c.file) == null);
    try t.expect(try c.on(two).checkedFile(a, t.io, c.file) == null);
}

test "digest volume: a projection replaces the whole-file record and leaves the shared index untouched" {
    if (!descriptor.persistent) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var c = try Case.init(a, &tmp);
    defer c.file.close(t.io);
    const other = cache.Key{ .device = 1, .inode = 2, .size = 3, .mtime = 4, .ctime = 5 };
    try legacy(a, c.root, &.{.{ .key = other, .value = .{ .sha256 = @splat(1) } }});
    const before = try index(a, c.root);
    const whole = try c.get(one, false);
    const projected = try c.get(one, true);
    try t.expect(!projected.hit and c.calls == 2);
    try t.expectEqual(whole.value.sha256, projected.value.sha256);
    const kept = try records(a, try cache.volumeRoot(a, c.root, one));
    try t.expectEqual(@as(usize, 1), kept.len);
    try t.expect(kept[0].value.shared != null);
    try t.expect((try c.get(one, true)).hit and (try c.get(one, false)).hit and c.calls == 2);
    try t.expectEqualSlices(u8, before, try index(a, c.root));
}

test "digest volume: a projection another process publishes while this one hashes is kept" {
    if (!descriptor.persistent) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var c = try Case.init(a, &tmp);
    defer c.file.close(t.io);
    const Racer = struct {
        a: std.mem.Allocator,
        own: []const u8,
        calls: *usize,
        pub fn read(r: @This(), file: Io.File, size: u64) !cache.Value {
            const value = try (Reader{ .calls = r.calls }).read(file, size);
            var key = try cache.Key.of(file, t.io);
            key.device = 0;
            try legacy(r.a, r.own, &.{.{ .key = key, .value = .{ .sha256 = value.sha256, .shared = @splat(7) } }});
            return value;
        }
    };
    const own = try cache.volumeRoot(a, c.root, one);
    const got = try c.on(one).get(t.allocator, t.io, c.path, false, Racer{ .a = a, .own = own, .calls = &c.calls });
    try t.expect(!got.hit and got.value.shared != null);
    const kept = try records(a, own);
    try t.expectEqual(@as(usize, 1), kept.len);
    try t.expect(kept[0].value.shared != null);
}

test "digest volume: a written file's digest lands in its volume index even when the shared index already lends it" {
    if (!descriptor.persistent) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var c = try Case.init(a, &tmp);
    defer c.file.close(t.io);
    const live = try cache.Key.of(c.file, t.io);
    var sha: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash("first", &sha, .{});
    try legacy(a, c.root, &.{.{ .key = live, .value = .{ .sha256 = sha } }});
    const before = try index(a, c.root);
    try c.on(one).remember(a, t.io, c.path, live, sha);
    const kept = try records(a, try cache.volumeRoot(a, c.root, one));
    try t.expectEqual(@as(usize, 1), kept.len);
    try t.expectEqual(@as(u64, 0), kept[0].key.device);
    try t.expectEqual(sha, kept[0].value.sha256);
    try t.expectEqualSlices(u8, before, try index(a, c.root));
    try t.expect(c.calls == 0);
}

test "digest volume: a record survives a remount that renumbers st_dev under the same volume UUID" {
    if (!descriptor.persistent) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var c = try Case.init(a, &tmp);
    defer c.file.close(t.io);
    defer descriptor.renumber = 0;
    const first = try c.get(one, false);
    _ = try c.get(null, false);
    descriptor.renumber = 2;
    const live = try cache.Key.of(c.file, t.io);
    try t.expectEqual(first.key.device + 2, live.device);
    try t.expect((try c.on(one).lookupFile(a, t.io, c.file)).?.key.equal(live));
    try t.expect((try c.on(one).checkedFile(a, t.io, c.file)) != null);
    try t.expect((try c.get(one, false)).hit and c.calls == 2);
    try t.expect(try c.on(null).checkedFile(a, t.io, c.file) == null);
    try t.expect(!(try c.get(null, false)).hit and c.calls == 3);
}

test "digest volume: source and generated records survive restart without crossing namespaces or volumes" {
    if (!descriptor.persistent) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var c = try Case.init(a, &tmp);
    defer c.file.close(t.io);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "pack", .data = "other" });
    const pack_path = try tmp.dir.realPathFileAlloc(t.io, "pack", a);
    const pack = try tmp.dir.openFile(t.io, "pack", .{});
    defer pack.close(t.io);
    const generated = try cache.generatedRoot(a, c.root);
    const roots = [_][]const u8{ c.root, generated };
    const paths = [_][]const u8{ c.path, pack_path };
    const files = [_]Io.File{ c.file, pack };
    var original: [2]cache.Result = undefined;
    for (roots, paths, &original) |root, path, *result| {
        const before: cache.Cache = .{ .root = root, .pin = .{ .id = one } };
        result.* = try before.get(a, t.io, path, false, Reader{ .calls = &c.calls });
        try t.expect(!result.hit);
    }
    defer descriptor.renumber = 0;
    descriptor.renumber = 17;
    for (roots, files, original, 0..) |root, file, before, i| {
        const restarted: cache.Cache = .{ .root = root, .pin = .{ .id = one } };
        const hit = (try restarted.checkedFile(a, t.io, file)).?;
        try t.expectEqual(before.value.sha256, hit.value.sha256);
        try t.expectEqual(before.key.device + 17, hit.key.device);
        try t.expect(hit.key.equal(try cache.Key.of(file, t.io)));
        try t.expect(try restarted.checkedFile(a, t.io, files[1 - i]) == null);
        const other: cache.Cache = .{ .root = root, .pin = .{ .id = two } };
        try t.expect(try other.checkedFile(a, t.io, file) == null);
        const unscoped: cache.Cache = .{ .root = root, .pin = .{ .id = null } };
        try t.expect(try unscoped.checkedFile(a, t.io, file) == null);
    }
    try tmp.dir.writeFile(t.io, .{ .sub_path = "file", .data = "changed" });
    try t.expectError(error.DigestFileChanged, c.on(one).checkedFile(a, t.io, c.file));
    const pack_cache: cache.Cache = .{ .root = generated, .pin = .{ .id = one } };
    try t.expect((try pack_cache.checkedFile(a, t.io, pack)) != null);
    try t.expectEqual(@as(usize, 2), c.calls);
}

test "digest volume: a failed volume probe is an error, not a file without a volume" {
    if (!descriptor.persistent) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var c = try Case.init(a, &tmp);
    defer c.file.close(t.io);
    _ = try c.get(one, false);
    const broken: cache.Cache = .{ .root = c.root, .pin = .{ .id = one, .broken = true } };
    try t.expectError(error.DigestVolumeFailed, broken.lookupFile(a, t.io, c.file));
    try t.expectError(error.DigestVolumeFailed, broken.checkedFile(a, t.io, c.file));
    try t.expectError(error.DigestVolumeFailed, broken.get(a, t.io, c.path, false, Reader{ .calls = &c.calls }));
    try t.expectError(error.DigestVolumeFailed, broken.remember(a, t.io, c.path, try cache.Key.of(c.file, t.io), @splat(0)));
    try t.expect(c.calls == 1);
}

test "digest volume: a written digest that an exact record contradicts is refused" {
    if (!descriptor.persistent) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var c = try Case.init(a, &tmp);
    defer c.file.close(t.io);
    const live = try cache.Key.of(c.file, t.io);
    var sha: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash("first", &sha, .{});
    try legacy(a, c.root, &.{.{ .key = live, .value = .{ .sha256 = @splat(5) } }});
    try t.expectError(error.DigestFileChanged, c.on(one).remember(a, t.io, c.path, live, sha));
    try t.expectError(error.FileNotFound, index(a, try cache.volumeRoot(a, c.root, one)));
    try legacy(a, c.root, &.{});
    try c.on(one).remember(a, t.io, c.path, live, sha);
    try t.expectError(error.DigestFileChanged, c.on(one).remember(a, t.io, c.path, live, @splat(6)));
}

test "digest volume: a macOS file reports its APFS volume UUID and a Linux file its local file system identity" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "file", .data = "first" });
    const file = try tmp.dir.openFile(t.io, "file", .{});
    defer file.close(t.io);
    const id = try descriptor.volume(file);
    if (builtin.os.tag == .linux) {
        if (!descriptor.linux_statfs) return error.SkipZigTest;
        // A temp directory on overlayfs, tmpfs, NFS or FUSE has no scoped identity and keeps the device key.
        if (id == null) return error.SkipZigTest;
        try t.expectEqual(id, try descriptor.volume(file));
        return;
    }
    if (builtin.os.tag != .macos) return t.expect(id == null);
    try t.expectEqual(id, try descriptor.volume(file));
    try t.expectEqual(try oracle(&tmp), id);
}

/// diskutil's VolumeUUID for the APFS mount that df names, or null for other file systems; skips without the tools.
fn oracle(tmp: *t.TmpDir) !?[16]u8 {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const file = try tmp.dir.realPathFileAlloc(t.io, "file", a);
    const df = try tool(a, &.{ "df", "-P", file });
    var lines = std.mem.splitScalar(u8, std.mem.trimEnd(u8, df, "\n"), '\n');
    _ = lines.next();
    const row = lines.next() orelse return error.TestUnexpectedResult;
    const mount = std.mem.trimStart(u8, row[(std.mem.indexOfScalar(u8, row, '%') orelse return error.TestUnexpectedResult) + 1 ..], " ");
    const info = try tool(a, &.{ "diskutil", "info", "-plist", mount });
    if (!std.mem.eql(u8, field(info, "FilesystemType") orelse "", "apfs")) return null;
    const text = field(info, "VolumeUUID") orelse return null;
    var hex: [32]u8 = undefined;
    var n: usize = 0;
    for (text) |ch| if (ch != '-') {
        if (n == hex.len) return error.TestUnexpectedResult;
        hex[n] = std.ascii.toLower(ch);
        n += 1;
    };
    var id: [16]u8 = undefined;
    _ = try std.fmt.hexToBytes(&id, hex[0..n]);
    return id;
}

fn tool(a: std.mem.Allocator, argv: []const []const u8) ![]const u8 {
    const run = std.process.run(a, t.io, .{ .argv = argv, .timeout = .{ .duration = .{ .raw = .fromSeconds(30), .clock = .awake } } }) catch |err|
        return if (err == error.FileNotFound) error.SkipZigTest else err;
    if (run.term != .exited or run.term.exited != 0) return error.SkipZigTest;
    return run.stdout;
}

fn field(plist: []const u8, key: []const u8) ?[]const u8 {
    var tag: [64]u8 = undefined;
    const at = std.mem.indexOf(u8, plist, std.fmt.bufPrint(&tag, "<key>{s}</key>", .{key}) catch return null) orelse return null;
    const open = (std.mem.indexOfPos(u8, plist, at, "<string>") orelse return null) + "<string>".len;
    return plist[open .. std.mem.indexOfScalarPos(u8, plist, open, '<') orelse return null];
}
