//! Linux volume identities from `statfs` `f_fsid` keep digest records across st_dev renumbering.
const std = @import("std");
const builtin = @import("builtin");
const cache = @import("digest_cache.zig");
const descriptor = @import("digest_key.zig");
const t = std.testing;
const Io = std.Io;

const Reader = struct {
    calls: *usize,
    pub fn read(r: Reader, file: Io.File, size: u64) !cache.Value {
        r.calls.* += 1;
        var bytes: [64]u8 = undefined;
        const n = try file.readPositionalAll(t.io, bytes[0..@intCast(size)], 0);
        var value: cache.Value = .{ .sha256 = undefined };
        std.crypto.hash.sha2.Sha256.hash(bytes[0..n], &value.sha256, .{});
        return value;
    }
};

fn linuxReady() bool {
    if (comptime builtin.os.tag != .linux) return false;
    return descriptor.linux_statfs;
}

test "digest linux volume: a record survives a simulated remount that renumbers st_dev" {
    if (!linuxReady()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "file", .data = "weights" });
    const base = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    const path = try std.fs.path.join(a, &.{ base, "file" });
    const file = try tmp.dir.openFile(t.io, "file", .{});
    defer file.close(t.io);
    // A temp directory on overlayfs, tmpfs, NFS or FUSE has no scoped identity, so this check does not apply.
    const id = (try descriptor.volume(file)) orelse return error.SkipZigTest;
    const c: cache.Cache = .{ .root = try std.fs.path.join(a, &.{ base, "cache" }) };
    var calls: usize = 0;
    const first = try c.get(a, t.io, path, false, Reader{ .calls = &calls });
    try t.expect(!first.hit and calls == 1);
    const own = try cache.volumeRoot(a, c.root.?, id);
    const index = try std.fs.path.join(a, &.{ own, "index.bin" });
    const bytes = try Io.Dir.cwd().readFileAlloc(t.io, index, a, .limited(cache.max_bytes));
    const kept = (try cache.decode(a, bytes)).items;
    try t.expectEqual(@as(usize, 1), kept.len);
    try t.expectEqual(@as(u64, 0), kept[0].key.device);
    const shared = try std.fs.path.join(a, &.{ c.root.?, "index.bin" });
    try t.expectError(error.FileNotFound, Io.Dir.cwd().openFile(t.io, shared, .{}));
    defer descriptor.renumber = 0;
    descriptor.renumber = 5;
    const live = try cache.Key.of(file, t.io);
    try t.expectEqual(first.key.device + 5, live.device);
    try t.expectEqual(id, try descriptor.volume(file));
    try t.expect((try c.lookupFile(a, t.io, file)).?.key.equal(live));
    try t.expect((try c.checkedFile(a, t.io, file)) != null);
    const again = try c.get(a, t.io, path, false, Reader{ .calls = &calls });
    try t.expect(again.hit and calls == 1);
    try t.expectEqual(first.value.sha256, again.value.sha256);
}

test "digest linux volume: file systems without a stable local identity and a zero f_fsid keep the device key" {
    if (!linuxReady()) return error.SkipZigTest;
    const fsid: [2]i32 = .{ 0x1234, -5 };
    const unscoped = [_]u64{
        0x6969, 0xff534d42, 0xfe534d42, 0x65735546, // nfs, cifs, smb2, fuse
        0x9fa0, 0x4d44, 0x01021997, // proc, xattr, v9fs
        0x58465342, 0xf2f52010, 0x3434, // xfs, f2fs and nilfs2 derive f_fsid from the block device number
        0x01021994, 0x858458f6, // tmpfs gets a new random UUID per mount, and ramfs always reports zero
        0xca451a4e, // bcachefs shares f_fsid across subvolumes whose snapshots share inode stamps
    };
    for (unscoped) |kind| try t.expect(descriptor.linuxIdentity(kind, fsid) == null);
    for ([_]u64{ 0xef53, 0x9123683e, 0x2fc12fc1, 0x3153464a, 0x24051905 }) |kind| {
        try t.expect(descriptor.linuxIdentity(kind, .{ 0, 0 }) == null);
        try t.expect(descriptor.linuxIdentity(kind, fsid) != null);
    }
    const proc = Io.Dir.cwd().openFile(t.io, "/proc/self/cmdline", .{}) catch return error.SkipZigTest;
    defer proc.close(t.io);
    try t.expect(try descriptor.volume(proc) == null);
}

test "digest linux volume: identities are stable per file system and differ by file system and f_fsid" {
    if (!linuxReady()) return error.SkipZigTest;
    const ext4 = descriptor.linuxIdentity(0xef53, .{ 7, 9 }).?;
    try t.expectEqual(ext4, descriptor.linuxIdentity(0xef53, .{ 7, 9 }).?);
    try t.expect(!std.mem.eql(u8, &ext4, &descriptor.linuxIdentity(0x9123683e, .{ 7, 9 }).?));
    try t.expect(!std.mem.eql(u8, &ext4, &descriptor.linuxIdentity(0xef53, .{ 7, 10 }).?));
    try t.expect(!std.mem.eql(u8, &ext4, &descriptor.linuxIdentity(0xef53, .{ 8, 9 }).?));
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "file", .data = "weights" });
    const file = try tmp.dir.openFile(t.io, "file", .{});
    defer file.close(t.io);
    const here = (try descriptor.volume(file)) orelse return error.SkipZigTest;
    try t.expectEqual(here, try descriptor.volume(file));
}

test "digest linux volume: a tmpfs file under /dev/shm keeps the device key" {
    if (comptime builtin.os.tag != .linux) return error.SkipZigTest;
    if (!linuxReady()) return error.SkipZigTest;
    var dir = Io.Dir.cwd().openDir(t.io, "/dev/shm", .{}) catch return error.SkipZigTest;
    defer dir.close(t.io);
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const name = try std.fmt.allocPrint(t.allocator, "digest-linux-volume-{x}", .{tmp.sub_path});
    defer t.allocator.free(name);
    const created: Io.Dir.WriteFileOptions = .{
        .sub_path = name,
        .data = "weights",
        .flags = .{ .exclusive = true },
    };
    dir.writeFile(t.io, created) catch return error.SkipZigTest;
    defer dir.deleteFile(t.io, name) catch {};
    const file = try dir.openFile(t.io, name, .{});
    defer file.close(t.io);
    var words: [16]usize = undefined; // 120 bytes of struct statfs on 64-bit x86_64 and aarch64, f_type first
    const linux = std.os.linux;
    const probed = linux.syscall2(.fstatfs, @intCast(file.handle), @intFromPtr(&words));
    if (linux.errno(probed) != .SUCCESS) return error.SkipZigTest;
    if (words[0] != 0x01021994) return error.SkipZigTest;
    try t.expect(try descriptor.volume(file) == null);
}

test "digest linux volume: distinct Btrfs f_fsid values keep separate volume indexes" {
    if (!linuxReady()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const left = descriptor.linuxIdentity(0x9123683e, .{ 0x51, 0x62 }).?;
    const right = descriptor.linuxIdentity(0x9123683e, .{ 0x51, 0x63 }).?;
    try t.expect(!std.mem.eql(u8, &left, &right));
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "file", .data = "weights" });
    const base = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    const path = try std.fs.path.join(a, &.{ base, "file" });
    const root = try std.fs.path.join(a, &.{ base, "cache" });
    const file = try tmp.dir.openFile(t.io, "file", .{});
    defer file.close(t.io);
    const one: cache.Cache = .{ .root = root, .pin = .{ .id = left } };
    const other: cache.Cache = .{ .root = root, .pin = .{ .id = right } };
    var calls: usize = 0;
    try t.expect(!(try one.get(a, t.io, path, false, Reader{ .calls = &calls })).hit and calls == 1);
    try t.expect((try one.lookupFile(a, t.io, file)) != null);
    try t.expect(try other.lookupFile(a, t.io, file) == null);
    try t.expect(try other.checkedFile(a, t.io, file) == null);
    try t.expect(!(try other.get(a, t.io, path, false, Reader{ .calls = &calls })).hit and calls == 2);
    try t.expect((try one.get(a, t.io, path, false, Reader{ .calls = &calls })).hit and calls == 2);
    const left_root = try cache.volumeRoot(a, root, left);
    const right_root = try cache.volumeRoot(a, root, right);
    try t.expect(!std.mem.eql(u8, left_root, right_root));
    for ([_][]const u8{ left_root, right_root }) |own| {
        const index = try std.fs.path.join(a, &.{ own, "index.bin" });
        const bytes = try Io.Dir.cwd().readFileAlloc(t.io, index, a, .limited(cache.max_bytes));
        try t.expectEqual(@as(usize, 1), (try cache.decode(a, bytes)).items.len);
    }
}

test "digest linux volume: a negative descriptor fails the volume probe instead of panicking" {
    if (comptime builtin.os.tag != .linux) return error.SkipZigTest;
    if (!linuxReady()) return error.SkipZigTest;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "file", .data = "weights" });
    var file = try tmp.dir.openFile(t.io, "file", .{});
    defer file.close(t.io);
    const opened = file.handle;
    file.handle = -1;
    const probed = descriptor.volume(file);
    file.handle = opened;
    try t.expectError(error.DigestVolumeFailed, probed);
}
