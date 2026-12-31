//! Descriptor identity for persistent digest reuse; timestamps retain nanosecond precision.
const std = @import("std");
const builtin = @import("builtin");

pub const persistent = builtin.os.tag == .linux or builtin.os.tag == .macos;

/// Tests add this to every live st_dev to stand in for a remount; it does not exist outside tests.
pub var renumber: if (builtin.is_test) u64 else void = if (builtin.is_test) 0 else {};

fn shift() u64 {
    return if (builtin.is_test) renumber else 0;
}

pub const Key = struct {
    device: u64,
    inode: u128,
    size: u64,
    mtime: i128,
    ctime: i128,

    pub fn of(file: std.Io.File, io: std.Io) !Key {
        if (comptime persistent) return ofHandle(file.handle);
        const s = try file.stat(io);
        if (s.kind != .file) return error.DigestNotRegular;
        return .{ .device = 0, .inode = @as(u64, @bitCast(s.inode)), .size = s.size, .mtime = s.mtime.toNanoseconds(), .ctime = s.ctime.toNanoseconds() };
    }

    /// The key of an open descriptor on Linux, Android and Darwin; other systems have none without an Io.
    pub fn ofHandle(fd: std.posix.fd_t) !Key {
        if (builtin.os.tag == .linux) {
            const linux = std.os.linux;
            var s: linux.Statx = undefined;
            const need: linux.STATX = .{ .TYPE = true, .INO = true, .SIZE = true, .MTIME = true, .CTIME = true };
            if (linux.errno(linux.statx(fd, "", linux.AT.EMPTY_PATH, need, &s)) != .SUCCESS)
                return error.DigestStatFailed;
            if (!s.mask.TYPE or !s.mask.INO or !s.mask.SIZE or !s.mask.MTIME or !s.mask.CTIME)
                return error.DigestStatIncomplete;
            if (s.mode & linux.S.IFMT != linux.S.IFREG) return error.DigestNotRegular;
            return .{ .device = ((@as(u64, s.dev_major) << 32) | s.dev_minor) +% shift(), .inode = s.ino, .size = s.size, .mtime = @as(i128, s.mtime.sec) * 1_000_000_000 + s.mtime.nsec, .ctime = @as(i128, s.ctime.sec) * 1_000_000_000 + s.ctime.nsec };
        }
        if (comptime builtin.os.tag.isDarwin()) {
            var s: std.c.Stat = undefined;
            if (std.c.fstat(fd, &s) != 0) return error.DigestStatFailed;
            if (s.mode & std.c.S.IFMT != std.c.S.IFREG or s.size < 0) return error.DigestNotRegular;
            return .{ .device = @as(u64, @as(u32, @bitCast(s.dev))) +% shift(), .inode = s.ino, .size = @intCast(s.size), .mtime = @as(i128, s.mtime().sec) * 1_000_000_000 + s.mtime().nsec, .ctime = @as(i128, s.ctime().sec) * 1_000_000_000 + s.ctime().nsec };
        }
        return error.DigestStatFailed;
    }

    pub fn equal(a: Key, b: Key) bool {
        return a.device == b.device and a.inode == b.inode and a.size == b.size and
            a.mtime == b.mtime and a.ctime == b.ctime;
    }
};

/// A local volume's stable identity outlives st_dev renumbering; null without one, else probe errors.
pub fn volume(file: std.Io.File) !?[16]u8 {
    if (builtin.os.tag == .linux) return linuxVolume(file);
    if (builtin.os.tag != .macos) return null;
    const mac = struct {
        const Statfs = extern struct {
            bsize: u32,
            iosize: i32,
            counts: [5]u64,
            fsid: [2]i32,
            owner: u32,
            kind: u32,
            flags: u32,
            subtype: u32,
            name: [16]u8,
            on: [1024]u8,
            from: [1024]u8,
            ext: u32,
            reserved: [7]u32,
        };
        const List = extern struct { count: u16 = groups, reserved: u16 = 0, common: u32 = returned, vol: u32 = info | uuid, dir: u32 = 0, file: u32 = 0, fork: u32 = 0 };
        const Reply = extern struct { len: u32, returned: [groups]u32, uuid: [16]u8 };
        const groups = 5;
        const returned = 0x80000000;
        const info = 0x80000000;
        const uuid = 0x00040000;
        const local = 0x00001000;
        extern "c" fn fstatfs(fd: c_int, buf: *Statfs) c_int;
        extern "c" fn @"fstatfs$INODE64"(fd: c_int, buf: *Statfs) c_int;
        extern "c" fn fgetattrlist(fd: c_int, list: *const List, buf: *Reply, size: usize, options: c_ulong) c_int;
    };
    comptime std.debug.assert(@sizeOf(mac.Statfs) == 2168);
    var fs: mac.Statfs = undefined;
    const statfs = if (builtin.cpu.arch == .x86_64) mac.@"fstatfs$INODE64" else mac.fstatfs;
    if (statfs(file.handle, &fs) != 0 or std.mem.indexOfScalar(u8, &fs.on, 0) == null) return error.DigestVolumeFailed;
    if (fs.flags & mac.local == 0 or !std.mem.eql(u8, std.mem.sliceTo(&fs.name, 0), "apfs")) return null;
    const root = std.c.open(@ptrCast(&fs.on), .{ .DIRECTORY = true, .CLOEXEC = true });
    if (root < 0) return switch (std.c.errno(root)) {
        .ACCES, .PERM => null,
        else => error.DigestVolumeFailed,
    };
    defer _ = std.c.close(root);
    var here: std.c.Stat = undefined;
    var there: std.c.Stat = undefined;
    if (std.c.fstat(file.handle, &here) != 0 or std.c.fstat(root, &there) != 0 or here.dev != there.dev) return error.DigestVolumeFailed;
    var reply: mac.Reply = undefined;
    if (mac.fgetattrlist(root, &.{}, &reply, @sizeOf(mac.Reply), 0) != 0 or reply.len < @offsetOf(mac.Reply, "uuid")) return error.DigestVolumeFailed;
    if (reply.returned[1] & mac.uuid == 0) return null;
    if (reply.len < @sizeOf(mac.Reply)) return error.DigestVolumeFailed;
    return if (std.mem.allEqual(u8, &reply.uuid, 0)) null else reply.uuid;
}

/// Linux `statfs` has word-wide fields on 64-bit x86_64 and aarch64; other Linux targets keep the device key.
pub const linux_statfs = builtin.os.tag == .linux and @sizeOf(usize) == 8 and
    (builtin.cpu.arch == .x86_64 or builtin.cpu.arch == .aarch64);

const LinuxStatfs = extern struct {
    kind: isize,
    bsize: isize,
    blocks: u64,
    bfree: u64,
    bavail: u64,
    files: u64,
    ffree: u64,
    fsid: [2]i32,
    namelen: isize,
    frsize: isize,
    flags: isize,
    spare: [4]isize,
};

/// A local Linux file system's `f_fsid`, which Btrfs varies by subvolume; null elsewhere keeps the device key.
fn linuxVolume(file: std.Io.File) !?[16]u8 {
    if (comptime !linux_statfs) return null;
    comptime std.debug.assert(@sizeOf(LinuxStatfs) == 120 and @offsetOf(LinuxStatfs, "fsid") == 56);
    var fs: LinuxStatfs = undefined;
    const linux = std.os.linux;
    const fd = @as(usize, @bitCast(@as(isize, file.handle)));
    if (linux.errno(linux.syscall2(.fstatfs, fd, @intFromPtr(&fs))) != .SUCCESS)
        return error.DigestVolumeFailed;
    return linuxIdentity(@bitCast(@as(isize, fs.kind)), fs.fsid);
}

/// Persistent local file systems whose `f_fsid` comes from a UUID or dataset, not a device number or a server.
pub fn linuxIdentity(kind: u64, fsid: [2]i32) ?[16]u8 {
    const local = [_]u64{
        0xef53, // ext2, ext3 and ext4
        0x9123683e, // btrfs, whose f_fsid also separates subvolumes that share inode numbers
        0x2fc12fc1, // zfs
        0x52654973, // reiserfs
        0x3153464a, // jfs
        0x24051905, // ubifs
    };
    if (std.mem.indexOfScalar(u64, &local, kind) == null) return null;
    if (fsid[0] == 0 and fsid[1] == 0) return null;
    var id: [16]u8 = @splat(0);
    std.mem.writeInt(u64, id[0..8], kind, .little);
    std.mem.writeInt(i32, id[8..12], fsid[0], .little);
    std.mem.writeInt(i32, id[12..16], fsid[1], .little);
    return id;
}
