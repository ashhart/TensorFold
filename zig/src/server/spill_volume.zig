//! #7447: the default spill root's filesystem, so a RAM-backed $HOME (tmpfs, ramfs) is not mistaken for an SSD.
const std = @import("std");
const builtin = @import("builtin");

/// statfs f_type of tmpfs (linux/magic.h TMPFS_MAGIC).
pub const tmpfs_magic: u32 = 0x01021994;
/// statfs f_type of ramfs (linux/magic.h RAMFS_MAGIC).
pub const ramfs_magic: u32 = 0x858458f6;

/// Where a path's bytes live: RAM (tmpfs, ramfs), another filesystem, or not known (no probe, or it failed).
pub const Volume = enum { tmpfs, ramfs, other, unknown };

/// One statfs answer: the filesystem's magic, the path is missing (its parent is asked next), or a failure.
pub const Answer = union(enum) { magic: u64, missing, failed };

/// A statfs of one NUL-terminated path.
pub const Probe = *const fn (path: [:0]const u8) Answer;

/// The volume a filesystem magic names; the kernel's word is compared in its low 32 bits, as linux/magic.h writes it.
pub fn classify(magic: u64) Volume {
    const low: u32 = @truncate(magic);
    if (low == tmpfs_magic) return .tmpfs;
    if (low == ramfs_magic) return .ramfs;
    return .other;
}

/// Whether a volume keeps its files in RAM.
pub fn ram(v: Volume) bool {
    return v == .tmpfs or v == .ramfs;
}

/// The volume of `path`, or of its nearest existing ancestor while the spill directory is not made yet.
pub fn resolve(path: []const u8, probe: Probe) Volume {
    var buf: [std.fs.max_path_bytes + 1]u8 = undefined;
    var at: ?[]const u8 = path;
    while (at) |p| : (at = std.fs.path.dirname(p)) {
        if (p.len == 0 or p.len >= buf.len) return .unknown;
        @memcpy(buf[0..p.len], p);
        buf[p.len] = 0;
        switch (probe(buf[0..p.len :0])) {
            .magic => |m| return classify(m),
            .missing => {},
            .failed => return .unknown,
        }
    }
    return .unknown;
}

/// Where statfs is asked: Linux on x86_64 and aarch64, whose struct statfs starts with a word-wide f_type.
pub const probed = builtin.os.tag == .linux and (builtin.cpu.arch == .x86_64 or builtin.cpu.arch == .aarch64);

/// The volume of `path` where `probed`; elsewhere unknown, so the default is as before.
pub fn of(path: []const u8) Volume {
    if (comptime !probed) return .unknown;
    return resolve(path, linuxStatfs);
}

/// statfs(2) of `path` where `probed`.
pub fn linuxStatfs(path: [:0]const u8) Answer {
    if (comptime !probed) return .failed;
    const linux = std.os.linux;
    var words: [32]usize = undefined; // 120 bytes of struct statfs on both, f_type first
    const rc = linux.syscall2(.statfs, @intFromPtr(path.ptr), @intFromPtr(&words));
    return switch (linux.errno(rc)) {
        .SUCCESS => .{ .magic = words[0] },
        .NOENT => .missing,
        else => .failed,
    };
}
