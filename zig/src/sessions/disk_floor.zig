//! Best-effort filesystem reserve before opening a session's temporary file.
const std = @import("std");
const builtin = @import("builtin");
const linux = std.os.linux;

pub const supported = builtin.os.tag == .linux and (builtin.cpu.arch == .x86_64 or builtin.cpu.arch == .aarch64);

fn fits(available: u64, bytes: u64, floor: u64) bool {
    return available >= floor and bytes <= available - floor;
}

/// Probe failures fall through to the normal write path, which also handles concurrent writers.
pub fn check(fd: linux.fd_t, bytes: u64, floor: u64) error{NoSpaceLeft}!void {
    if (!supported or floor == 0) return;
    // The Linux x86_64 and aarch64 statfs ABI.
    const Statfs = extern struct {
        fs_type: i64,
        bsize: i64,
        blocks: u64,
        bfree: u64,
        bavail: u64,
        files: u64,
        ffree: u64,
        fsid: [2]i32,
        namelen: i64,
        frsize: i64,
        flags: i64,
        spare: [4]i64,
    };
    comptime std.debug.assert(@sizeOf(Statfs) == 120);
    var st: Statfs = undefined;
    const rc = linux.syscall2(.fstatfs, @intCast(fd), @intFromPtr(&st));
    if (linux.errno(rc) != .SUCCESS) return;
    const size = if (st.frsize > 0) st.frsize else st.bsize;
    if (size <= 0) return;
    const available = st.bavail *| @as(u64, @intCast(size));
    if (!fits(available, bytes, floor)) return error.NoSpaceLeft;
}

test "an exact reserve fits and a combined size past u64 is refused" {
    try std.testing.expect(fits(8192, 4096, 4096));
    try std.testing.expect(!fits(8191, 4096, 4096));
    try std.testing.expect(!fits(0, 1, 4096));
    const max = std.math.maxInt(u64);
    try std.testing.expect(!fits(max, 1, max));
}

test "a failed filesystem probe does not veto the write" {
    if (!supported) return error.SkipZigTest;
    try check(std.math.maxInt(linux.fd_t), 4096, std.math.maxInt(u64));
}
