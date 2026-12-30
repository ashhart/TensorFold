//! What a test that reads real files directly needs from the file system under it.
const std = @import("std");
const builtin = @import("builtin");

/// Linux: skips the calling test where the kernel itself refuses `path` an O_DIRECT open or an aligned direct read.
pub fn needDirect(path: [:0]const u8) !void {
    if (comptime builtin.os.tag != .linux) return;
    var block: [4096]u8 align(4096) = undefined;
    const fd = std.c.open(path, .{ .ACCMODE = .RDONLY, .CLOEXEC = true, .DIRECT = true });
    defer _ = if (fd >= 0) std.c.close(fd);
    if (fd >= 0 and std.c.pread(fd, &block, block.len, 0) >= 0) return;
    return if (std.c._errno().* == @backingInt(std.posix.E.INVAL)) error.SkipZigTest else error.OpenFailed;
}
