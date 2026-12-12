//! Verify streamed bytes and sealed trailers without retaining the complete image.
const std = @import("std");
const platform = @import("sys");
const file = @import("rows_file.zig");

pub fn chunk(f: anytype, bytes: []const u8, offset: u64) !void {
    const w = &f.writer.?;
    const path = w.tmp[0..w.tmp_len :0];
    const fd = platform.c.openat(w.dir_fd, path.ptr, .{ .ACCMODE = .RDONLY, .NOFOLLOW = true, .CLOEXEC = true }, @as(platform.c.mode_t, 0));
    if (fd < 0) return error.VerifyFailed;
    defer _ = platform.c.close(fd);
    var at = offset;
    try compare(fd, bytes, &at);
}

pub fn sealed(f: anytype, payload_len: u64) !void {
    const w = &f.writer.?;
    const path = w.tmp[0..w.tmp_len :0];
    var o = file.openAt(w.dir_fd, path.ptr, if (f.trailer.kind == @backingInt(file.Kind.state)) .state else .block, f.trailer.name) catch return error.VerifyFailed;
    defer o.close();
    var expected = f.trailer;
    expected.payload = payload_len;
    expected.payload_hash = w.hash.final();
    var hash = std.hash.Wyhash.init(1);
    for (f.meta) |m| {
        expected.meta += m.len;
        hash.update(m);
    }
    expected.meta_hash = hash.final();
    if (!std.mem.eql(u8, std.mem.asBytes(&expected), std.mem.asBytes(&o.trailer))) return error.VerifyFailed;
    const fd = platform.c.openat(w.dir_fd, path.ptr, .{ .ACCMODE = .RDONLY, .NOFOLLOW = true, .CLOEXEC = true }, @as(platform.c.mode_t, 0));
    if (fd < 0) return error.VerifyFailed;
    defer _ = platform.c.close(fd);
    var offset = payload_len;
    for (f.meta) |m| try compare(fd, m, &offset);
}

fn compare(fd: c_int, bytes: []const u8, offset: *u64) !void {
    var buf: [64 << 10]u8 = undefined;
    var done: usize = 0;
    while (done < bytes.len) {
        const n = platform.c.pread(fd, &buf, @min(buf.len, bytes.len - done), @intCast(offset.*));
        if (n < 0 and platform.c.errno(n) == .INTR) continue;
        if (n <= 0) return error.VerifyFailed;
        const got: usize = @intCast(n);
        if (!std.mem.eql(u8, bytes[done..][0..got], buf[0..got])) return error.VerifyFailed;
        done += got;
        offset.* += got;
    }
}
