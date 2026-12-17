//! Platform-native cache-bypass file handle (Linux O_DIRECT, macOS F_NOCACHE, buffered fallback).

const std = @import("std");
const builtin = @import("builtin");

/// Platform-native alignment for direct reads (16 KiB F_NOCACHE on macOS, 4 KiB O_DIRECT elsewhere).
pub const alignment: usize = if (builtin.os.tag == .macos) 16384 else 4096;

/// Read-only file handle that requests OS page-cache bypass and truthfully records whether it took effect.
pub const DirectFile = struct {
    linux_fd: if (builtin.os.tag == .linux) std.os.linux.fd_t else void = if (builtin.os.tag == .linux) -1 else {},
    io_file: ?std.Io.File = null,
    direct_io: bool = false,

    /// Opens `name` inside `dir`, requesting O_DIRECT on Linux or F_NOCACHE on macOS.
    pub fn openInDir(io: std.Io, dir: std.Io.Dir, name: []const u8) !DirectFile {
        if (builtin.os.tag == .linux) {
            try io.checkCancel();
            if (name.len == 0 or name.len >= 255 or std.mem.indexOfScalar(u8, name, 0) != null) {
                return error.InvalidFileName;
            }
            var zbuf: [256]u8 = undefined;
            @memcpy(zbuf[0..name.len], name);
            zbuf[name.len] = 0;
            const zname: [*:0]const u8 = zbuf[0..name.len :0];
            const flags = std.os.linux.O{ .ACCMODE = .RDONLY, .CLOEXEC = true, .DIRECT = true };
            const rc = std.os.linux.openat(dir.handle, zname, flags, 0);
            if (std.os.linux.errno(rc) == .SUCCESS) {
                return .{ .linux_fd = @intCast(rc), .io_file = null, .direct_io = true };
            }
            const f = try dir.openFile(io, name, .{});
            return .{ .linux_fd = -1, .io_file = f, .direct_io = false };
        }
        const f = try dir.openFile(io, name, .{});
        errdefer f.close(io);
        if (builtin.os.tag == .macos) {
            const ok = std.c.fcntl(f.handle, std.c.F.NOCACHE, @as(c_int, 1)) == 0;
            return .{ .io_file = f, .direct_io = ok };
        }
        return .{ .io_file = f, .direct_io = false };
    }

    pub fn isDirect(self: *const DirectFile) bool {
        return self.direct_io;
    }

    /// Reads up to `buf.len` bytes at `offset`, falling back to buffered mode if O_DIRECT rejects a read.
    pub fn readPositionalAll(self: *DirectFile, io: std.Io, buf: []u8, offset: u64) !usize {
        if (builtin.os.tag == .linux and self.linux_fd >= 0) {
            return self.readLinux(io, buf, offset);
        }
        const f = self.io_file orelse return error.ClosedFile;
        return f.readPositionalAll(io, buf, offset);
    }

    pub fn close(self: *DirectFile, io: std.Io) void {
        if (builtin.os.tag == .linux and self.linux_fd >= 0) {
            _ = std.os.linux.close(self.linux_fd);
            self.linux_fd = -1;
        }
        if (self.io_file) |f| {
            f.close(io);
            self.io_file = null;
        }
        self.direct_io = false;
    }

    fn readLinux(self: *DirectFile, io: std.Io, buf: []u8, offset: u64) !usize {
        var got: usize = 0;
        while (got < buf.len) {
            try io.checkCancel();
            const cur_off = std.math.add(u64, offset, @intCast(got)) catch return error.Overflow;
            const i_off = std.math.cast(i64, cur_off) orelse return error.Overflow;
            const rc = std.os.linux.pread(self.linux_fd, buf.ptr + got, buf.len - got, i_off);
            const err = std.os.linux.errno(rc);
            if (err == .INTR) {
                try io.checkCancel();
                continue;
            }
            if (err == .INVAL and self.direct_io) {
                self.disableLinuxDirect();
                continue;
            }
            if (err != .SUCCESS) return error.ReadFailed;
            if (rc == 0) break;
            got += rc;
        }
        return got;
    }

    fn disableLinuxDirect(self: *DirectFile) void {
        if (builtin.os.tag != .linux or self.linux_fd < 0) return;
        const get_rc = std.os.linux.fcntl(self.linux_fd, std.os.linux.F.GETFL, 0);
        if (std.os.linux.errno(get_rc) == .SUCCESS) {
            const direct_bit: usize = @as(u32, @bitCast(std.os.linux.O{ .DIRECT = true }));
            _ = std.os.linux.fcntl(self.linux_fd, std.os.linux.F.SETFL, get_rc & ~direct_bit);
        }
        self.direct_io = false;
    }
};

/// Platform bypass hint carried by direct-IO slab read descriptors.
pub const PlatformHint = enum(u8) {
    o_direct,
    f_nocache,
    buffered,

    pub fn native() PlatformHint {
        return switch (builtin.os.tag) {
            .macos => .f_nocache,
            .linux, .windows => .o_direct,
            else => .buffered,
        };
    }
};

/// Overflow-safe align-up helper that returns error.Overflow near the integer limit.
pub fn alignForwardChecked(comptime T: type, value: T, align_bytes: T) !T {
    const rem = value % align_bytes;
    const pad: T = if (rem == 0) 0 else align_bytes - rem;
    return std.math.add(T, value, pad) catch return error.Overflow;
}

/// Aligned direct-IO slab read descriptor for F_NOCACHE or O_DIRECT cold slab fetches.
pub const DirectIoDescriptor = struct {
    aligned_offset: u64,
    aligned_len: usize,
    head_pad: usize,
    payload_len: usize,
    alignment: usize,
    hint: PlatformHint,

    pub fn plan(offset: u64, len: usize, align_bytes: usize) !DirectIoDescriptor {
        if (len == 0 or align_bytes < 512 or !std.math.isPowerOfTwo(align_bytes)) return error.InvalidDirectIoSpec;
        const align_u64: u64 = @intCast(align_bytes);
        const end = std.math.add(u64, offset, @intCast(len)) catch return error.Overflow;
        const lo = std.mem.alignBackward(u64, offset, align_u64);
        const hi = try alignForwardChecked(u64, end, align_u64);
        const aligned_len = std.math.cast(usize, hi - lo) orelse return error.Overflow;
        const head_pad: usize = @intCast(offset - lo);
        return .{
            .aligned_offset = lo,
            .aligned_len = aligned_len,
            .head_pad = head_pad,
            .payload_len = len,
            .alignment = align_bytes,
            .hint = PlatformHint.native(),
        };
    }

    /// Reads the aligned span from a std.Io.File into `scratch` and copies exact payload bytes into `dst`.
    pub fn readInto(self: DirectIoDescriptor, io: std.Io, file: std.Io.File, scratch: []u8, dst: []u8) !usize {
        if (dst.len < self.payload_len or scratch.len < self.aligned_len) return error.BufferTooSmall;
        if (!std.mem.isAligned(@intFromPtr(scratch.ptr), self.alignment)) return error.UnalignedBuffer;
        const got = try file.readPositionalAll(io, scratch[0..self.aligned_len], self.aligned_offset);
        const need = self.head_pad + self.payload_len;
        if (got < need) return error.UnexpectedEof;
        @memcpy(dst[0..self.payload_len], scratch[self.head_pad..need]);
        return self.payload_len;
    }

    /// Reads the aligned span from an OS cache-bypassing DirectFile into `scratch` and copies payload to `dst`.
    pub fn readDirectInto(
        self: DirectIoDescriptor,
        io: std.Io,
        file: *DirectFile,
        scratch: []u8,
        dst: []u8,
    ) !usize {
        if (dst.len < self.payload_len or scratch.len < self.aligned_len) return error.BufferTooSmall;
        if (!std.mem.isAligned(@intFromPtr(scratch.ptr), self.alignment)) return error.UnalignedBuffer;
        const got = try file.readPositionalAll(io, scratch[0..self.aligned_len], self.aligned_offset);
        const need = self.head_pad + self.payload_len;
        if (got < need) return error.UnexpectedEof;
        @memcpy(dst[0..self.payload_len], scratch[self.head_pad..need]);
        return self.payload_len;
    }
};
