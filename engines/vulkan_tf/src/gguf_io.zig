//! Streaming OS file and buffered reader primitives for GGUF.
const std = @import("std");
const owner = @import("gguf.zig");
const is_windows = owner.is_windows;
const MAX_STREAM_CHUNK = owner.MAX_STREAM_CHUNK;
const Error = owner.Error;

pub const win = struct {
    pub const HANDLE = *anyopaque;
    pub const BOOL = i32;
    pub const DWORD = u32;
    pub const GENERIC_READ: DWORD = 0x80000000;
    pub const FILE_SHARE_READ: DWORD = 0x00000001;
    pub const OPEN_EXISTING: DWORD = 3;
    pub const FILE_ATTRIBUTE_NORMAL: DWORD = 0x00000080;
    pub const FILE_FLAG_SEQUENTIAL_SCAN: DWORD = 0x08000000;
    pub const FILE_BEGIN: DWORD = 0;
    pub const INVALID_HANDLE_VALUE: usize = std.math.maxInt(usize);

    pub extern "kernel32" fn CreateFileA(
        lpFileName: [*:0]const u8,
        dwDesiredAccess: DWORD,
        dwShareMode: DWORD,
        lpSecurityAttributes: ?*anyopaque,
        dwCreationDisposition: DWORD,
        dwFlagsAndAttributes: DWORD,
        hTemplateFile: ?HANDLE,
    ) callconv(.winapi) HANDLE;
    pub extern "kernel32" fn CloseHandle(hObject: HANDLE) callconv(.winapi) BOOL;
    pub extern "kernel32" fn GetFileSizeEx(hFile: HANDLE, lpFileSize: *i64) callconv(.winapi) BOOL;
    pub extern "kernel32" fn SetFilePointerEx(
        hFile: HANDLE,
        liDistanceToMove: i64,
        lpNewFilePointer: ?*i64,
        dwMoveMethod: DWORD,
    ) callconv(.winapi) BOOL;
    pub extern "kernel32" fn ReadFile(
        hFile: HANDLE,
        lpBuffer: [*]u8,
        nNumberOfBytesToRead: DWORD,
        lpNumberOfBytesRead: *DWORD,
        lpOverlapped: ?*anyopaque,
    ) callconv(.winapi) BOOL;
};

pub const posix = struct {
    pub const O_RDONLY: c_int = 0;
    pub const SEEK_END: c_int = 2;

    pub extern "c" fn open(path: [*:0]const u8, flags: c_int, ...) c_int;
    pub extern "c" fn close(fd: c_int) c_int;
    pub extern "c" fn lseek(fd: c_int, offset: i64, whence: c_int) i64;
    pub extern "c" fn pread(fd: c_int, buf: [*]u8, count: usize, offset: i64) isize;
};

pub const RawFile = struct {
    win_h: if (is_windows) ?win.HANDLE else void = if (is_windows) null else {},
    fd: if (is_windows) void else c_int = if (is_windows) {} else -1,
    size: u64 = 0,

    pub fn open(a: std.mem.Allocator, path: []const u8) Error!RawFile {
        const zpath = try a.dupeSentinel(u8, path, 0);
        defer a.free(zpath);

        if (comptime is_windows) {
            const h = win.CreateFileA(
                zpath.ptr,
                win.GENERIC_READ,
                win.FILE_SHARE_READ,
                null,
                win.OPEN_EXISTING,
                win.FILE_ATTRIBUTE_NORMAL | win.FILE_FLAG_SEQUENTIAL_SCAN,
                null,
            );
            if (@intFromPtr(h) == win.INVALID_HANDLE_VALUE) return error.FileNotFound;
            var sz: i64 = 0;
            if (win.GetFileSizeEx(h, &sz) == 0 or sz < 0) {
                _ = win.CloseHandle(h);
                return error.IoFailed;
            }
            if (sz == 0) {
                _ = win.CloseHandle(h);
                return error.EmptyFile;
            }
            return .{ .win_h = h, .size = @intCast(sz) };
        } else {
            const fd = posix.open(zpath.ptr, posix.O_RDONLY);
            if (fd < 0) return error.FileNotFound;
            const sz = posix.lseek(fd, 0, posix.SEEK_END);
            if (sz < 0) {
                _ = posix.close(fd);
                return error.IoFailed;
            }
            if (sz == 0) {
                _ = posix.close(fd);
                return error.EmptyFile;
            }
            return .{ .fd = fd, .size = @intCast(sz) };
        }
    }

    pub fn close(self: *RawFile) void {
        if (comptime is_windows) {
            if (self.win_h) |h| {
                _ = win.CloseHandle(h);
                self.win_h = null;
            }
        } else {
            if (self.fd >= 0) {
                _ = posix.close(self.fd);
                self.fd = -1;
            }
        }
    }

    pub fn readAt(self: *RawFile, offset: u64, dst: []u8) Error!void {
        if (offset > self.size or dst.len > self.size - offset) return error.UnexpectedEof;
        if (dst.len == 0) return;

        if (comptime is_windows) {
            const h = self.win_h orelse return error.IoFailed;
            if (offset > std.math.maxInt(i64)) return error.OutOfBounds;
            if (win.SetFilePointerEx(h, @intCast(offset), null, win.FILE_BEGIN) == 0) {
                return error.IoFailed;
            }
            var off: usize = 0;
            while (off < dst.len) {
                const chunk: u32 = @intCast(@min(dst.len - off, MAX_STREAM_CHUNK));
                var got: u32 = 0;
                if (win.ReadFile(h, dst.ptr + off, chunk, &got, null) == 0 or got == 0) {
                    return error.IoFailed;
                }
                off += got;
            }
        } else {
            if (self.fd < 0) return error.IoFailed;
            var off: usize = 0;
            while (off < dst.len) {
                const cur_pos = offset + @as(u64, off);
                if (cur_pos > std.math.maxInt(i64)) return error.OutOfBounds;
                const chunk = @min(dst.len - off, MAX_STREAM_CHUNK);
                const n = posix.pread(self.fd, dst.ptr + off, chunk, @intCast(cur_pos));
                if (n <= 0) return error.IoFailed;
                off += @intCast(n);
            }
        }
    }
};

pub const BufferedReader = struct {
    file: *RawFile,
    buf: []u8,
    file_pos: u64 = 0,
    pos: usize = 0,
    len: usize = 0,

    pub fn currentOffset(self: *const BufferedReader) u64 {
        return self.file_pos + @as(u64, self.pos);
    }

    pub fn remainingFile(self: *const BufferedReader) u64 {
        const cur = self.currentOffset();
        return if (cur <= self.file.size) self.file.size - cur else 0;
    }

    pub fn refill(self: *BufferedReader) Error!void {
        const cur = self.currentOffset();
        if (cur >= self.file.size) return error.UnexpectedEof;
        const to_read: usize = @intCast(@min(@as(u64, self.buf.len), self.file.size - cur));
        try self.file.readAt(cur, self.buf[0..to_read]);
        self.file_pos = cur;
        self.pos = 0;
        self.len = to_read;
    }

    pub fn readBytes(self: *BufferedReader, dst: []u8) Error!void {
        if (dst.len == 0) return;
        if (dst.len > self.remainingFile()) return error.UnexpectedEof;
        const avail = self.len - self.pos;
        if (dst.len <= avail) {
            @memcpy(dst, self.buf[self.pos .. self.pos + dst.len]);
            self.pos += dst.len;
            return;
        }
        var out_off: usize = 0;
        if (avail > 0) {
            @memcpy(dst[0..avail], self.buf[self.pos..self.len]);
            self.pos = self.len;
            out_off = avail;
        }
        const rem = dst.len - out_off;
        if (rem >= self.buf.len) {
            const cur = self.currentOffset();
            try self.file.readAt(cur, dst[out_off..]);
            self.file_pos = cur + @as(u64, rem);
            self.pos = 0;
            self.len = 0;
            return;
        }
        while (out_off < dst.len) {
            try self.refill();
            const take = @min(dst.len - out_off, self.len - self.pos);
            @memcpy(dst[out_off .. out_off + take], self.buf[self.pos .. self.pos + take]);
            self.pos += take;
            out_off += take;
        }
    }

    pub fn readInt(self: *BufferedReader, comptime T: type) Error!T {
        const n = @sizeOf(T);
        if (self.len - self.pos >= n) {
            const val = std.mem.readInt(T, self.buf[self.pos..][0..n], .little);
            self.pos += n;
            return val;
        }
        var raw: [n]u8 = undefined;
        try self.readBytes(&raw);
        return std.mem.readInt(T, &raw, .little);
    }

    pub fn readF32(self: *BufferedReader) Error!f32 {
        return @bitCast(try self.readInt(u32));
    }

    pub fn readF64(self: *BufferedReader) Error!f64 {
        return @bitCast(try self.readInt(u64));
    }

    pub fn skip(self: *BufferedReader, n: u64) Error!void {
        if (n == 0) return;
        const avail: u64 = self.len - self.pos;
        if (n <= avail) {
            self.pos += @intCast(n);
            return;
        }
        const cur = self.currentOffset();
        const target = std.math.add(u64, cur, n) catch return error.UnexpectedEof;
        if (target > self.file.size) return error.UnexpectedEof;
        self.file_pos = target;
        self.pos = 0;
        self.len = 0;
    }

    pub fn readStringAlloc(self: *BufferedReader, a: std.mem.Allocator) Error![]u8 {
        const slen = try self.readInt(u64);
        if (slen > self.remainingFile()) return error.UnexpectedEof;
        if (slen > std.math.maxInt(usize)) return error.InvalidMetadata;
        const out = try a.alloc(u8, @intCast(slen));
        errdefer a.free(out);
        try self.readBytes(out);
        return out;
    }

    pub fn skipString(self: *BufferedReader) Error!void {
        const slen = try self.readInt(u64);
        try self.skip(slen);
    }
};

test {
    _ = @import("gguf_reader_eof_test.zig");
}
