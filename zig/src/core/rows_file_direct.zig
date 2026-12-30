//! Linux O_DIRECT aligned staging for row-file writes, with buffered fallback for custom hooks and tmpfs.
const std = @import("std");
const builtin = @import("builtin");
const platform = @import("sys");

const is_linux = builtin.os.tag == .linux;
const linux = if (is_linux) std.os.linux else struct {};
const direct_align: usize = 4096;
const buf_bytes: usize = 256 * 1024;
const durable = std.heap.page_allocator;

var cached_buf: std.atomic.Value(?[*]align(direct_align) u8) = .init(null);

extern "c" fn posix_fadvise(fd: c_int, offset: i64, len: i64, advice: c_int) c_int;

pub const State = struct {
    mode: enum { uninit, active, off } = .uninit,
    buf: ?[]align(direct_align) u8 = null,
    len: usize = 0,
    direct_written: u64 = 0,

    /// Returns the aligned staging buffer to the single-slot cache or frees it.
    pub fn deinit(s: *State) void {
        if (s.buf) |b| {
            if (cached_buf.cmpxchgStrong(null, b.ptr, .acq_rel, .monotonic) != null) durable.free(b);
        }
        s.buf = null;
        s.len = 0;
    }

    /// Buffers and flushes bytes through O_DIRECT when active, or writes directly through `io`.
    pub fn write(s: *State, fd: c_int, io: anytype, drop_cache: bool, default_write: bool, bytes: []const u8, written: *u64) !void {
        if (bytes.len == 0) return;
        if (comptime !is_linux) {
            try put(io, fd, bytes, written);
            return;
        }
        if (s.mode == .uninit) s.init(fd, drop_cache, default_write);
        if (s.mode != .active) {
            try put(io, fd, bytes, written);
            return;
        }
        const buf = s.buf.?;
        var rest = bytes;
        if (s.len == 0 and rest.len >= direct_align and (@intFromPtr(rest.ptr) & (direct_align - 1)) == 0) {
            const aligned = std.mem.alignBackward(usize, rest.len, direct_align);
            try s.flushDirect(fd, io, rest[0..aligned], written);
            rest = rest[aligned..];
            if (s.mode != .active) {
                if (rest.len > 0) try put(io, fd, rest, written);
                return;
            }
        }
        while (rest.len > 0) {
            const take = @min(rest.len, buf.len - s.len);
            @memcpy(buf[s.len .. s.len + take], rest[0..take]);
            s.len += take;
            rest = rest[take..];
            if (s.len == buf.len) {
                try s.flushDirect(fd, io, buf, written);
                s.len = 0;
                if (s.mode != .active) {
                    if (rest.len > 0) try put(io, fd, rest, written);
                    return;
                }
            }
        }
    }

    /// Flushes any staged bytes so a concurrent reader (such as chunk verification) sees them on disk.
    pub fn flush(s: *State, fd: c_int, io: anytype, written: *u64) !void {
        if (comptime !is_linux) return;
        if (s.mode != .active or s.len == 0) return;
        const buf = s.buf.?;
        const pending = s.len;
        s.len = 0;
        const aligned = std.mem.alignBackward(usize, pending, direct_align);
        if (aligned > 0) try s.flushDirect(fd, io, buf[0..aligned], written);
        const tail = buf[aligned..pending];
        if (tail.len > 0) {
            if (s.mode == .active) {
                if (!setDirect(fd, false)) return error.RowsWrite;
                s.mode = .off;
            }
            try put(io, fd, tail, written);
        }
    }

    /// Flushes staged bytes via padded O_DIRECT + ftruncate, syncs if requested, and drops residual pages.
    pub fn finish(s: *State, fd: c_int, io: anytype, drop_cache: bool, sync: bool, written: *u64) !void {
        defer s.deinit();
        if (comptime is_linux) {
            if (s.mode == .active) {
                const buf = s.buf.?;
                const pending = s.len;
                s.len = 0;
                if (pending > 0) {
                    const exact_size = s.direct_written + pending;
                    const padded = std.mem.alignForward(usize, pending, direct_align);
                    if (padded > pending) @memset(buf[pending..padded], 0);
                    try s.flushDirect(fd, io, buf[0..padded], written);
                    if (s.mode == .active) {
                        if (padded > pending) {
                            if (platform.c.ftruncate(fd, @intCast(exact_size)) != 0) return error.RowsWrite;
                            written.* = exact_size;
                        }
                        if (sync) try io.sync(io.ctx, fd);
                        return;
                    }
                    // Fallback wrote `padded` buffered bytes; trim back to exact file length.
                    if (padded > pending) {
                        if (platform.c.ftruncate(fd, @intCast(exact_size)) != 0) return error.RowsWrite;
                        written.* = exact_size;
                    }
                } else {
                    if (sync) try io.sync(io.ctx, fd);
                    return;
                }
            }
        }
        if (sync) try io.sync(io.ctx, fd);
        if (comptime is_linux) {
            if (drop_cache) {
                if (!sync) _ = platform.c.fdatasync(fd);
                _ = posix_fadvise(fd, 0, 0, 4);
            }
        }
    }

    fn init(s: *State, fd: c_int, drop_cache: bool, default_write: bool) void {
        if (!drop_cache or !default_write) {
            s.mode = .off;
            return;
        }
        if (!setDirect(fd, true)) {
            s.mode = .off;
            return;
        }
        if (cached_buf.swap(null, .acq_rel)) |ptr| {
            s.buf = ptr[0..buf_bytes];
            s.mode = .active;
            return;
        }
        s.buf = durable.alignedAlloc(u8, .fromByteUnits(direct_align), buf_bytes) catch {
            _ = setDirect(fd, false);
            s.mode = .off;
            return;
        };
        s.mode = .active;
    }

    fn flushDirect(s: *State, fd: c_int, io: anytype, aligned_bytes: []const u8, written: *u64) !void {
        if (comptime !is_linux) unreachable;
        var done: usize = 0;
        while (done < aligned_bytes.len) {
            const want = @min(aligned_bytes.len - done, 0x7fff_f000);
            const rc = linux.write(@intCast(fd), aligned_bytes.ptr + done, want);
            switch (linux.errno(rc)) {
                .SUCCESS => {},
                .INTR => continue,
                .INVAL => if (s.direct_written == 0 and done == 0 and setDirect(fd, false)) {
                    s.mode = .off;
                    try put(io, fd, aligned_bytes, written);
                    return;
                } else return error.RowsWrite,
                else => return error.RowsWrite,
            }
            if (rc == 0 or rc > want) return error.RowsWrite;
            done += rc;
            written.* += rc;
            s.direct_written += rc;
            if (rc < want and (rc & (direct_align - 1)) != 0) {
                if (!setDirect(fd, false)) return error.RowsWrite;
                s.mode = .off;
                if (done < aligned_bytes.len) try put(io, fd, aligned_bytes[done..], written);
                return;
            }
        }
    }
};

fn setDirect(fd: c_int, on: bool) bool {
    if (comptime !is_linux) return false;
    const flags = linux.fcntl(@intCast(fd), linux.F.GETFL, 0);
    if (linux.errno(flags) != .SUCCESS) return false;
    const bit: usize = @as(u32, @bitCast(linux.O{ .DIRECT = true }));
    const next = if (on) (flags | bit) else (flags & ~bit);
    return linux.errno(linux.fcntl(@intCast(fd), linux.F.SETFL, next)) == .SUCCESS;
}

fn put(io: anytype, fd: c_int, bytes: []const u8, written: *u64) !void {
    var done: usize = 0;
    while (done < bytes.len) {
        const n = try io.write(io.ctx, fd, bytes[done..][0..@min(bytes.len - done, 1 << 30)]);
        if (n == 0 or n > bytes.len - done) return error.RowsWrite;
        written.* += n;
        done += n;
    }
}
