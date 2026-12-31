//! Payload reads that keep why they failed: unavailable storage (EIO, ESTALE) or a short or cut file.
const std = @import("std");
const platform = @import("sys");

pub const Error = error{ RowsRead, RowsUnavailable };

/// Storage or directory unavailability errno values that must not be treated as file corruption.
pub fn isUnavailableErrno(e: platform.c.E) bool {
    if (comptime @hasField(platform.c.E, "STALE")) if (e == .STALE) return true;
    return switch (e) {
        .IO, .NODEV, .NXIO, .ACCES, .PERM, .NOTDIR, .MFILE, .NFILE, .NOMEM, .ROFS => true,
        else => false,
    };
}

/// A `pread` result that ended a read: past the end (0) or failed (< 0, its errno classified).
pub fn failure(n: isize) Error {
    return if (n < 0 and isUnavailableErrno(platform.c.errno(n))) error.RowsUnavailable else error.RowsRead;
}

/// `dest.len` bytes at `at` of `fd`, retrying interrupted reads.
pub fn all(fd: c_int, dest: []u8, at: u64) Error!void {
    var done: usize = 0;
    while (done < dest.len) {
        const n = platform.c.pread(fd, dest.ptr + done, @min(dest.len - done, 1 << 30), @intCast(at + done));
        if (n < 0 and platform.c.errno(n) == .INTR) continue;
        if (n <= 0) return failure(n);
        done += @intCast(n);
    }
}

/// `all` over up to 8 threads for chunks of 1 MiB or more; one worker's unavailable storage wins over a short read.
pub fn parallel(fd: c_int, dest: []u8, at: u64, max_threads: usize) Error!void {
    if (dest.len == 0) return;
    const min_parallel: usize = 1 << 20;
    const threads = @min(max_threads, 8);
    if (threads <= 1 or dest.len < min_parallel) return all(fd, dest, at);
    const chunk = std.mem.alignForward(usize, (dest.len + threads - 1) / threads, 4096);
    const Worker = struct {
        fd: c_int,
        dest: []u8,
        at: u64,
        err: ?Error = null,
        fn run(w: *@This()) void {
            all(w.fd, w.dest, w.at) catch |err| {
                w.err = err;
            };
        }
    };
    var workers: [8]Worker = undefined;
    var handles: [8]?std.Thread = @splat(null);
    var count: usize = 0;
    var off: usize = 0;
    while (off < dest.len and count < threads) : (count += 1) {
        const end = @min(dest.len, off + chunk);
        workers[count] = .{ .fd = fd, .dest = dest[off..end], .at = at + off };
        off = end;
    }
    for (1..count) |i| {
        handles[i] = std.Thread.spawn(.{}, Worker.run, .{&workers[i]}) catch null;
        if (handles[i] == null) workers[i].run();
    }
    workers[0].run();
    for (1..count) |i| if (handles[i]) |h| h.join();
    var first: ?Error = null;
    for (workers[0..count]) |w| if (w.err) |err| {
        if (err == error.RowsUnavailable) return err;
        first = first orelse err;
    };
    if (first) |err| return err;
}

/// `dest.len` bytes at `at` of `fd`, through an aligned bounce buffer (O_DIRECT allows no other).
pub fn unaligned(fd: c_int, dest: []u8, at: u64) Error!void {
    var bounce: [64 * 1024]u8 align(4096) = undefined;
    var done: usize = 0;
    while (done < dest.len) {
        const pos = at + done;
        const lo = std.mem.alignBackward(u64, pos, 4096);
        const skip: usize = @intCast(pos - lo);
        const want = @min(dest.len - done, bounce.len - skip);
        const span = std.mem.alignForward(usize, skip + want, 4096);
        var got: usize = 0;
        while (got < skip + want) {
            const n = platform.c.pread(fd, bounce[got..].ptr, span - got, @intCast(lo + got));
            if (n < 0 and platform.c.errno(n) == .INTR) continue;
            if (n <= 0) return failure(n);
            got += @intCast(n);
        }
        @memcpy(dest[done..][0..want], bounce[skip..][0..want]);
        done += want;
    }
}
