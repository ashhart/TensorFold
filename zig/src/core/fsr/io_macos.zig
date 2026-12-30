//! A bounded rolling asynchronous read queue over uncached descriptors, drained before any slot can be published.
const std = @import("std");
const builtin = @import("builtin");
const reader = @import("reader.zig");
const platform = @import("sys");
const linux = @import("io_linux.zig"); // Linux and Android: the same calls, on threads

pub fn readMany(files: anytype, requests: []const reader.Request, stats: *reader.Stats) !void {
    if (comptime builtin.os.tag == .linux) return linux.group(reader.width, files, requests, stats);
    if (comptime !builtin.os.tag.isDarwin()) return error.FsrNeedsMacOS;
    return group(Darwin, files, requests, stats);
}

/// readMany with up to `inflight` reads queued at once (a deeper queue for whole-expert reads).
pub fn readManyWide(comptime inflight: usize, files: anytype, requests: []const reader.Request, stats: *reader.Stats) !void {
    if (comptime builtin.os.tag == .linux) return linux.group(inflight, files, requests, stats);
    if (comptime !builtin.os.tag.isDarwin()) return error.FsrNeedsMacOS;
    return groupOf(Darwin, inflight, files, requests, stats);
}

pub const Darwin = struct {
    pub const Event = extern struct { notify: c_int, signal: c_int, value: ?*anyopaque, function: ?*const anyopaque, attributes: ?*anyopaque };
    pub const Control = extern struct { fd: c_int, offset: i64, buffer: ?*volatile anyopaque, bytes: usize, priority: c_int, event: Event, opcode: c_int };
    extern "c" fn aio_read(*Control) c_int;
    extern "c" fn aio_error(*const Control) c_int;
    extern "c" fn aio_return(*Control) isize;
    extern "c" fn aio_suspend([*]const ?*const Control, c_int, ?*const std.c.timespec) c_int;
    pub fn prepare(c: *Control, fd: c_int, request: reader.Request) void {
        c.* = std.mem.zeroes(Control);
        c.fd = fd;
        c.offset = @intCast(request.span.offset);
        c.buffer = request.destination.ptr;
        c.bytes = request.destination.len;
    }
    pub fn submit(c: *Control) bool {
        return aio_read(c) == 0;
    }
    pub fn status(c: *Control) c_int {
        return aio_error(c);
    }
    pub fn result(c: *Control) isize {
        return aio_return(c);
    }
    pub fn wait(list: []const ?*const Control) void {
        _ = aio_suspend(list.ptr, @intCast(list.len), null);
    }
};

pub fn group(comptime Aio: type, files: anytype, requests: []const reader.Request, stats: *reader.Stats) !void {
    return groupOf(Aio, reader.width, files, requests, stats);
}

/// `group` with `inflight` reads queued at once; it takes up to `reader.batch_width` or `inflight` requests.
pub fn groupOf(comptime Aio: type, comptime inflight: usize, files: anytype, requests: []const reader.Request, stats: *reader.Stats) !void {
    if (requests.len > @max(reader.batch_width, inflight)) return error.InvalidExpertComponents;
    for (requests) |request| {
        if (request.span.file >= files.len) return error.NoFile;
        if (request.span.length != request.destination.len or request.span.offset > std.math.maxInt(i64))
            return error.InvalidTensorSpan;
    }
    var controls: [inflight]Aio.Control = undefined;
    var slots: [inflight]?usize = @splat(null);
    var waiting: [inflight]?*const Aio.Control = @splat(null);
    var next: usize = 0;
    var pending: usize = 0;
    var fallback = false;
    var failure: ?anyerror = null;
    while (true) {
        for (&slots, &controls, 0..) |*slot, *c, i| {
            if (slot.* != null or next == requests.len or fallback or failure != null) continue;
            const request = requests[next];
            Aio.prepare(c, files[request.span.file].fd, request);
            if (!Aio.submit(c)) {
                fallback = true;
                break;
            }
            slot.* = next;
            waiting[i] = c;
            stats.calls += 1;
            next += 1;
            pending += 1;
        }
        if (pending == 0) break;
        var completed: usize = 0;
        for (&slots, &controls, 0..) |*slot, *c, i| {
            const index = slot.* orelse continue;
            const status = Aio.status(c);
            if (status == @backingInt(platform.posix.E.INPROGRESS)) continue;
            const request = requests[index];
            const got = Aio.result(c);
            slot.* = null;
            waiting[i] = null;
            pending -= 1;
            completed += 1;
            if (status != 0 or got < 0) {
                failure = failure orelse error.ReadFailed;
                continue;
            }
            const n: usize = @intCast(got);
            if (n > request.destination.len) {
                failure = failure orelse error.InvalidReadCount;
                continue;
            }
            stats.bytes += n;
            if (n != request.destination.len) {
                finish(files, request, n, stats) catch |err| {
                    failure = failure orelse err;
                };
            }
        }
        if (completed == 0) Aio.wait(&waiting);
    }
    if (failure) |err| return err;
    // Resource pressure or unsupported asynchronous reads fall back after every submitted request drains.
    for (requests[next..]) |request| try finish(files, request, 0, stats);
}

pub fn finish(files: anytype, request: reader.Request, start: usize, stats: *reader.Stats) !void {
    var at = start;
    while (at < request.destination.len) {
        const n = try files[request.span.file].readAt(0, request.destination[at..], request.span.offset + at);
        stats.calls += 1;
        if (n == 0) return error.ShortRead;
        if (n > request.destination.len - at) return error.InvalidReadCount;
        stats.bytes += n;
        at += n;
    }
}
