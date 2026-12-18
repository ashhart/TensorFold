//! CPU-backed driver and NCCL tables execute the production copy and echo callbacks without a device.
const std = @import("std");
const core = @import("peer_fabric.zig");
const abi = @import("abi.zig");
const nccl = @import("nccl.zig");
const Driver = @import("driver.zig").Driver;
const Fake = struct {
    const Fault = enum { healthy, zero, bit, wrong_row, copy };
    var fault: Fault = .healthy;
    var peer: [core.bytes]u8 = undefined;
    var returning: bool = false;
    var delay: bool = false;
    var posted: bool = true;
    var early_queries: usize = 0;
    var closed: usize = 0;
    fn bytes(ptr: u64, n: usize) []u8 {
        return @as([*]u8, @ptrFromInt(ptr))[0..n];
    }
    fn upload(dst: u64, src: ?*const anyopaque, n: usize, _: abi.Stream) callconv(.c) abi.Result {
        @memcpy(bytes(dst, n), @as([*]const u8, @ptrCast(src.?))[0..n]);
        return 0;
    }
    fn download(dst: ?*anyopaque, src: u64, n: usize, _: abi.Stream) callconv(.c) abi.Result {
        const out = @as([*]u8, @ptrCast(dst.?))[0..n];
        @memcpy(out, bytes(src, n));
        switch (fault) {
            .zero => @memset(out, 0),
            .bit => out[n - 1] ^= 1,
            else => {},
        }
        return 0;
    }
    fn clear(dst: u64, value: u8, n: usize, _: abi.Stream) callconv(.c) abi.Result {
        @memset(bytes(dst, n), value);
        return 0;
    }
    fn query(_: abi.Stream) callconv(.c) abi.Result {
        if (!posted) early_queries += 1;
        return 0;
    }
    fn status(_: nccl.Comm, out: *nccl.Result) callconv(.c) nccl.Result {
        out.* = 0;
        if (delay) {
            delay = false;
            posted = false;
            return nccl.in_progress;
        }
        posted = true;
        return 0;
    }
    fn start() callconv(.c) nccl.Result {
        return 0;
    }
    fn end() callconv(.c) nccl.Result {
        closed += 1;
        return 0;
    }
    fn send(src: u64, n: usize, _: nccl.DataType, _: c_int, _: nccl.Comm, _: abi.Stream) callconv(.c) nccl.Result {
        if (fault == .copy) return 1;
        @memcpy(peer[0..n], bytes(src, n));
        return 0;
    }
    fn recv(dst: u64, n: usize, _: nccl.DataType, _: c_int, _: nccl.Comm, _: abi.Stream) callconv(.c) nccl.Result {
        if (fault == .wrong_row) core.pattern(bytes(dst, n), 1, 0) else @memcpy(bytes(dst, n), peer[0..n]);
        return 0;
    }
    fn gather(src: u64, dst: u64, n: usize, _: nccl.DataType, _: nccl.Comm, _: abi.Stream) callconv(.c) nccl.Result {
        if (fault == .copy) return 1;
        const out = bytes(dst, n * 2);
        @memcpy(out[0..n], bytes(src, n));
        if (!returning) {
            @memcpy(peer[0..n], out[0..n]);
            core.pattern(out[n..], 1, 1);
        } else if (fault == .wrong_row) {
            @memcpy(out[n..], out[0..n]);
        } else @memcpy(out[n..], peer[0..n]);
        returning = !returning;
        return 0;
    }
};
pub fn run(comptime Transport: type, comptime Work: type) !void {
    var d: Driver = undefined;
    d.api.cuMemcpyHtoDAsync_v2 = Fake.upload;
    d.api.cuMemcpyDtoHAsync_v2 = Fake.download;
    d.api.cuMemsetD8Async = Fake.clear;
    d.api.cuStreamQuery = Fake.query;
    var lib: nccl.Library = undefined;
    lib.api.ncclCommGetAsyncError = Fake.status;
    lib.api.ncclGroupStart = Fake.start;
    lib.api.ncclGroupEnd = Fake.end;
    lib.api.ncclSend = Fake.send;
    lib.api.ncclRecv = Fake.recv;
    lib.api.ncclAllGather = Fake.gather;
    var work: Work = .{ .d = &d, .lib = &lib, .comm = null, .rank = 0, .world = 2, .route = .nccl, .limit = 1000 };
    const a = std.testing.allocator;
    const host = try a.alignedAlloc(u8, .@"16", core.bytes);
    defer a.free(host);
    const send = try a.alloc(u8, core.bytes);
    defer a.free(send);
    const received = try a.alloc(u8, core.bytes * 2);
    defer a.free(received);
    const echoed = try a.alloc(u8, core.bytes * 2);
    defer a.free(echoed);
    const expected = try a.alloc(u8, core.bytes);
    defer a.free(expected);
    const returned = try a.alloc(u8, core.bytes);
    defer a.free(returned);
    core.pattern(expected, 0, 1);
    for ([_]bool{ false, true }) |collective| for (std.enums.values(Fake.Fault)) |fault| {
        Fake.fault = fault;
        Fake.returning = false;
        Fake.delay = true;
        Fake.posted = true;
        Fake.early_queries = 0;
        Fake.closed = 0;
        var t: Transport = .{
            .work = &work,
            .stream = .{ .d = &d, .handle = null },
            .collective = collective,
            .send = .{ .d = &d, .ptr = @intFromPtr(send.ptr), .len = send.len },
            .received = .{ .d = &d, .ptr = @intFromPtr(received.ptr), .len = received.len },
            .echoed = .{ .d = &d, .ptr = @intFromPtr(echoed.ptr), .len = echoed.len },
            .host = .{ .d = &d, .bytes = host },
        };
        const until = t.now() + 1000;
        if (fault == .copy) {
            try std.testing.expectError(error.PeerFabricCopy, t.roundTrip(0, 1, expected, returned, until));
            if (!collective) try std.testing.expectEqual(@as(usize, 1), Fake.closed);
        } else {
            try t.roundTrip(0, 1, expected, returned, until);
            switch (fault) {
                .healthy => _ = try core.compare(expected, returned),
                .zero => try std.testing.expectError(error.PeerFabricZeroFill, core.compare(expected, returned)),
                .bit, .wrong_row => try std.testing.expectError(error.PeerFabricMismatch, core.compare(expected, returned)),
                else => unreachable,
            }
        }
        try std.testing.expectEqual(@as(usize, 0), Fake.early_queries);
    };
}
