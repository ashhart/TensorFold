//! Native-request ownership and Windows status handling, exercised with a fake kernel on every host.
const std = @import("std");
const win = std.os.windows;
const Io = std.Io;
const socket = @import("pull_windows.zig");
const Request = @import("pull_windows_io.zig").Request(Kernel);
const stream = @import("pull_windows_stream.zig");

const Kernel = struct {
    var pending: bool = true;
    var waits: usize = 0;
    var cancellations: usize = 0;
    var drains: usize = 0;
    var closes: usize = 0;
    var iosb: ?*win.IO_STATUS_BLOCK = null;
    var completion: win.NTSTATUS = .SUCCESS;
    var ordered: bool = true;
    var captured: [128]u8 = undefined;
    var captured_len: usize = 0;

    fn reset() void {
        pending = true;
        waits = 0;
        cancellations = 0;
        drains = 0;
        closes = 0;
        iosb = null;
        completion = .SUCCESS;
        ordered = true;
        captured_len = 0;
    }

    pub fn event() error{ SystemResources, Unexpected }!win.HANDLE {
        return @ptrFromInt(8);
    }

    pub fn control(_: win.HANDLE, _: win.HANDLE, block: *win.IO_STATUS_BLOCK, code: win.CTL_CODE, input: []const u8, _: []u8) win.NTSTATUS {
        iosb = block;
        block.* = .{ .u = .{ .Status = completion }, .Information = 0 };
        if (completion == .SUCCESS and code == win.IOCTL.AFD.RECEIVE) {
            const packet: *const win.AFD.RECV_INFO = @ptrCast(@alignCast(input.ptr));
            std.debug.assert(packet.AfdFlags.OVERLAPPED and packet.TdiFlags.NORMAL);
            for (packet.BufferArray[0..packet.BufferCount]) |buf| {
                const n = @min(buf.len, "abcd".len - block.Information);
                @memcpy(buf.buf[0..n], "abcd"[block.Information..][0..n]);
                block.Information += n;
            }
        } else if (completion == .SUCCESS and code == win.IOCTL.AFD.SEND) {
            const packet: *const win.AFD.SEND_INFO = @ptrCast(@alignCast(input.ptr));
            std.debug.assert(packet.AfdFlags.OVERLAPPED);
            for (packet.BufferArray[0..packet.BufferCount]) |buf| {
                @memcpy(captured[captured_len..][0..buf.len], buf.buf[0..buf.len]);
                captured_len += buf.len;
            }
            block.Information = captured_len;
        }
        return if (pending) .PENDING else completion;
    }

    pub fn wait(_: win.HANDLE, ticks: i64) win.NTSTATUS {
        std.debug.assert(ticks == -500_000);
        waits += 1;
        return if (waits == 1) .TIMEOUT else .SUCCESS;
    }

    pub fn cancel(_: win.HANDLE, block: *win.IO_STATUS_BLOCK) void {
        ordered = ordered and iosb == block and drains == 0 and closes == 0;
        cancellations += 1;
    }

    pub fn drain(_: win.HANDLE) void {
        ordered = ordered and cancellations == 1 and closes == 0;
        drains += 1;
    }

    pub fn close(_: win.HANDLE) void {
        ordered = ordered and (cancellations == 0 or drains == 1);
        closes += 1;
    }
};

test "pull Windows: pending completion waits in bounded slices and releases the event once" {
    Kernel.reset();
    var request = try Request.init(@ptrFromInt(7));
    try std.testing.expectEqual(win.NTSTATUS.PENDING, request.begin(win.IOCTL.AFD.CONNECT, &.{}, &.{}));
    try std.testing.expect(!try request.wait(std.testing.io));
    try std.testing.expect(request.pending);
    try std.testing.expect(try request.wait(std.testing.io));
    try std.testing.expect(!request.pending);
    try std.testing.expectEqual(win.NTSTATUS.SUCCESS, request.status);
    request.deinit();
    try std.testing.expectEqual(@as(usize, 0), Kernel.cancellations);
    try std.testing.expectEqual(@as(usize, 1), Kernel.closes);
}

test "pull Windows: abandoning a pending request cancels and drains before releasing storage" {
    Kernel.reset();
    var request = try Request.init(@ptrFromInt(7));
    _ = request.begin(win.IOCTL.AFD.POLL, &.{}, &.{});
    try std.testing.expect(!try request.wait(std.testing.io));
    request.deinit();
    try std.testing.expectEqual(@as(usize, 1), Kernel.cancellations);
    try std.testing.expectEqual(@as(usize, 1), Kernel.drains);
    try std.testing.expectEqual(@as(usize, 1), Kernel.closes);
    try std.testing.expect(Kernel.ordered);
}

test "pull Windows: I/O cancellation retains ownership until native cancellation has completed" {
    Kernel.reset();
    var request = try Request.init(@ptrFromInt(7));
    _ = request.begin(win.IOCTL.AFD.CONNECT, &.{}, &.{});
    var table = std.testing.io.vtable.*;
    table.checkCancel = struct {
        fn check(_: ?*anyopaque) Io.Cancelable!void {
            return error.Canceled;
        }
    }.check;
    try std.testing.expectError(error.Canceled, request.wait(.{ .userdata = std.testing.io.userdata, .vtable = &table }));
    try std.testing.expectEqual(@as(usize, 0), Kernel.waits);
    request.deinit();
    try std.testing.expect(Kernel.ordered);
    try std.testing.expectEqual(@as(usize, 1), Kernel.drains);
}

test "pull Windows: immediate refusal and asynchronous refusal retain the same connect error" {
    for ([_]bool{ false, true }) |pending| {
        Kernel.reset();
        Kernel.pending = pending;
        Kernel.completion = .CONNECTION_REFUSED;
        var request = try Request.init(@ptrFromInt(7));
        _ = request.begin(win.IOCTL.AFD.CONNECT, &.{}, &.{});
        while (!try request.wait(std.testing.io)) {}
        try std.testing.expectEqual(std.posix.E.CONNREFUSED, socket.result(request.status));
        request.deinit();
        try std.testing.expectEqual(@as(usize, 0), Kernel.cancellations);
    }
    try std.testing.expectEqual(std.posix.E.TIMEDOUT, socket.result(.IO_TIMEOUT));
    try std.testing.expectEqual(std.posix.E.ACCES, socket.result(.ACCESS_DENIED));
    try std.testing.expectEqual(std.posix.E.NETUNREACH, socket.result(.NETWORK_UNREACHABLE));
    try std.testing.expectEqual(std.posix.E.CONNRESET, socket.result(.LOCAL_DISCONNECT));
}

test "pull Windows: readability distinguishes a stall from data, disconnect and native failure" {
    try std.testing.expect(try socket.readable(.SUCCESS, 1, 1, .SUCCESS));
    try std.testing.expect(try socket.readable(.SUCCESS, 1, 0x10, .SUCCESS));
    try std.testing.expect(try socket.readable(.SUCCESS, 1, 0, .CONNECTION_RESET));
    try std.testing.expect(try socket.readable(.CONNECTION_RESET, 0, 0, .SUCCESS));
    try std.testing.expect(!try socket.readable(.IO_TIMEOUT, 0, 0, .SUCCESS));
    try std.testing.expect(!try socket.readable(.TIMEOUT, 0, 0, .SUCCESS));
    try std.testing.expect(!try socket.readable(.SUCCESS, 0, 0, .SUCCESS));
    try std.testing.expect(!try socket.readable(.SUCCESS, 1, 2, .SUCCESS));
    try std.testing.expectError(error.Unexpected, socket.readable(.INVALID_HANDLE, 0, 0, .SUCCESS));
}

test "pull Windows: stream transfers preserve vectors and splats through immediate and pending completions" {
    for ([_]bool{ false, true }) |pending| {
        Kernel.reset();
        Kernel.pending = pending;
        var first: [2]u8 = undefined;
        var second: [2]u8 = undefined;
        var data = [_][]u8{ &.{}, &first, &second };
        try std.testing.expectEqual(@as(usize, 4), (try stream.readWith(Kernel, std.testing.io, @ptrFromInt(7), &data)).data_len);
        try std.testing.expectEqualStrings("ab", &first);
        try std.testing.expectEqualStrings("cd", &second);
        try std.testing.expectEqual(@as(usize, 1), Kernel.closes);
        try std.testing.expectEqual(@as(usize, 0), Kernel.cancellations);
        Kernel.reset();
        Kernel.pending = pending;
        try std.testing.expectEqual(@as(usize, 7), try stream.writeWith(Kernel, std.testing.io, @ptrFromInt(7), "H", &.{ "", "ab", "xy" }, 2));
        try std.testing.expectEqualStrings("Habxyxy", Kernel.captured[0..Kernel.captured_len]);
        try std.testing.expectEqual(@as(usize, 1), Kernel.closes);
    }
}

test "pull Windows: local and remote stream disconnects report a network error in both directions" {
    for ([_]win.NTSTATUS{ .LOCAL_DISCONNECT, .REMOTE_DISCONNECT, .CONNECTION_ABORTED, .CONNECTION_RESET }) |status| {
        for ([_]bool{ false, true }) |pending| {
            Kernel.reset();
            Kernel.pending = pending;
            Kernel.completion = status;
            var buf: [4]u8 = undefined;
            var data = [_][]u8{&buf};
            try std.testing.expectError(error.ConnectionResetByPeer, stream.readWith(Kernel, std.testing.io, @ptrFromInt(7), &data));
            try std.testing.expectError(error.ConnectionResetByPeer, stream.writeWith(Kernel, std.testing.io, @ptrFromInt(7), "GET", &.{""}, 1));
            try std.testing.expectEqual(@as(usize, 2), Kernel.closes);
            try std.testing.expectEqual(@as(usize, 0), Kernel.cancellations);
        }
    }
    try std.testing.expectEqual(@as(usize, 0), try stream.result(.SUCCESS, 0));
    try std.testing.expectError(error.ConnectionTimedOut, stream.result(.IO_TIMEOUT, 0));
    try std.testing.expectError(error.SystemResources, stream.result(.INSUFFICIENT_RESOURCES, 0));
    try std.testing.expectError(error.Canceled, stream.result(.CANCELLED, 0));
    try std.testing.expectError(error.Unexpected, stream.result(.INVALID_HANDLE, 0));
}

test "pull Windows: bounded stream vectors return a prefix and cancellation drains borrowed buffers" {
    Kernel.reset();
    try std.testing.expectEqual(@as(usize, 64), try stream.writeWith(Kernel, std.testing.io, @ptrFromInt(7), "", &.{"x"}, 100));
    const expected: [64]u8 = @splat('x');
    try std.testing.expectEqualStrings(&expected, Kernel.captured[0..Kernel.captured_len]);
    Kernel.reset();
    try std.testing.expectEqual(@as(usize, 1), try stream.writeWith(Kernel, std.testing.io, @ptrFromInt(7), "H", &.{"x"}, 0));
    try std.testing.expectEqualStrings("H", Kernel.captured[0..Kernel.captured_len]);
    Kernel.reset();
    var table = std.testing.io.vtable.*;
    table.checkCancel = struct {
        fn check(_: ?*anyopaque) Io.Cancelable!void {
            return error.Canceled;
        }
    }.check;
    var bytes: [4]u8 = undefined;
    var data = [_][]u8{&bytes};
    try std.testing.expectError(error.Canceled, stream.readWith(Kernel, .{ .userdata = std.testing.io.userdata, .vtable = &table }, @ptrFromInt(7), &data));
    try std.testing.expect(Kernel.ordered);
    try std.testing.expectEqual(@as(usize, 1), Kernel.cancellations);
    try std.testing.expectEqual(@as(usize, 1), Kernel.drains);
    try std.testing.expectEqual(@as(usize, 1), Kernel.closes);
}
