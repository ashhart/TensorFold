//! Pull's AFD stream operations retain asynchronous buffers and name disconnect errors before std consumes them.
const std = @import("std");
const win = std.os.windows;
const Io = std.Io;
const native = @import("pull_windows_io.zig").Native;
const Error = Io.Cancelable || error{ SystemResources, ConnectionResetByPeer, ConnectionTimedOut, SocketUnconnected, Unexpected };

pub fn result(status: win.NTSTATUS, bytes: usize) Error!usize {
    return switch (status) {
        .SUCCESS => bytes,
        .LOCAL_DISCONNECT, .REMOTE_DISCONNECT, .CONNECTION_RESET, .CONNECTION_ABORTED => error.ConnectionResetByPeer,
        .CANCELLED => error.Canceled,
        .INSUFFICIENT_RESOURCES, .NO_MEMORY => error.SystemResources,
        .IO_TIMEOUT, .TIMEOUT => error.ConnectionTimedOut,
        .PIPE_DISCONNECTED, .INVALID_CONNECTION => error.SocketUnconnected,
        else => error.Unexpected,
    };
}

fn transfer(comptime Kernel: type, io: Io, socket: win.HANDLE, code: win.CTL_CODE, packet: []const u8) Error!usize {
    var request = try @import("pull_windows_io.zig").Request(Kernel).init(socket);
    defer request.deinit();
    _ = request.begin(code, packet, &.{});
    while (!try request.wait(io)) {}
    return result(request.status, if (request.status == .SUCCESS) request.iosb.Information else 0);
}

fn append(comptime kind: anytype, vecs: []win.AFD.WSABUF(kind), n: *u32, bytes: if (kind == .@"var") []u8 else []const u8) bool {
    if (bytes.len == 0) return true;
    if (n.* == vecs.len) return false;
    const len = @min(bytes.len, std.math.maxInt(win.ULONG));
    vecs[n.*] = .{ .buf = bytes.ptr, .len = @intCast(len) };
    n.* += 1;
    return len == bytes.len;
}

pub fn readWith(comptime Kernel: type, io: Io, socket: win.HANDLE, data: [][]u8) Error!Io.net.Stream.ReadResult {
    var vecs: [64]win.AFD.WSABUF(.@"var") = undefined;
    var n: u32 = 0;
    for (data) |bytes| if (!append(.@"var", &vecs, &n, bytes)) break;
    if (n == 0) return .{ .data_len = 0 };
    var packet: win.AFD.RECV_INFO = .{
        .BufferArray = &vecs,
        .BufferCount = n,
        .AfdFlags = .{ .NO_FAST_IO = true, .OVERLAPPED = true },
        .TdiFlags = .{ .NORMAL = true },
    };
    return .{ .data_len = try transfer(Kernel, io, socket, win.IOCTL.AFD.RECEIVE, std.mem.asBytes(&packet)) };
}

pub fn writeWith(comptime Kernel: type, io: Io, socket: win.HANDLE, header: []const u8, data: []const []const u8, splat: usize) Error!usize {
    var vecs: [64]win.AFD.WSABUF(.@"const") = undefined;
    var n: u32 = 0;
    fill: {
        if (!append(.@"const", &vecs, &n, header)) break :fill;
        for (data, 0..) |bytes, i| {
            const repeats = if (i + 1 == data.len) splat else 1;
            if (bytes.len == 0) continue;
            for (0..@min(repeats, vecs.len - n)) |_| if (!append(.@"const", &vecs, &n, bytes)) break :fill;
            if (n == vecs.len) break;
        }
    }
    if (n == 0) return 0;
    var packet: win.AFD.SEND_INFO = .{
        .BufferArray = &vecs,
        .BufferCount = n,
        .AfdFlags = .{ .NO_FAST_IO = true, .OVERLAPPED = true },
        .TdiFlags = .{},
    };
    return transfer(Kernel, io, socket, win.IOCTL.AFD.SEND, std.mem.asBytes(&packet));
}

pub fn operate(io: Io, op: Io.Operation) Io.Cancelable!Io.Operation.Result {
    return switch (op) {
        .net_read => |r| .{ .net_read = readWith(native, io, r.socket_handle, r.data) catch |err| switch (err) {
            error.Canceled => return error.Canceled,
            else => |e| e,
        } },
        .net_write => |w| .{ .net_write = writeWith(native, io, w.socket_handle, w.header, w.data, w.splat) catch |err| switch (err) {
            error.Canceled => return error.Canceled,
            else => |e| e,
        } },
        else => unreachable,
    };
}
