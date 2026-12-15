//! HTTP headers, JSON responses and errors for the Vulkan server.
const net = @import("server_net.zig").net;
const std = @import("std");

pub fn parseContentLength(headers: []const u8) usize {
    var it = std.mem.splitSequence(u8, headers, "\r\n");
    while (it.next()) |line| {
        if (line.len >= 15 and std.ascii.eqlIgnoreCase(line[0..15], "content-length:")) {
            const val = std.mem.trim(u8, line[15..], " \t");
            return std.fmt.parseInt(usize, val, 10) catch 0;
        }
    }
    return 0;
}

pub fn sendError(sock: net.Socket, status: u16, err_type: []const u8, msg: []const u8) void {
    var buf: [512]u8 = undefined;
    const body = std.fmt.bufPrint(&buf, "{{\"error\":{{\"message\":\"{s}\",\"type\":\"{s}\"}}}}", .{ msg, err_type }) catch
        "{\"error\":{\"message\":\"request error\",\"type\":\"invalid_request_error\"}}";
    sendJson(sock, status, body);
}

pub const stack_coalesce_cap: usize = 4096;

pub fn sendJsonWith(
    ctx: anytype,
    comptime sendFn: fn (@TypeOf(ctx), []const u8) bool,
    a: std.mem.Allocator,
    status: u16,
    body: []const u8,
) void {
    var stack_buf: [stack_coalesce_cap]u8 = undefined;
    const status_txt = switch (status) {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        413 => "Payload Too Large",
        503 => "Service Unavailable",
        else => "Internal Server Error",
    };
    const hdr = std.fmt.bufPrint(stack_buf[0..256], "HTTP/1.1 {d} {s}\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n", .{
        status, status_txt, body.len,
    }) catch return;

    // Fast path: coalesce header and small body into the stack buffer with zero heap allocation.
    const total = std.math.add(usize, hdr.len, body.len) catch {
        if (sendFn(ctx, hdr)) _ = sendFn(ctx, body);
        return;
    };
    if (total <= stack_buf.len) {
        @memcpy(stack_buf[hdr.len..total], body);
        _ = sendFn(ctx, stack_buf[0..total]);
        return;
    }

    // Large body fallback: coalesce into one heap buffer so TCP sends a single write.
    const heap_buf = a.alloc(u8, total) catch {
        if (sendFn(ctx, hdr)) _ = sendFn(ctx, body);
        return;
    };
    defer a.free(heap_buf);
    @memcpy(heap_buf[0..hdr.len], hdr);
    @memcpy(heap_buf[hdr.len..total], body);
    _ = sendFn(ctx, heap_buf);
}

pub fn sendJson(sock: net.Socket, status: u16, body: []const u8) void {
    sendJsonWith(sock, net.sendAll, std.heap.c_allocator, status, body);
}
