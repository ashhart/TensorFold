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

pub fn sendJson(sock: net.Socket, status: u16, body: []const u8) void {
    var hdr_buf: [256]u8 = undefined;
    const status_txt = switch (status) {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        413 => "Payload Too Large",
        503 => "Service Unavailable",
        else => "Internal Server Error",
    };
    const hdr = std.fmt.bufPrint(&hdr_buf, "HTTP/1.1 {d} {s}\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n", .{
        status, status_txt, body.len,
    }) catch return;
    _ = net.sendAll(sock, hdr);
    _ = net.sendAll(sock, body);
}
