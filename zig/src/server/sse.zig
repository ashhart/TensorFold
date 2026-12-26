//! Python-compatible SSE: the head, data frames, typed event frames and [DONE].
const std = @import("std");
const json = @import("json");
const Conn = @import("http_conn.zig").Conn;
const output = @import("confidential_output.zig");
const Allocator = std.mem.Allocator;

/// 200 with text/event-stream; the connection closes after the stream.
pub fn open(conn: *Conn) error{Closed}!void {
    conn.startResponse(200, null) catch return error.Closed;
    conn.addHeader("Content-Type", "text/event-stream") catch return error.Closed;
    conn.addHeader("Cache-Control", "no-cache") catch return error.Closed;
    conn.addHeader("Connection", "close") catch return error.Closed;
    return conn.finish("");
}

/// ``data: {json}`` and a blank line, sent at once.
pub fn data(conn: *Conn, _: Allocator, payload: json.Value) error{Closed}!void {
    return send(conn, null, payload);
}

/// An SSE comment line, which clients skip: it keeps a stream alive while nothing else is sent.
pub fn comment(conn: *Conn) error{Closed}!void {
    return conn.writeAll(": keepalive\n\n");
}

pub fn done(conn: *Conn) error{Closed}!void {
    return conn.writeAll("data: [DONE]\n\n");
}

/// ``event: KIND`` then its data line (Responses and Messages events).
pub fn event(conn: *Conn, _: Allocator, kind: []const u8, payload: json.Value) error{Closed}!void {
    return send(conn, kind, payload);
}

fn send(conn: *Conn, kind: ?[]const u8, payload: json.Value) error{Closed}!void {
    var frame = std.heap.ArenaAllocator.init(conn.gpa);
    defer frame.deinit();
    const a = frame.allocator();
    const value = try fixed(conn, a, payload);
    var bytes: std.Io.Writer.Allocating = .init(a);
    writeFrame(&bytes.writer, kind, value) catch return error.Closed;
    return conn.writeAll(bytes.written());
}

/// Append a complete SSE frame without materializing the JSON separately.
pub fn writeFrame(w: *std.Io.Writer, kind: ?[]const u8, payload: json.Value) std.Io.Writer.Error!void {
    if (kind) |name| {
        try w.writeAll("event: ");
        try w.writeAll(name);
        try w.writeByte('\n');
    }
    try w.writeAll("data: ");
    try json.write(w, payload, .{});
    try w.writeAll("\n\n");
}

/// Under --confidential, an error event's fixed parts and the request id (confidential_output.zig); others as given.
fn fixed(conn: *Conn, a: Allocator, payload: json.Value) error{Closed}!json.Value {
    var buf: [32]u8 = undefined;
    return output.event(a, payload, output.requestId(conn, &buf)) catch error.Closed;
}

test "SSE frame bytes: plain and typed events preserve the JSON wire format" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const payload = (try json.parseText(a, "{\"text\":\"token\\n\\\"☃🚀\",\"index\":0}")).ok;
    const body = "data: {\"text\": \"token\\n\\\"\\u2603\\ud83d\\ude80\", \"index\": 0}\n\n";
    var buf: [256]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try writeFrame(&w, null, payload);
    try std.testing.expectEqualStrings(body, w.buffered());
    w = .fixed(&buf);
    try writeFrame(&w, "response.output_text.delta", payload);
    try std.testing.expectEqualStrings("event: response.output_text.delta\n" ++ body, w.buffered());
}
