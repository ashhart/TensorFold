//! A silent stream keeps its client: keepalives on both routes before the first token; a failed one ends the request.
const std = @import("std");
const posix = @import("sys").posix; // the layer serve.zig installs its stop handlers with
const server = @import("server.zig");
const d = @import("drain_test.zig");
const testing = std.testing;

/// A raw request whose response is read until the connection ends.
fn messagesBody(a: std.mem.Allocator, marker: []const u8) ![]const u8 {
    return std.fmt.allocPrint(a, "{{\"model\":\"x\",\"max_tokens\":50,\"stream\":true,\"messages\":[{{\"role\":\"user\",\"content\":\"go {s}\"}}]}}", .{marker});
}

/// Sends `body` streamed and hangs up once the response head arrived and the request reached `slow`.
fn leave(a: std.mem.Allocator, io: std.Io, port: u16, body: []const u8, slow: *d.Slow) !void {
    const addr: std.Io.net.IpAddress = .{ .ip4 = .loopback(port) };
    const stream = try addr.connect(io, .{ .mode = .stream });
    defer stream.close(io);
    const head = try std.fmt.allocPrint(a, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {d}\r\n\r\n{s}", .{ body.len, body });
    var wbuf: [4096]u8 = undefined;
    var w = std.Io.net.Stream.Writer.init(stream, io, &wbuf);
    try w.interface.writeAll(head);
    try w.interface.flush();
    var rbuf: [64]u8 = undefined;
    var r = std.Io.net.Stream.Reader.init(stream, io, &rbuf);
    _ = try r.interface.peek(1);
    // the head goes out before the engine has the request: a hang-up before that leaves nothing to cancel
    d.waitActive(io, slow, 1);
}

test "a silent engine's stream gets keepalives before its first token (chat: SSE comments, messages: ping events)" {
    const log_level = std.testing.log_level;
    std.testing.log_level = .err;
    defer std.testing.log_level = log_level;
    const period = comptime std.meta.fieldInfo(server.Config, .sse_keepalive_s).attrs.defaultValue(f64).?;
    try testing.expect(period > 0 and period <= 15);
    const gpa = testing.allocator;
    const io = testing.io;
    var tt: d.TestText = .{};
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var env = std.process.Environ.Map.init(gpa);
    defer env.deinit();
    try env.put("TENSORFOLD_NO_LIVE", "1");
    try env.put("TF_DRAIN_S", "5");
    try env.put("TF_SSE_KEEPALIVE_S", "0.1");
    var slow: d.Slow = .{ .gpa = gpa, .io = io };
    var x: d.Served = .{};
    const t = try d.start(gpa, io, &env, &slow, &tt, &x);
    var joined = false;
    defer if (!joined) {
        posix.raise(.TERM) catch {};
        t.join();
    };
    const port = d.listen_port.load(.acquire);

    const chat = try d.request(a, io, port, "POST", "/v1/chat/completions", try d.chatBody(a, "@wait", true));
    try testing.expectEqual(@as(u16, 200), chat.status);
    const first_token = std.mem.indexOf(u8, chat.body, "\" ok\"") orelse {
        std.debug.print("{s}\n", .{chat.body[0..@min(chat.body.len, 1500)]});
        return error.NoToken;
    };
    try testing.expect(std.mem.count(u8, chat.body[0..first_token], ": keepalive\n\n") >= 3);
    try testing.expect(std.mem.indexOf(u8, chat.body, "data: [DONE]") != null);

    const msg = try d.request(a, io, port, "POST", "/v1/messages", try messagesBody(a, "@wait"));
    try testing.expectEqual(@as(u16, 200), msg.status);
    const start = std.mem.indexOf(u8, msg.body, "event: message_start") orelse return error.NoStart;
    const ping = std.mem.indexOf(u8, msg.body, "event: ping\ndata: {\"type\": \"ping\"}") orelse return error.NoPing;
    const delta = std.mem.indexOf(u8, msg.body, "event: content_block_delta") orelse return error.NoDelta;
    try testing.expect(start < ping and ping < delta);

    // a client that leaves a silent stream: the request is cancelled (the disconnect poll or a failed keepalive)
    var idle: u32 = 0;
    while (slow.active.load(.acquire) > 0 and idle < 300) : (idle += 1) std.Io.sleep(io, .fromMilliseconds(10), .awake) catch {};
    try leave(a, io, port, try d.chatBody(a, "@hang", true), &slow);
    var waited: u32 = 0;
    while (slow.cancelled.load(.acquire) == 0 and waited < 300) : (waited += 1) std.Io.sleep(io, .fromMilliseconds(10), .awake) catch {};
    try testing.expect(slow.cancelled.load(.acquire) != 0);

    try posix.raise(.TERM);
    t.join();
    joined = true;
    try testing.expectEqual(@as(u8, 0), x.code);
}

test "TF_SSE_KEEPALIVE_DELTA=1: a chat stream's keepalives are empty content deltas; messages still ping" {
    const log_level = std.testing.log_level;
    std.testing.log_level = .err;
    defer std.testing.log_level = log_level;
    const gpa = testing.allocator;
    const io = testing.io;
    var tt: d.TestText = .{};
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var env = std.process.Environ.Map.init(gpa);
    defer env.deinit();
    try env.put("TENSORFOLD_NO_LIVE", "1");
    try env.put("TF_DRAIN_S", "5");
    try env.put("TF_SSE_KEEPALIVE_S", "0.1");
    try env.put("TF_SSE_KEEPALIVE_DELTA", "1");
    var slow: d.Slow = .{ .gpa = gpa, .io = io };
    var x: d.Served = .{};
    const t = try d.start(gpa, io, &env, &slow, &tt, &x);
    var joined = false;
    defer if (!joined) {
        posix.raise(.TERM) catch {};
        t.join();
    };
    const port = d.listen_port.load(.acquire);

    const chat = try d.request(a, io, port, "POST", "/v1/chat/completions", try d.chatBody(a, "@wait", true));
    try testing.expectEqual(@as(u16, 200), chat.status);
    const first_token = std.mem.indexOf(u8, chat.body, "\" ok\"") orelse return error.NoToken;
    const before = chat.body[0..first_token];
    try testing.expect(std.mem.count(u8, before, "\"delta\": {\"content\": \"\"}, \"finish_reason\": null") >= 3);
    try testing.expect(std.mem.indexOf(u8, chat.body, ": keepalive") == null);
    try testing.expect(std.mem.indexOf(u8, chat.body, "data: [DONE]") != null);

    const msg = try d.request(a, io, port, "POST", "/v1/messages", try messagesBody(a, "@wait"));
    try testing.expectEqual(@as(u16, 200), msg.status);
    try testing.expect(std.mem.indexOf(u8, msg.body, "event: ping\ndata: {\"type\": \"ping\"}") != null);
    try testing.expect(std.mem.indexOf(u8, msg.body, "chat.completion.chunk") == null);

    try posix.raise(.TERM);
    t.join();
    joined = true;
    try testing.expectEqual(@as(u8, 0), x.code);
}
