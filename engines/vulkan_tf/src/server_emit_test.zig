//! SSE emitter checks over a local socket pair: exact chunk bytes, buffer reuse and allocation failure.
const builtin = @import("builtin");
const std = @import("std");
const net = @import("server_net.zig").net;
const StopMatcher = @import("server_request.zig").StopMatcher;
const EmitCtx = @import("server_emit.zig").Emitter.Context();

const posix = struct {
    extern "c" fn socketpair(domain: c_int, sock_type: c_int, protocol: c_int, sv: *[2]c_int) c_int;
};

fn pair() ![2]net.Socket {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    var sv: [2]c_int = undefined;
    if (posix.socketpair(1, 1, 0, &sv) != 0) return error.SocketPairFailed;
    return .{ sv[0], sv[1] };
}

fn closePair(sv: [2]net.Socket) void {
    net.closeSock(sv[0]);
    net.closeSock(sv[1]);
}

fn emitter(a: std.mem.Allocator, sock: net.Socket, is_chat: bool) EmitCtx {
    return .{
        .a = a,
        .sock = sock,
        .tok = undefined,
        .model_name = "m\"1",
        .is_chat = is_chat,
        .is_inkling2 = false,
        .stream = true,
        .stops = StopMatcher{},
    };
}

fn flushText(s: *EmitCtx, text: []const u8) !void {
    try s.pending.appendSlice(s.a, text);
    s.flushRemainder();
}

fn expectReceived(sock: net.Socket, want: []const u8) !void {
    var got: [1024]u8 = undefined;
    var n: usize = 0;
    while (n < want.len) {
        const r = net.recvChunk(sock, got[n..want.len]);
        if (r <= 0) return error.ShortRead;
        n += @intCast(r);
    }
    try std.testing.expectEqualStrings(want, got[0..n]);
}

fn expectChoice(chunk: []const u8, key: []const u8, want: []const u8) !void {
    const json = chunk["data: ".len .. chunk.len - 2];
    var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, json, .{});
    defer parsed.deinit();
    const choice = parsed.value.object.get("choices").?.array.items[0].object;
    try std.testing.expect(choice.get("finish_reason").? == .null);
    const field = if (choice.get("delta")) |d| d.object.get(key).? else choice.get(key).?;
    try std.testing.expectEqualStrings(want, field.string);
}

test "server emit: SSE chat and text chunks are exact, parseable JSON" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    const sv = try pair();
    defer closePair(sv);
    const chat_want = "data: {\"id\":\"vulkan_tf\",\"object\":\"chat.completion.chunk\",\"model\":\"m\\\"1\"," ++
        "\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\\\"b\\n\"},\"finish_reason\":null}]}\n\n";
    const text_want = "data: {\"id\":\"vulkan_tf\",\"object\":\"text_completion\",\"model\":\"m\\\"1\"," ++
        "\"choices\":[{\"index\":0,\"text\":\"x\",\"finish_reason\":null}]}\n\n";
    var chat = emitter(std.testing.allocator, sv[0], true);
    defer chat.deinit();
    try flushText(&chat, "a\"b\n");
    try expectReceived(sv[1], chat_want);
    try expectChoice(chat_want, "content", "a\"b\n");
    var text = emitter(std.testing.allocator, sv[0], false);
    defer text.deinit();
    try flushText(&text, "x");
    try expectReceived(sv[1], text_want);
    try expectChoice(text_want, "text", "x");
    try std.testing.expect(!chat.hit_stop and !text.hit_stop);
}

test "server emit: streamed deltas reuse one chunk buffer" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    const sv = try pair();
    defer closePair(sv);
    var counting = std.testing.FailingAllocator.init(std.testing.allocator, .{});
    var s = emitter(counting.allocator(), sv[0], true);
    defer s.deinit();
    var drain: [64 * 1024]u8 = undefined;
    try flushText(&s, "token");
    _ = net.recvChunk(sv[1], &drain);
    const before = counting.alloc_index;
    for (0..32) |_| {
        try flushText(&s, "token");
        _ = net.recvChunk(sv[1], &drain);
    }
    try std.testing.expectEqual(before, counting.alloc_index);
    try std.testing.expect(!s.hit_stop);
}

test "server emit: a chunk that cannot be built stops the stream instead of dropping text" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    const sv = try pair();
    defer closePair(sv);
    var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{});
    var s = emitter(failing.allocator(), sv[0], true);
    defer s.deinit();
    try s.pending.appendSlice(s.a, "lost");
    failing.fail_index = failing.alloc_index;
    s.flushRemainder();
    try std.testing.expect(s.hit_stop);
}
