const std = @import("std");
const json = @import("json");
const stream = @import("core").stream_tool;
const ids = @import("ids.zig");
const http = @import("http_conn.zig");
const A = std.mem.Allocator;
const V = json.Value;

const Digest = struct {
    hash: std.crypto.hash.sha2.Sha256 = .init(.{}),
    fn write(ctx: *anyopaque, bytes: []const u8) error{Closed}!void {
        const d: *@This() = @ptrCast(@alignCast(ctx));
        d.hash.update(bytes);
    }
};

const Run = struct {
    a: A,
    srv: struct { gpa: A },
    out: @import("openai.zig").Out,
    plan: struct { input: struct { choice: u32 = 0 } = .{} } = .{},
    call_ids: ids.Calls,
    streamed_prose: bool = true,
    conn: *http.Conn,

    pub fn prose(_: *@This()) error{Closed}!void {}
    pub fn chunk(_: *@This(), delta: V, _: ?[]const u8) A.Error!V {
        return delta;
    }
    pub fn emit(r: *@This(), value: V) error{Closed}!void {
        return @import("sse.zig").data(r.conn, r.a, value);
    }
};

const corpus = [_]stream.StreamEvent{
    .{ .thinking_delta = "é😀" },
    .{ .text_delta = "text" },
    .{ .tool_call_start = .{ .index = 0, .name = "lookup" } },
    .{ .tool_call_args_delta = .{ .index = 0, .bytes = "{\"q\":\"€" } },
    .{ .tool_call_args_delta = .{ .index = 0, .bytes = "\"}" } },
    .{ .tool_call_end = 0 },
    .{ .truncated = .{ .reason = .unclosed_tool_call } },
    .{ .stop_matched = 0 },
};

fn exercise(gpa: A, messages: bool, repeats: usize, counting: ?*std.testing.FailingAllocator) ![32]u8 {
    var digest: Digest = .{};
    var conn: http.Conn = .{ .fd = -1, .peer = "", .buf = &.{}, .gpa = gpa, .write_hooks = .{ .ctx = &digest, .write = Digest.write } };
    var client: @import("openai_client.zig").ClientOut = .{ .conn = &conn, .a = gpa };
    const key: ids.Key = .of(ids.test_key_text);
    var run: Run = .{ .a = gpa, .srv = .{ .gpa = gpa }, .out = client.out(), .call_ids = .{ .key = &key, .body = .null }, .conn = &conn };
    var reply: @import("anthropic.zig").Reply = .{ .a = gpa, .conn = &conn, .model = "m" };
    for (corpus) |event| {
        if (messages) {
            try @import("stream_tool_anthropic.zig").emit(&reply, event, "call_0");
        } else try @import("stream_tool_wire.zig").emit(&run, event);
        if (counting) |c| try std.testing.expectEqual(c.allocated_bytes, c.freed_bytes);
        if (event == .tool_call_args_delta and event.tool_call_args_delta.bytes.len > 2) {
            for (0..repeats) |_| {
                const piece: stream.StreamEvent = .{ .tool_call_args_delta = .{ .index = 0, .bytes = "a" } };
                if (messages) {
                    try @import("stream_tool_anthropic.zig").emit(&reply, piece, "");
                } else try @import("stream_tool_wire.zig").emit(&run, piece);
                if (counting) |c| try std.testing.expectEqual(c.allocated_bytes, c.freed_bytes);
            }
        }
    }
    return digest.hash.finalResult();
}

test "stream tool serving: both wire adapters free every frame and exhaust OOM with resize_fail_index zero" {
    for ([_]bool{ false, true }) |messages| {
        const reference = try exercise(std.testing.allocator, messages, 0, null);
        var i: usize = 0;
        while (true) : (i += 1) {
            var fa: std.testing.FailingAllocator = .init(std.testing.allocator, .{ .fail_index = i, .resize_fail_index = 0 });
            if (exercise(fa.allocator(), messages, 0, &fa)) |digest| {
                try std.testing.expect(!fa.has_induced_failure);
                try std.testing.expectEqualSlices(u8, &reference, &digest);
                break;
            } else |e| {
                try std.testing.expectEqual(error.Closed, e);
                try std.testing.expect(fa.has_induced_failure);
            }
            try std.testing.expectEqual(fa.allocated_bytes, fa.freed_bytes);
        }
        var fa: std.testing.FailingAllocator = .init(std.testing.allocator, .{ .resize_fail_index = 0 });
        _ = try exercise(fa.allocator(), messages, 8192, &fa);
        try std.testing.expectEqual(fa.allocated_bytes, fa.freed_bytes);
    }
}
