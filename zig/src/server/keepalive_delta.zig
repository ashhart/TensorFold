//! TF_SSE_KEEPALIVE_DELTA=1: a chat stream's keepalive as an empty content delta, for clients that skip comments.
const std = @import("std");
const json = @import("json");
const Value = json.Value;
const Allocator = std.mem.Allocator;

/// The beat for `Out`, openai.zig's stream out (a parameter, so this file builds and tests without the server).
pub fn Beat(comptime Out: type) type {
    return struct {
        to: Out, // the stream's own out: its events, and its keepalive if a chunk cannot be built
        a: Allocator, // the request's arena, on the thread that writes the stream
        id: []const u8,
        created: i64,
        model: []const u8,

        /// `to` with its keepalive replaced by `chunk`'s.
        pub fn out(b: *@This()) Out {
            return .{ .ctx = b, .vt = &.{ .open = open, .event = event, .reply = reply, .keepalive = keepalive } };
        }

        /// A chat.completion.chunk of this stream: one choice, {"content": ""} as its delta, no finish reason.
        pub fn chunk(b: *const @This()) Allocator.Error!Value {
            const a = b.a;
            const o = try json.newObject(a);
            try o.put(a, "id", .{ .string = b.id });
            try o.put(a, "object", .{ .string = "chat.completion.chunk" });
            try o.put(a, "created", try json.intValue(a, b.created));
            try o.put(a, "model", .{ .string = b.model });
            const delta = try json.newObject(a);
            try delta.put(a, "content", .{ .string = "" });
            const choice = try json.newObject(a);
            try choice.put(a, "index", .{ .int = "0" });
            try choice.put(a, "delta", .{ .object = delta });
            try choice.put(a, "finish_reason", .null);
            const list = try a.alloc(Value, 1);
            list[0] = .{ .object = choice };
            try o.put(a, "choices", .{ .array = list });
            return .{ .object = o };
        }

        fn of(ctx: *anyopaque) *@This() {
            return @ptrCast(@alignCast(ctx));
        }
        fn open(ctx: *anyopaque, prompt_len: usize) error{Closed}!void {
            const b = of(ctx);
            return b.to.vt.open(b.to.ctx, prompt_len);
        }
        fn event(ctx: *anyopaque, payload: ?Value) error{Closed}!void {
            const b = of(ctx);
            return b.to.vt.event(b.to.ctx, payload);
        }
        fn reply(ctx: *anyopaque, status: u16, payload: Value) void {
            const b = of(ctx);
            b.to.vt.reply(b.to.ctx, status, payload);
        }
        fn keepalive(ctx: *anyopaque) error{Closed}!void {
            const b = of(ctx);
            const payload = b.chunk() catch return if (b.to.vt.keepalive) |k| k(b.to.ctx) else {};
            return b.to.vt.event(b.to.ctx, payload);
        }
    };
}

const testing = std.testing;

/// openai.Out's shape: the context and its four calls.
const TestOut = struct {
    ctx: *anyopaque,
    vt: *const VTable,
    const VTable = struct {
        open: *const fn (ctx: *anyopaque, prompt_len: usize) error{Closed}!void,
        event: *const fn (ctx: *anyopaque, payload: ?Value) error{Closed}!void,
        reply: *const fn (ctx: *anyopaque, status: u16, payload: Value) void,
        keepalive: ?*const fn (ctx: *anyopaque) error{Closed}!void = null,
    };
};

const Seen = struct {
    events: std.ArrayList([]const u8) = .empty,
    comments: usize = 0,
    a: Allocator,

    fn out(s: *Seen) TestOut {
        return .{ .ctx = s, .vt = &.{ .open = open, .event = event, .reply = reply, .keepalive = comment } };
    }
    fn open(_: *anyopaque, _: usize) error{Closed}!void {}
    fn event(ctx: *anyopaque, payload: ?Value) error{Closed}!void {
        const s: *Seen = @ptrCast(@alignCast(ctx));
        const text = if (payload) |p| json.stringify(s.a, p, .{}) catch return error.Closed else "[DONE]";
        s.events.append(s.a, text) catch return error.Closed;
    }
    fn reply(_: *anyopaque, _: u16, _: Value) void {}
    fn comment(ctx: *anyopaque) error{Closed}!void {
        const s: *Seen = @ptrCast(@alignCast(ctx));
        s.comments += 1;
    }
};

test "a delta keepalive is a whole chat chunk with an empty content delta; events pass through unchanged" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var seen: Seen = .{ .a = a };
    var b: Beat(TestOut) = .{ .to = seen.out(), .a = a, .id = "chatcmpl-x", .created = 1764900000, .model = "glm" };
    const o = b.out();
    try o.vt.keepalive.?(o.ctx);
    try o.vt.event(o.ctx, null);
    try testing.expectEqual(@as(usize, 0), seen.comments);
    try testing.expectEqual(@as(usize, 2), seen.events.items.len);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, seen.events.items[0], .{});
    const root = parsed.value.object;
    try testing.expectEqualStrings("chatcmpl-x", root.get("id").?.string);
    try testing.expectEqualStrings("chat.completion.chunk", root.get("object").?.string);
    try testing.expectEqual(@as(i64, 1764900000), root.get("created").?.integer);
    try testing.expectEqualStrings("glm", root.get("model").?.string);
    const choice = root.get("choices").?.array.items[0].object;
    try testing.expectEqual(@as(i64, 0), choice.get("index").?.integer);
    try testing.expectEqualStrings("", choice.get("delta").?.object.get("content").?.string);
    try testing.expect(choice.get("finish_reason").? == .null);
    try testing.expectEqualStrings("[DONE]", seen.events.items[1]);
}
