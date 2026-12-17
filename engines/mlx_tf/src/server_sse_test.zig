//! Streamed completion writer checks with an in-memory sink: exact chunks, buffer reuse and allocation failure.
const std = @import("std");
const StopMatcher = @import("server.zig").StopMatcher;

var sent: std.ArrayList(u8) = .empty;

fn sink(fd: c_int, data: []const u8) bool {
    if (fd < 0) return false;
    sent.appendSlice(std.testing.allocator, data) catch return false;
    return true;
}

const Sse = @import("server_sse.zig").SseCtx(struct {}, sink);

fn writer(a: std.mem.Allocator, is_chat: bool, stops: StopMatcher) Sse {
    return .{ .a = a, .fd = 0, .tok = undefined, .model_name = "m\"1", .is_chat = is_chat, .stops = stops };
}

fn takeSent() []const u8 {
    const out = sent.items;
    sent.items.len = 0;
    return out;
}

fn expectChoice(chunk: []const u8, key: []const u8, want: []const u8) !void {
    var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, chunk["data: ".len .. chunk.len - 2], .{});
    defer parsed.deinit();
    const choice = parsed.value.object.get("choices").?.array.items[0].object;
    try std.testing.expect(choice.get("finish_reason").? == .null);
    const field = if (choice.get("delta")) |d| d.object.get(key).? else choice.get(key).?;
    try std.testing.expectEqualStrings(want, field.string);
}

test "sse writer: chat and text chunks keep their exact bytes and parse as JSON" {
    defer sent.clearAndFree(std.testing.allocator);
    var chat = writer(std.testing.allocator, true, .{});
    defer chat.deinit();
    chat.push("a\"b\n");
    const chat_want = "data: {\"id\":\"mlx_tf\",\"object\":\"chat.completion.chunk\",\"model\":\"m\\\"1\"," ++
        "\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\\\"b\\n\"},\"finish_reason\":null}]}\n\n";
    try std.testing.expectEqualStrings(chat_want, takeSent());
    try expectChoice(chat_want, "content", "a\"b\n");
    var text = writer(std.testing.allocator, false, .{});
    defer text.deinit();
    text.push("x");
    const text_want = "data: {\"id\":\"mlx_tf\",\"object\":\"text_completion\",\"model\":\"m\\\"1\"," ++
        "\"choices\":[{\"index\":0,\"text\":\"x\",\"finish_reason\":null}]}\n\n";
    try std.testing.expectEqualStrings(text_want, takeSent());
    try expectChoice(text_want, "text", "x");
}

test "sse writer: stop sequences hold back text and end the stream before the stop" {
    defer sent.clearAndFree(std.testing.allocator);
    var stops: StopMatcher = .{ .count = 1, .max_len = 3 };
    stops.stops[0] = "END";
    var s = writer(std.testing.allocator, false, stops);
    defer s.deinit();
    for ([_][]const u8{ "ab", "cE", "N", "Dz" }) |piece| s.push(piece);
    try std.testing.expect(s.hit_stop);
    const out = takeSent();
    const ab = std.mem.indexOf(u8, out, "\"text\":\"ab\"").?;
    const c = std.mem.indexOf(u8, out, "\"text\":\"c\"").?;
    try std.testing.expect(ab < c and std.mem.indexOf(u8, out, "END") == null);
    s.flushRemainder();
    try std.testing.expectEqual(@as(usize, 0), sent.items.len);
}

test "sse writer: streamed deltas reuse one chunk buffer" {
    defer sent.clearAndFree(std.testing.allocator);
    var counting = std.testing.FailingAllocator.init(std.testing.allocator, .{});
    var s = writer(counting.allocator(), true, .{});
    defer s.deinit();
    s.push("token");
    const before = counting.alloc_index;
    for (0..32) |_| s.push("token");
    try std.testing.expectEqual(before, counting.alloc_index);
    try std.testing.expect(!s.hit_stop);
}

test "sse writer: a chunk that cannot be built stops the stream instead of dropping text" {
    defer sent.clearAndFree(std.testing.allocator);
    var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{});
    var s = writer(failing.allocator(), true, .{});
    defer s.deinit();
    failing.fail_index = failing.alloc_index;
    s.push("lost");
    try std.testing.expect(s.hit_stop);
    try std.testing.expectEqual(@as(usize, 0), sent.items.len);
}

test "sse writer: held-back text that cannot grow stops the stream instead of dropping it" {
    defer sent.clearAndFree(std.testing.allocator);
    var stops: StopMatcher = .{ .count = 1, .max_len = 3 };
    stops.stops[0] = "END";
    var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{});
    var s = writer(failing.allocator(), false, stops);
    defer s.deinit();
    failing.fail_index = failing.alloc_index;
    s.push("lost");
    try std.testing.expect(s.hit_stop);
}

test "sse writer: push latches stop and write failures instead of emitting trailing chunks" {
    defer sent.clearAndFree(std.testing.allocator);
    var stops: StopMatcher = .{ .count = 1, .max_len = 3 };
    stops.stops[0] = "END";
    var stopped = writer(std.testing.allocator, false, stops);
    defer stopped.deinit();
    for ([_][]const u8{ "ab", "cEND", "AFTER", "MORE" }) |piece| stopped.push(piece);
    try std.testing.expect(stopped.hit_stop);
    try std.testing.expectEqual(@as(usize, 0), stopped.pending.items.len);
    const out = takeSent();
    try std.testing.expect(std.mem.indexOf(u8, out, "\"text\":\"abc\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, out, "END") == null);
    try std.testing.expect(std.mem.indexOf(u8, out, "AFTER") == null);
    try std.testing.expect(std.mem.indexOf(u8, out, "MORE") == null);

    var broken = writer(std.testing.allocator, true, .{});
    defer broken.deinit();
    broken.fd = -1;
    broken.push("first");
    try std.testing.expect(broken.hit_stop);
    broken.fd = 0;
    broken.push("second");
    try std.testing.expectEqual(@as(usize, 0), sent.items.len);

    var held_fail = writer(std.testing.allocator, false, stops);
    defer held_fail.deinit();
    held_fail.fd = -1;
    held_fail.push("abcdef");
    try std.testing.expect(held_fail.hit_stop);
    try std.testing.expectEqual(@as(usize, 0), held_fail.pending.items.len);
    held_fail.fd = 0;
    held_fail.push("ghij");
    try std.testing.expectEqual(@as(usize, 0), sent.items.len);
}

test "sse writer: zero max_len stop matcher and null emit context do not panic" {
    defer sent.clearAndFree(std.testing.allocator);
    const FakeTok = struct {
        pub fn decodeToken(_: *@This(), _: u32) []const u8 {
            return "tok";
        }
    };
    const EmitSse = @import("server_sse.zig").SseCtx(FakeTok, sink);
    EmitSse.emit(null, 0);
    var stops: StopMatcher = .{ .count = 1, .max_len = 0 };
    stops.stops[0] = "END";
    var s = writer(std.testing.allocator, false, stops);
    defer s.deinit();
    s.push("hello");
    try std.testing.expect(!s.hit_stop);
    try std.testing.expectEqual(@as(usize, 0), s.pending.items.len);
    try std.testing.expect(std.mem.indexOf(u8, takeSent(), "\"text\":\"hello\"") != null);
}
