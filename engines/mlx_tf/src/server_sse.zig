//! The streamed completion writer: SSE chunks, stop-sequence hold-back and the final flush.
const server = @import("server.zig");
const std = @import("std");
const StopMatcher = server.StopMatcher;
const appendJsonEscaped = server.appendJsonEscaped;

/// The longest prefix of `text` that does not end inside a UTF-8 sequence; at most 3 trailing bytes are held.
fn wholeUtf8Len(text: []const u8) usize {
    var back: usize = 1;
    while (back <= @min(text.len, 3)) : (back += 1) {
        const b = text[text.len - back];
        if (b & 0xC0 == 0x80) continue;
        const need = std.unicode.utf8ByteSequenceLength(b) catch return text.len;
        return if (need > back) text.len - back else text.len;
    }
    return text.len;
}

pub fn SseCtx(comptime Tokenizer: type, comptime writeAll: fn (c_int, []const u8) bool) type {
    return struct {
        a: std.mem.Allocator,
        fd: c_int,
        tok: *Tokenizer,
        model_name: []const u8,
        is_chat: bool,
        stops: StopMatcher,
        pending: std.ArrayList(u8) = .empty,
        chunk: std.ArrayList(u8) = .empty,
        hit_stop: bool = false,

        pub fn deinit(s: *@This()) void {
            s.pending.deinit(s.a);
            s.chunk.deinit(s.a);
        }

        fn writeDelta(s: *@This(), text: []const u8) void {
            if (text.len == 0) return;
            s.chunk.clearRetainingCapacity();
            s.appendDelta(text) catch {
                s.hit_stop = true;
                return;
            };
            if (!writeAll(s.fd, s.chunk.items)) s.hit_stop = true;
        }

        fn appendDelta(s: *@This(), text: []const u8) !void {
            const buf = &s.chunk;
            if (s.is_chat) {
                try buf.appendSlice(s.a, "data: {\"id\":\"mlx_tf\",\"object\":\"chat.completion.chunk\",\"model\":\"");
                try appendJsonEscaped(s.a, buf, s.model_name);
                try buf.appendSlice(s.a, "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"");
                try appendJsonEscaped(s.a, buf, text);
                try buf.appendSlice(s.a, "\"},\"finish_reason\":null}]}\n\n");
            } else {
                try buf.appendSlice(s.a, "data: {\"id\":\"mlx_tf\",\"object\":\"text_completion\",\"model\":\"");
                try appendJsonEscaped(s.a, buf, s.model_name);
                try buf.appendSlice(s.a, "\",\"choices\":[{\"index\":0,\"text\":\"");
                try appendJsonEscaped(s.a, buf, text);
                try buf.appendSlice(s.a, "\",\"finish_reason\":null}]}\n\n");
            }
        }

        pub fn emit(raw: ?*anyopaque, tok_id: u32) void {
            const ptr = raw orelse return;
            const s: *@This() = @ptrCast(@alignCast(ptr));
            if (s.hit_stop) return;
            s.push(s.tok.decodeToken(tok_id));
        }

        pub fn push(s: *@This(), piece: []const u8) void {
            if (s.hit_stop) return;
            if (s.stops.count == 0 and s.pending.items.len == 0) {
                const whole = wholeUtf8Len(piece);
                s.writeDelta(piece[0..whole]);
                if (s.hit_stop) return;
                // A character's leading bytes wait in `pending` for the token that completes them.
                if (whole < piece.len) s.pending.appendSlice(s.a, piece[whole..]) catch {
                    s.pending.clearRetainingCapacity();
                    s.hit_stop = true;
                };
                return;
            }
            s.pending.appendSlice(s.a, piece) catch {
                s.pending.clearRetainingCapacity();
                s.hit_stop = true;
                return;
            };
            if (s.stops.findEarliest(s.pending.items)) |pos| {
                s.writeDelta(s.pending.items[0..pos]);
                s.pending.clearRetainingCapacity();
                s.hit_stop = true;
                return;
            }
            const hold = if (s.stops.count > 0) s.stops.max_len -| 1 else 0;
            if (s.pending.items.len > hold) {
                const flush_n = wholeUtf8Len(s.pending.items[0 .. s.pending.items.len - hold]);
                if (flush_n == 0) return;
                s.writeDelta(s.pending.items[0..flush_n]);
                if (s.hit_stop) {
                    s.pending.clearRetainingCapacity();
                    return;
                }
                const rest = s.pending.items.len - flush_n;
                std.mem.copyForwards(u8, s.pending.items[0..rest], s.pending.items[flush_n..]);
                s.pending.items.len = rest;
            }
        }

        pub fn flushRemainder(s: *@This()) void {
            if (!s.hit_stop and s.pending.items.len > 0) {
                const whole = wholeUtf8Len(s.pending.items);
                if (whole == s.pending.items.len) {
                    s.writeDelta(s.pending.items);
                } else {
                    if (whole > 0) s.writeDelta(s.pending.items[0..whole]);
                    if (!s.hit_stop) s.writeDelta("\xEF\xBF\xBD");
                }
                s.pending.clearRetainingCapacity();
            }
        }
    };
}

var test_sent: std.ArrayList(u8) = .empty;

fn testSink(fd: c_int, data: []const u8) bool {
    if (fd < 0) return false;
    test_sent.appendSlice(std.testing.allocator, data) catch return false;
    return true;
}

test "sse writer: a character split across tokens streams whole, never as a broken UTF-8 delta" {
    const a = std.testing.allocator;
    defer test_sent.clearAndFree(a);
    // U+1F600 is F0 9F 98 80; byte-level BPE vocabularies emit such characters as several tokens.
    const pieces = [_][]const u8{ "a\xF0\x9F", "\x98\x80b", "c" };
    for ([_]bool{ false, true }) |with_stop| {
        var stops: StopMatcher = .{};
        if (with_stop) {
            stops.stops[0] = "END";
            stops.count = 1;
            stops.max_len = 3;
        }
        const Sse = SseCtx(struct {}, testSink);
        var s: Sse = .{ .a = a, .fd = 0, .tok = undefined, .model_name = "m", .is_chat = false, .stops = stops };
        defer s.deinit();
        for (pieces) |p| s.push(p);
        s.flushRemainder();
        var joined: std.ArrayList(u8) = .empty;
        defer joined.deinit(a);
        var chunks = std.mem.splitSequence(u8, test_sent.items, "\n\n");
        while (chunks.next()) |chunk| {
            if (chunk.len == 0) continue;
            try std.testing.expect(std.unicode.utf8ValidateSlice(chunk));
            var parsed = try std.json.parseFromSlice(std.json.Value, a, chunk["data: ".len..], .{});
            defer parsed.deinit();
            try joined.appendSlice(a, parsed.value.object.get("choices").?.array.items[0].object.get("text").?.string);
        }
        try std.testing.expectEqualStrings("a\xF0\x9F\x98\x80bc", joined.items);
        try std.testing.expect(!s.hit_stop);
        test_sent.clearRetainingCapacity();
    }
}

test "sse writer: a failed write ahead of held UTF-8 bytes latches and keeps nothing pending" {
    const a = std.testing.allocator;
    defer test_sent.clearAndFree(a);
    const Sse = SseCtx(struct {}, testSink);
    var s: Sse = .{ .a = a, .fd = -1, .tok = undefined, .model_name = "m", .is_chat = false, .stops = .{} };
    defer s.deinit();
    s.push("a\xF0\x9F");
    try std.testing.expect(s.hit_stop);
    try std.testing.expectEqual(@as(usize, 0), s.pending.items.len);
    s.fd = 0;
    s.push("\x98\x80b");
    s.flushRemainder();
    try std.testing.expectEqual(@as(usize, 0), test_sent.items.len);
}

test "sse writer: final flush replaces an incomplete UTF-8 tail" {
    const a = std.testing.allocator;
    defer test_sent.clearAndFree(a);
    const Sse = SseCtx(struct {}, testSink);
    for ([_]bool{ false, true }) |with_stop| {
        var stops: StopMatcher = .{};
        if (with_stop) {
            stops.stops[0] = "END";
            stops.count = 1;
            stops.max_len = 3;
        }
        for ([_][]const u8{ "\xC3", "\xE2\x82", "\xF0\x9F\x98" }) |tail| {
            test_sent.clearRetainingCapacity();
            var s: Sse = .{ .a = a, .fd = 0, .tok = undefined, .model_name = "m", .is_chat = false, .stops = stops };
            defer s.deinit();
            s.push("ok");
            s.push(tail);
            s.flushRemainder();
            try std.testing.expect(!s.hit_stop);
            try std.testing.expectEqual(@as(usize, 0), s.pending.items.len);
            var joined: std.ArrayList(u8) = .empty;
            defer joined.deinit(a);
            var chunks = std.mem.splitSequence(u8, test_sent.items, "\n\n");
            while (chunks.next()) |chunk| {
                if (chunk.len == 0) continue;
                try std.testing.expect(std.unicode.utf8ValidateSlice(chunk));
                var parsed = try std.json.parseFromSlice(std.json.Value, a, chunk["data: ".len..], .{});
                defer parsed.deinit();
                const choice = parsed.value.object.get("choices").?.array.items[0].object;
                try joined.appendSlice(a, choice.get("text").?.string);
            }
            try std.testing.expectEqualStrings("ok\xEF\xBF\xBD", joined.items);
        }
    }
    test_sent.clearRetainingCapacity();
    var complete: Sse = .{ .a = a, .fd = 0, .tok = undefined, .model_name = "m", .is_chat = false, .stops = .{} };
    defer complete.deinit();
    complete.push("ok\xE2\x82");
    complete.push("\xAC");
    complete.flushRemainder();
    try std.testing.expect(std.unicode.utf8ValidateSlice(test_sent.items));
    try std.testing.expect(std.mem.indexOf(u8, test_sent.items, "\xE2\x82\xAC") != null);
    try std.testing.expect(std.mem.indexOf(u8, test_sent.items, "\xEF\xBF\xBD") == null);
    test_sent.clearRetainingCapacity();
    var failing: Sse = .{ .a = a, .fd = -1, .tok = undefined, .model_name = "m", .is_chat = false, .stops = .{} };
    defer failing.deinit();
    try failing.pending.appendSlice(a, "ok\xC3");
    failing.flushRemainder();
    try std.testing.expect(failing.hit_stop);
    try std.testing.expectEqual(@as(usize, 0), failing.pending.items.len);
    try std.testing.expectEqual(@as(usize, 0), test_sent.items.len);
}
