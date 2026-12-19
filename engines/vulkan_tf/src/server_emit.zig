//! The completion-local response emitter, with its literal type and method bodies.
const ParsedToolCall = @import("server_request.zig").ParsedToolCall;
const StopMatcher = @import("server_request.zig").StopMatcher;
const Tokenizer = @import("tokenizer.zig").Tokenizer;
const appendJsonEscaped = @import("server_request.zig").appendJsonEscaped;
const net = @import("server_net.zig").net;
const parseInkling2ToolPayload = @import("server_request.zig").parseInkling2ToolPayload;
const loop_guard = @import("loop_guard.zig");
const std = @import("std");

/// Longest prefix of `text` that does not end inside a UTF-8 sequence; at most 3 trailing bytes are held.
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

pub const Emitter = struct {
    pub fn Context() type {
        const Ink2Phase = enum { idle, after_model, thinking, text, tool_json };

        const EmitCtx = struct {
            a: std.mem.Allocator,
            sock: net.Socket,
            tok: *Tokenizer,
            model_name: []const u8,
            is_chat: bool,
            is_inkling2: bool,
            stream: bool,
            stops: StopMatcher,
            pending: std.ArrayList(u8) = .empty,
            full_text: std.ArrayList(u8) = .empty,
            full_reasoning: std.ArrayList(u8) = .empty,
            tool_calls: std.ArrayList(ParsedToolCall) = .empty,
            ink2_phase: Ink2Phase = .idle,
            ink2_header: std.ArrayList(u8) = .empty,
            ink2_tool_buf: std.ArrayList(u8) = .empty,
            think_pending: std.ArrayList(u8) = .empty,
            sse: std.ArrayList(u8) = .empty,
            hit_stop: bool = false,
            in_think: bool = false,
            loop_mode: loop_guard.Mode = .off,
            out_ids: std.ArrayList(u32) = .empty,

            pub fn deinit(s: *@This()) void {
                s.pending.deinit(s.a);
                s.full_text.deinit(s.a);
                s.full_reasoning.deinit(s.a);
                for (s.tool_calls.items) |*tc| tc.deinit(s.a);
                s.tool_calls.deinit(s.a);
                s.ink2_header.deinit(s.a);
                s.ink2_tool_buf.deinit(s.a);
                s.think_pending.deinit(s.a);
                s.sse.deinit(s.a);
                s.out_ids.deinit(s.a);
            }

            fn sendChunk(s: *@This()) void {
                if (!net.sendAll(s.sock, s.sse.items)) s.hit_stop = true;
            }

            fn writeDeltaField(s: *@This(), field: []const u8, text: []const u8) void {
                if (text.len == 0) return;
                s.sse.clearRetainingCapacity();
                s.appendDeltaField(field, text) catch {
                    s.hit_stop = true;
                    return;
                };
                s.sendChunk();
            }

            fn appendDeltaField(s: *@This(), field: []const u8, text: []const u8) !void {
                const buf = &s.sse;
                if (s.is_chat) {
                    try buf.appendSlice(s.a, "data: {\"id\":\"vulkan_tf\",\"object\":\"chat.completion.chunk\",\"model\":\"");
                    try appendJsonEscaped(s.a, buf, s.model_name);
                    try buf.appendSlice(s.a, "\",\"choices\":[{\"index\":0,\"delta\":{\"");
                    try buf.appendSlice(s.a, field);
                    try buf.appendSlice(s.a, "\":\"");
                    try appendJsonEscaped(s.a, buf, text);
                    try buf.appendSlice(s.a, "\"},\"finish_reason\":null}]}\n\n");
                } else {
                    try buf.appendSlice(s.a, "data: {\"id\":\"vulkan_tf\",\"object\":\"text_completion\",\"model\":\"");
                    try appendJsonEscaped(s.a, buf, s.model_name);
                    try buf.appendSlice(s.a, "\",\"choices\":[{\"index\":0,\"text\":\"");
                    try appendJsonEscaped(s.a, buf, text);
                    try buf.appendSlice(s.a, "\",\"finish_reason\":null}]}\n\n");
                }
            }

            fn writeDelta(s: *@This(), text: []const u8) void {
                s.writeDeltaField("content", text);
            }

            fn writeToolCallDelta(s: *@This(), idx: usize, tc: ParsedToolCall) void {
                s.sse.clearRetainingCapacity();
                s.appendToolCallDelta(idx, tc) catch {
                    s.hit_stop = true;
                    return;
                };
                s.sendChunk();
            }

            fn appendToolCallDelta(s: *@This(), idx: usize, tc: ParsedToolCall) !void {
                const buf = &s.sse;
                try buf.appendSlice(s.a, "data: {\"id\":\"vulkan_tf\",\"object\":\"chat.completion.chunk\",\"model\":\"");
                try appendJsonEscaped(s.a, buf, s.model_name);
                var id_hdr: [96]u8 = undefined;
                const hdr = try std.fmt.bufPrint(&id_hdr, "\",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":{d},\"id\":\"", .{idx});
                try buf.appendSlice(s.a, hdr);
                try appendJsonEscaped(s.a, buf, tc.id);
                try buf.appendSlice(s.a, "\",\"type\":\"function\",\"function\":{\"name\":\"");
                try appendJsonEscaped(s.a, buf, tc.name);
                try buf.appendSlice(s.a, "\",\"arguments\":\"");
                try appendJsonEscaped(s.a, buf, tc.args_json);
                try buf.appendSlice(s.a, "\"}}]},\"finish_reason\":null}]}\n\n");
            }

            fn emitContentText(s: *@This(), piece: []const u8) bool {
                if (s.hit_stop) return false;
                if (piece.len == 0) return true;
                if (!s.stream) {
                    s.full_text.appendSlice(s.a, piece) catch return false;
                    if (s.stops.count > 0) {
                        if (s.stops.findEarliest(s.full_text.items)) |pos| {
                            s.full_text.items.len = pos;
                            s.hit_stop = true;
                            return false;
                        }
                    }
                    return true;
                }
                if (s.stops.count == 0 and s.pending.items.len == 0) {
                    const whole = wholeUtf8Len(piece);
                    s.writeDelta(piece[0..whole]);
                    if (s.hit_stop) return false;
                    if (whole < piece.len) s.pending.appendSlice(s.a, piece[whole..]) catch {
                        s.pending.clearRetainingCapacity();
                        s.hit_stop = true;
                        return false;
                    };
                    return true;
                }
                s.pending.appendSlice(s.a, piece) catch {
                    s.pending.clearRetainingCapacity();
                    s.hit_stop = true;
                    return false;
                };
                if (s.stops.count > 0) {
                    if (s.stops.findEarliest(s.pending.items)) |pos| {
                        s.writeDelta(s.pending.items[0..pos]);
                        s.pending.clearRetainingCapacity();
                        s.hit_stop = true;
                        return false;
                    }
                }
                const hold = if (s.stops.count > 0) s.stops.max_len -| 1 else 0;
                if (s.pending.items.len > hold) {
                    const flush_n = wholeUtf8Len(s.pending.items[0 .. s.pending.items.len - hold]);
                    if (flush_n == 0) return true;
                    s.writeDelta(s.pending.items[0..flush_n]);
                    if (s.hit_stop) {
                        s.pending.clearRetainingCapacity();
                        return false;
                    }
                    const rest = s.pending.items.len - flush_n;
                    std.mem.copyForwards(u8, s.pending.items[0..rest], s.pending.items[flush_n..]);
                    s.pending.items.len = rest;
                }
                return !s.hit_stop;
            }

            // Streamed thought text holds a character split across tokens until it is whole, like content text.
            fn writeThought(s: *@This(), piece: []const u8) void {
                s.think_pending.appendSlice(s.a, piece) catch {
                    s.think_pending.clearRetainingCapacity();
                    s.hit_stop = true;
                    return;
                };
                const text = s.think_pending.items;
                const whole = wholeUtf8Len(text);
                s.writeDeltaField("reasoning_content", text[0..whole]);
                std.mem.copyForwards(u8, text[0 .. text.len - whole], text[whole..]);
                s.think_pending.items.len = text.len - whole;
            }

            fn flushThought(s: *@This()) void {
                if (s.think_pending.items.len == 0) return;
                s.think_pending.clearRetainingCapacity();
                if (!s.hit_stop) s.writeDeltaField("reasoning_content", "\xEF\xBF\xBD");
            }

            fn finalizeToolCall(s: *@This()) void {
                const tc = parseInkling2ToolPayload(s.a, s.tool_calls.items.len, s.ink2_header.items, s.ink2_tool_buf.items) catch return;
                const idx = s.tool_calls.items.len;
                s.tool_calls.append(s.a, tc) catch {
                    var tmp = tc;
                    tmp.deinit(s.a);
                    return;
                };
                if (s.stream) {
                    s.writeToolCallDelta(idx, s.tool_calls.items[idx]);
                }
            }

            fn onInk2Piece(s: *@This(), piece: []const u8) bool {
                defer if (s.ink2_phase != .thinking) s.flushThought();
                if (std.mem.eql(u8, piece, "<|content_model_end_sampling|>")) {
                    if (s.ink2_phase == .tool_json and s.ink2_tool_buf.items.len > 0) {
                        s.finalizeToolCall();
                        s.ink2_tool_buf.clearRetainingCapacity();
                    }
                    s.ink2_phase = .idle;
                    return false;
                }
                if (std.mem.eql(u8, piece, "<|message_model|>")) {
                    s.ink2_phase = .after_model;
                    s.ink2_header.clearRetainingCapacity();
                    return true;
                }
                if (std.mem.eql(u8, piece, "<|content_thinking|>")) {
                    s.ink2_phase = .thinking;
                    return true;
                }
                if (std.mem.eql(u8, piece, "<|content_text|>")) {
                    s.ink2_phase = .text;
                    return true;
                }
                if (std.mem.eql(u8, piece, "<|content_invoke_tool_json|>") or std.mem.eql(u8, piece, "<|content_invoke_tool_text|>")) {
                    s.ink2_phase = .tool_json;
                    s.ink2_tool_buf.clearRetainingCapacity();
                    return true;
                }
                if (std.mem.eql(u8, piece, "<|end_message|>")) {
                    if (s.ink2_phase == .tool_json) {
                        s.finalizeToolCall();
                        s.ink2_tool_buf.clearRetainingCapacity();
                    }
                    s.ink2_header.clearRetainingCapacity();
                    s.ink2_phase = .idle;
                    return !s.hit_stop;
                }
                switch (s.ink2_phase) {
                    .after_model => {
                        s.ink2_header.appendSlice(s.a, piece) catch return false;
                        return true;
                    },
                    .thinking => {
                        if (s.stream) {
                            s.writeThought(piece);
                            return !s.hit_stop;
                        }
                        s.full_reasoning.appendSlice(s.a, piece) catch return false;
                        return true;
                    },
                    .tool_json => {
                        s.ink2_tool_buf.appendSlice(s.a, piece) catch return false;
                        return true;
                    },
                    .text, .idle => return s.emitContentText(piece),
                }
            }

            pub fn onTok(raw: ?*anyopaque, tok_id: u32) bool {
                const s: *@This() = @ptrCast(@alignCast(raw.?));
                if (s.hit_stop) return false;
                const piece = s.tok.decodeToken(tok_id);
                const ok = if (s.is_inkling2) s.onInk2Piece(piece) else s.emitContentText(piece);
                if (!ok) return false;
                if (s.loop_mode != .off) {
                    if (std.mem.eql(u8, piece, "<think>") or std.mem.eql(u8, piece, "[THINK]") or std.mem.eql(u8, piece, "<|content_thinking|>")) {
                        s.in_think = true;
                    } else if (std.mem.eql(u8, piece, "</think>") or std.mem.eql(u8, piece, "[/THINK]") or std.mem.eql(u8, piece, "<|content_text|>")) {
                        s.in_think = false;
                    }
                    s.out_ids.append(s.a, tok_id) catch {};
                    if (loop_guard.shouldStop(s.out_ids.items, s.in_think, s.loop_mode)) {
                        s.hit_stop = true;
                        return false;
                    }
                }
                return true;
            }

            pub fn flushRemainder(s: *@This()) void {
                s.flushThought();
                if (s.is_inkling2 and s.ink2_phase == .tool_json and s.ink2_tool_buf.items.len > 0) {
                    s.finalizeToolCall();
                    s.ink2_tool_buf.clearRetainingCapacity();
                    s.ink2_phase = .idle;
                }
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
        return EmitCtx;
    }
};

test "server emit: streams complete UTF-8 characters across chunks" {
    if (comptime @import("builtin").os.tag == .windows) return error.SkipZigTest;
    const Local = struct {
        extern "c" fn socketpair(domain: c_int, kind: c_int, protocol: c_int, sv: *[2]c_int) c_int;
        extern "c" fn shutdown(fd: c_int, how: c_int) c_int;
    };
    const a = std.testing.allocator;
    for ([_]bool{ false, true }) |with_stop| {
        var sv: [2]c_int = undefined;
        if (Local.socketpair(1, 1, 0, &sv) != 0) return error.SocketPairFailed;
        defer net.closeSock(sv[0]);
        defer net.closeSock(sv[1]);
        var stops = StopMatcher{};
        if (with_stop) {
            stops.stops[0] = "END";
            stops.count = 1;
            stops.max_len = 3;
        }
        var s: Emitter.Context() = .{
            .a = a,
            .sock = sv[0],
            .tok = undefined,
            .model_name = "m",
            .is_chat = false,
            .is_inkling2 = false,
            .stream = true,
            .stops = stops,
        };
        defer s.deinit();
        try std.testing.expect(s.emitContentText("a\xF0\x9F"));
        try std.testing.expect(s.emitContentText("\x98\x80b"));
        s.flushRemainder();
        try std.testing.expect(!s.hit_stop);
        if (Local.shutdown(sv[0], 1) != 0) return error.ShutdownFailed;
        var wire: std.ArrayList(u8) = .empty;
        defer wire.deinit(a);
        var buf: [2048]u8 = undefined;
        while (true) {
            const n = net.recvChunk(sv[1], &buf);
            if (n < 0) return error.ReceiveFailed;
            if (n == 0) break;
            try wire.appendSlice(a, buf[0..@intCast(n)]);
        }
        var joined: std.ArrayList(u8) = .empty;
        defer joined.deinit(a);
        var chunks = std.mem.splitSequence(u8, wire.items, "\n\n");
        while (chunks.next()) |chunk| {
            if (chunk.len == 0) continue;
            try std.testing.expect(std.unicode.utf8ValidateSlice(chunk));
            var parsed = try std.json.parseFromSlice(std.json.Value, a, chunk["data: ".len..], .{});
            defer parsed.deinit();
            const choice = parsed.value.object.get("choices").?.array.items[0].object;
            try joined.appendSlice(a, choice.get("text").?.string);
        }
        try std.testing.expectEqualStrings("a\xF0\x9F\x98\x80b", joined.items);
    }
}

test "server emit: final flush replaces incomplete trailing UTF-8" {
    if (comptime @import("builtin").os.tag == .windows) return error.SkipZigTest;
    const Local = struct {
        extern "c" fn socketpair(domain: c_int, kind: c_int, protocol: c_int, sv: *[2]c_int) c_int;
        extern "c" fn shutdown(fd: c_int, how: c_int) c_int;
    };
    const a = std.testing.allocator;
    for ([_]bool{ false, true }) |with_stop| {
        var stops = StopMatcher{};
        if (with_stop) {
            stops.stops[0] = "END";
            stops.count = 1;
            stops.max_len = 3;
        }
        for ([_][]const u8{ "\xC3", "\xE2\x82", "\xF0\x9F\x98" }) |tail| {
            var sv: [2]c_int = undefined;
            if (Local.socketpair(1, 1, 0, &sv) != 0) return error.SocketPairFailed;
            defer net.closeSock(sv[0]);
            defer net.closeSock(sv[1]);
            var s: Emitter.Context() = .{
                .a = a,
                .sock = sv[0],
                .tok = undefined,
                .model_name = "m",
                .is_chat = false,
                .is_inkling2 = false,
                .stream = true,
                .stops = stops,
            };
            defer s.deinit();
            try std.testing.expect(s.emitContentText("ok"));
            try std.testing.expect(s.emitContentText(tail));
            s.flushRemainder();
            try std.testing.expect(!s.hit_stop);
            try std.testing.expectEqual(@as(usize, 0), s.pending.items.len);
            if (Local.shutdown(sv[0], 1) != 0) return error.ShutdownFailed;
            var wire: std.ArrayList(u8) = .empty;
            defer wire.deinit(a);
            var buf: [2048]u8 = undefined;
            while (true) {
                const n = net.recvChunk(sv[1], &buf);
                if (n < 0) return error.ReceiveFailed;
                if (n == 0) break;
                try wire.appendSlice(a, buf[0..@intCast(n)]);
            }
            var joined: std.ArrayList(u8) = .empty;
            defer joined.deinit(a);
            var chunks = std.mem.splitSequence(u8, wire.items, "\n\n");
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
    {
        var sv: [2]c_int = undefined;
        if (Local.socketpair(1, 1, 0, &sv) != 0) return error.SocketPairFailed;
        defer net.closeSock(sv[0]);
        defer net.closeSock(sv[1]);
        var complete: Emitter.Context() = .{
            .a = a,
            .sock = sv[0],
            .tok = undefined,
            .model_name = "m",
            .is_chat = false,
            .is_inkling2 = false,
            .stream = true,
            .stops = .{},
        };
        defer complete.deinit();
        try std.testing.expect(complete.emitContentText("ok\xE2\x82"));
        try std.testing.expect(complete.emitContentText("\xAC"));
        complete.flushRemainder();
        try std.testing.expect(!complete.hit_stop);
        try std.testing.expectEqual(@as(usize, 0), complete.pending.items.len);
        if (Local.shutdown(sv[0], 1) != 0) return error.ShutdownFailed;
        var wire: std.ArrayList(u8) = .empty;
        defer wire.deinit(a);
        var buf: [2048]u8 = undefined;
        while (true) {
            const n = net.recvChunk(sv[1], &buf);
            if (n < 0) return error.ReceiveFailed;
            if (n == 0) break;
            try wire.appendSlice(a, buf[0..@intCast(n)]);
        }
        try std.testing.expect(std.unicode.utf8ValidateSlice(wire.items));
        try std.testing.expect(std.mem.indexOf(u8, wire.items, "\xE2\x82\xAC") != null);
        try std.testing.expect(std.mem.indexOf(u8, wire.items, "\xEF\xBF\xBD") == null);
    }
    {
        var sv: [2]c_int = undefined;
        if (Local.socketpair(1, 1, 0, &sv) != 0) return error.SocketPairFailed;
        defer net.closeSock(sv[0]);
        defer net.closeSock(sv[1]);
        var failing: Emitter.Context() = .{
            .a = a,
            .sock = -1,
            .tok = undefined,
            .model_name = "m",
            .is_chat = false,
            .is_inkling2 = false,
            .stream = true,
            .stops = .{},
        };
        defer failing.deinit();
        try failing.pending.appendSlice(a, "ok\xC3");
        failing.flushRemainder();
        try std.testing.expect(failing.hit_stop);
        try std.testing.expectEqual(@as(usize, 0), failing.pending.items.len);
        failing.sock = sv[0];
        try std.testing.expect(!failing.emitContentText("after"));
        failing.flushRemainder();
        if (Local.shutdown(sv[0], 1) != 0) return error.ShutdownFailed;
        var buf: [64]u8 = undefined;
        try std.testing.expectEqual(@as(isize, 0), net.recvChunk(sv[1], &buf));
    }
}

test "server emit: streamed thought text holds a character split across tokens until it is whole" {
    if (comptime @import("builtin").os.tag == .windows) return error.SkipZigTest;
    const Local = struct {
        extern "c" fn socketpair(domain: c_int, kind: c_int, protocol: c_int, sv: *[2]c_int) c_int;
        extern "c" fn shutdown(fd: c_int, how: c_int) c_int;
    };
    const head = "data: {\"id\":\"vulkan_tf\",\"object\":\"chat.completion.chunk\",\"model\":\"m\",\"choices\":[{\"index\":0," ++
        "\"delta\":{\"reasoning_content\":\"";
    const tail = "\"},\"finish_reason\":null}]}\n\n";
    const cases = [_]struct { pieces: []const []const u8, want: []const u8 }{
        .{
            .pieces = &.{ "<|message_model|>", "<|content_thinking|>", "a\xF0\x9F", "\x98\x80b\xE4", "<|end_message|>" },
            .want = head ++ "a" ++ tail ++ head ++ "\xF0\x9F\x98\x80b" ++ tail ++ head ++ "\xEF\xBF\xBD" ++ tail,
        },
        .{ .pieces = &.{ "<|content_thinking|>", "\xE2\x82", "\xAC", "\xC3" }, .want = head ++ "\xE2\x82\xAC" ++ tail ++ head ++ "\xEF\xBF\xBD" ++ tail },
    };
    const a = std.testing.allocator;
    for (cases) |c| {
        var sv: [2]c_int = undefined;
        if (Local.socketpair(1, 1, 0, &sv) != 0) return error.SocketPairFailed;
        defer net.closeSock(sv[0]);
        defer net.closeSock(sv[1]);
        var s: Emitter.Context() = .{
            .a = a,
            .sock = sv[0],
            .tok = undefined,
            .model_name = "m",
            .is_chat = true,
            .is_inkling2 = true,
            .stream = true,
            .stops = .{},
        };
        defer s.deinit();
        for (c.pieces) |p| try std.testing.expect(s.onInk2Piece(p));
        s.flushRemainder();
        if (Local.shutdown(sv[0], 1) != 0) return error.ShutdownFailed;
        var wire: std.ArrayList(u8) = .empty;
        defer wire.deinit(a);
        var buf: [2048]u8 = undefined;
        while (true) {
            const n = net.recvChunk(sv[1], &buf);
            if (n < 0) return error.ReceiveFailed;
            if (n == 0) break;
            try wire.appendSlice(a, buf[0..@intCast(n)]);
        }
        try std.testing.expectEqualStrings(c.want, wire.items);
    }
}
