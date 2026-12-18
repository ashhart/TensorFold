//! Stream-parallel token emitter: per-token SSE events or collected texts, one entry per stream.
const appendJsonEscaped = @import("server_request.zig").appendJsonEscaped;
const std = @import("std");

/// Length of the unfinished UTF-8 sequence ending `text` that a later token may complete, else 0.
pub fn openUtf8Tail(text: []const u8) usize {
    var back: usize = 1;
    while (back <= @min(text.len, 3)) : (back += 1) {
        const b = text[text.len - back];
        if (b & 0xC0 == 0x80) continue;
        const need = std.unicode.utf8ByteSequenceLength(b) catch return 0;
        return if (need > back) back else 0;
    }
    return 0;
}

pub fn WaveEmit(comptime Tok: type, comptime Socket: type, comptime sendAll: fn (Socket, []const u8) bool) type {
    return struct {
        a: std.mem.Allocator,
        sock: Socket,
        tok: *Tok,
        stream: bool,
        texts: []std.ArrayList(u8),
        counts: []usize,
        /// Streamed only: per stream, the start of a character whose remaining bytes a later token carries.
        held: []std.ArrayList(u8),
        dead: bool = false,

        pub fn init(a: std.mem.Allocator, sock: Socket, tok: *Tok, stream: bool, n: usize) !@This() {
            const texts = try a.alloc(std.ArrayList(u8), n);
            errdefer a.free(texts);
            @memset(texts, .empty);
            const held = try a.alloc(std.ArrayList(u8), n);
            errdefer a.free(held);
            @memset(held, .empty);
            const counts = try a.alloc(usize, n);
            @memset(counts, 0);
            return .{ .a = a, .sock = sock, .tok = tok, .stream = stream, .texts = texts, .counts = counts, .held = held };
        }

        pub fn deinit(w: *@This()) void {
            for (w.texts) |*t| t.deinit(w.a);
            for (w.held) |*h| h.deinit(w.a);
            w.a.free(w.texts);
            w.a.free(w.held);
            w.a.free(w.counts);
        }

        pub fn onWaveTok(raw: ?*anyopaque, sid: usize, tok_id: u32) bool {
            const w: *@This() = @ptrCast(@alignCast(raw.?));
            if (w.dead) return false;
            return w.push(sid, tok_id, w.tok.decodeToken(tok_id));
        }

        pub fn push(w: *@This(), sid: usize, tok_id: u32, piece: []const u8) bool {
            w.counts[sid] += 1;
            if (!w.stream) {
                w.texts[sid].appendSlice(w.a, piece) catch return false;
                return true;
            }
            const held = &w.held[sid];
            held.appendSlice(w.a, piece) catch return false;
            const whole = held.items.len - openUtf8Tail(held.items);
            var hdr: [96]u8 = undefined;
            const hs = std.fmt.bufPrint(&hdr, "data: {{\"stream\":{d},\"token_id\":{d},\"text\":\"", .{ sid, tok_id }) catch return false;
            const ok = w.send(hs, held.items[0..whole]);
            const rest = held.items.len - whole;
            std.mem.copyForwards(u8, held.items[0..rest], held.items[whole..]);
            held.shrinkRetainingCapacity(rest);
            return ok;
        }

        /// Sends each stream's never-finished character, which the JSON escape turns into U+FFFD.
        pub fn finish(w: *@This()) void {
            for (w.held, 0..) |*held, sid| {
                if (w.dead) return;
                if (held.items.len == 0) continue;
                var hdr: [64]u8 = undefined;
                const hs = std.fmt.bufPrint(&hdr, "data: {{\"stream\":{d},\"text\":\"", .{sid}) catch return;
                _ = w.send(hs, held.items);
                held.clearRetainingCapacity();
            }
        }

        fn send(w: *@This(), hdr: []const u8, text: []const u8) bool {
            var buf: std.ArrayList(u8) = .empty;
            defer buf.deinit(w.a);
            buf.appendSlice(w.a, hdr) catch return false;
            appendJsonEscaped(w.a, &buf, text) catch return false;
            buf.appendSlice(w.a, "\"}\n\n") catch return false;
            if (!sendAll(w.sock, buf.items)) {
                w.dead = true;
                return false;
            }
            return true;
        }
    };
}

const TestTok = struct {
    pieces: []const []const u8,

    fn decodeToken(t: *const TestTok, id: u32) []const u8 {
        return t.pieces[id];
    }
};

var test_wire: std.ArrayList(u8) = .empty;

fn testSend(_: u8, data: []const u8) bool {
    test_wire.appendSlice(std.testing.allocator, data) catch return false;
    return true;
}

const TestEmit = WaveEmit(TestTok, u8, testSend);

// U+1F600 as byte-level BPE splits it (F0 9F | 98 | 80); U+00E9 is cut after its lead byte C3.
var test_tok: TestTok = .{ .pieces = &.{ "x\xF0\x9F", "\x98", "\x80y", "\xC3", "ok" } };

test "stream-parallel: a UTF-8 character split across tokens streams whole, one event per token" {
    const a = std.testing.allocator;
    defer test_wire.clearAndFree(a);
    var w = try TestEmit.init(a, 0, &test_tok, true, 2);
    defer w.deinit();
    for ([_][2]u32{ .{ 0, 0 }, .{ 1, 4 }, .{ 0, 1 }, .{ 1, 3 }, .{ 0, 2 } }) |st| {
        try std.testing.expect(TestEmit.onWaveTok(&w, st[0], st[1]));
    }
    w.finish();
    const want = "data: {\"stream\":0,\"token_id\":0,\"text\":\"x\"}\n\n" ++
        "data: {\"stream\":1,\"token_id\":4,\"text\":\"ok\"}\n\n" ++
        "data: {\"stream\":0,\"token_id\":1,\"text\":\"\"}\n\n" ++
        "data: {\"stream\":1,\"token_id\":3,\"text\":\"\"}\n\n" ++
        "data: {\"stream\":0,\"token_id\":2,\"text\":\"\xF0\x9F\x98\x80y\"}\n\n" ++
        "data: {\"stream\":1,\"text\":\"\xEF\xBF\xBD\"}\n\n";
    try std.testing.expectEqualStrings(want, test_wire.items);
    try std.testing.expectEqualSlices(usize, &.{ 3, 2 }, w.counts);
    var events = std.mem.splitSequence(u8, test_wire.items, "\n\n");
    while (events.next()) |ev| {
        if (ev.len == 0) continue;
        const parsed = try std.json.parseFromSlice(std.json.Value, a, ev["data: ".len..], .{});
        parsed.deinit();
    }
}

test "stream-parallel: whole-character tokens and collected texts are unchanged" {
    const a = std.testing.allocator;
    defer test_wire.clearAndFree(a);
    var w = try TestEmit.init(a, 0, &test_tok, true, 1);
    defer w.deinit();
    try std.testing.expect(w.push(0, 7, "caf\xC3\xA9 \"q\""));
    w.finish();
    try std.testing.expectEqualStrings("data: {\"stream\":0,\"token_id\":7,\"text\":\"caf\xC3\xA9 \\\"q\\\"\"}\n\n", test_wire.items);
    var c = try TestEmit.init(a, 0, &test_tok, false, 1);
    defer c.deinit();
    for ([_]u32{ 0, 1, 2, 3 }) |id| try std.testing.expect(TestEmit.onWaveTok(&c, 0, id));
    c.finish();
    try std.testing.expectEqualStrings("x\xF0\x9F\x98\x80y\xC3", c.texts[0].items);
    try std.testing.expectEqual(@as(usize, 4), c.counts[0]);
}
