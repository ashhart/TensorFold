//! Text frames against the chunk trees they stand for, for random names, words and deltas of other shapes.
const std = @import("std");
const json = @import("json");
const ids = @import("../ids.zig");
const sse = @import("../sse.zig");
const http = @import("../http_conn.zig");
const openai = @import("../openai.zig");
const ClientOut = @import("../openai_client.zig").ClientOut;
const Capture = @import("../stream_memory_wire_test.zig").Capture;
const frame = @import("frame.zig");
const Allocator = std.mem.Allocator;
const Value = json.Value;

/// Pieces a JSON writer must escape or repair, plain ones, and the mark a frame is cut at.
const pieces = [_][]const u8{ "a", " word", "\"", "\\", "/", "\n", "\r\t", "\x08\x0c", "\x00", "\x1f", "\x7f", "\u{e9}", "\u{20ac}", "\u{2028}", "\u{1f600}", "\xed\xa0\x80", "\xff", "\xe2\x82", "@", "\"@\"", "</script>", "data: x\n\n" };

fn text(a: Allocator, rng: std.Random, most: usize) ![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    for (0..rng.uintLessThan(usize, most + 1)) |_| try out.appendSlice(a, pieces[rng.uintLessThan(usize, pieces.len)]);
    return out.items;
}

fn object(a: Allocator, fields: []const struct { []const u8, []const u8 }) !Value {
    const o = try json.newObject(a);
    for (fields) |f| try o.put(a, f[0], .{ .string = f[1] });
    return .{ .object = o };
}

/// A stream's delta of each shape the routes send, and whether it is words alone.
fn drawn(a: Allocator, rng: std.Random) !struct { delta: Value, words: bool } {
    const words = try text(a, rng, 6);
    return switch (rng.uintLessThan(u8, 6)) {
        0, 1 => .{ .delta = .{ .string = words }, .words = words.len > 0 },
        2 => .{ .delta = try object(a, &.{.{ "reasoning_content", words }}), .words = words.len > 0 },
        3 => .{ .delta = try object(a, &.{.{ "content", words }}), .words = words.len > 0 },
        4 => .{ .delta = try object(a, &.{ .{ "content", words }, .{ "reasoning_content", "r" } }), .words = false },
        else => .{ .delta = try object(a, &.{.{ "role", "assistant" }}), .words = false },
    };
}

const Client = struct {
    got: Capture,
    conn: http.Conn,
    out: ClientOut,
    key: ids.Key,

    fn open(c: *Client, a: Allocator) void {
        c.key = .of(ids.test_key_text);
        c.got = .{ .a = a };
        c.conn = .{ .fd = -1, .peer = "", .buf = &.{}, .gpa = a, .write_hooks = .{ .ctx = &c.got, .write = Capture.write } };
        c.out = .{ .conn = &c.conn, .a = a };
    }
};

fn begin(a: Allocator, c: *Client, chat: bool, id: []const u8, named: []const u8, created: i64) openai.Run {
    const plan: openai.Plan = .{ .input = undefined, .stream = true, .token_stream = false, .separate_usage = false, .policy = undefined, .named = named };
    return .{ .srv = undefined, .a = a, .out = c.out.out(), .is_chat = chat, .plan = plan, .id = id, .created = created, .call_ids = .{ .key = &c.key, .body = .null } };
}

test "Server recovery: a chunk of words alone is sent as the bytes of its tree, and any other chunk is left to it" {
    var prng: std.Random.DefaultPrng = .init(0x55e);
    const rng = prng.random();
    var framed: usize = 0;
    for (0..80) |_| {
        var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const chat = rng.boolean();
        var client: Client = undefined;
        client.open(a);
        const named = if (rng.boolean()) "@" else try text(a, rng, 3); // often the mark a frame is cut at
        var r = begin(a, &client, chat, try text(a, rng, 3), named, rng.intRangeAtMost(i64, 0, 1 << 40));
        for (0..12) |_| {
            const d = try drawn(a, rng);
            client.got.bytes.clearRetainingCapacity();
            const sent = try frame.send(&r, d.delta);
            // a completion's chunk has no place for reasoning
            try std.testing.expectEqual(d.words and (chat or d.delta == .string or d.delta.object.get("content") != null), sent);
            if (!sent) continue;
            framed += 1;
            const got = try a.dupe(u8, client.got.bytes.items);
            client.got.bytes.clearRetainingCapacity();
            try sse.data(&client.conn, a, try r.chunk(d.delta, null));
            try std.testing.expectEqualStrings(client.got.bytes.items, got);
        }
    }
    try std.testing.expect(framed > 300);
}

test "Server recovery: after a stream's first frames, text goes out without a heap call" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var client: Client = undefined;
    client.open(a);
    var counted: std.testing.FailingAllocator = .init(a, .{});
    var r = begin(counted.allocator(), &client, true, "chatcmpl-1", "m", 7);
    const thought = try object(a, &.{.{ "reasoning_content", "so \"this\" word" }});
    try std.testing.expect(try frame.send(&r, thought) and try frame.send(&r, .{ .string = "the longest words of this stream \u{1f600}" }));
    const made = counted.allocations;
    try std.testing.expect(made > 0);
    for (0..500) |i| try std.testing.expect(try frame.send(&r, if (i % 2 == 0) thought else .{ .string = " a \u{20ac} \n word" }));
    try std.testing.expectEqual(made, counted.allocations);
}
