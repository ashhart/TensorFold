//! Schema-typed `<parameter=K>` values: held whole, encoded once at close, sent in pieces, under every byte split.

const std = @import("std");
const types = @import("types.zig");
const events = @import("events.zig");
const parser = @import("parser.zig");
const dialects = @import("dialects.zig");
const t = @import("stream_tool_test.zig");

const testing = std.testing;
const Allocator = std.mem.Allocator;
const Collector = events.Collector;

/// Types `n`, `list`, `q` of `calc` and any `bad`; returns values unchecked, `q` as a JSON string, `bad` as bad UTF-8.
const Fake = struct {
    out: std.ArrayList(u8) = .empty,
    /// The value the last `encode` was given.
    last: std.ArrayList(u8) = .empty,
    key: [16]u8 = undefined,
    key_len: usize = 0,
    encodes: usize = 0,
    fail: enum { none, typed, encode } = .none,

    fn typer(f: *Fake) types.Typer {
        return .{ .ctx = f, .typedFn = typed, .encodeFn = encode };
    }

    fn deinit(f: *Fake) void {
        f.out.deinit(testing.allocator);
        f.last.deinit(testing.allocator);
    }

    fn typed(ctx: *anyopaque, name: []const u8, key: []const u8) Allocator.Error!bool {
        const f: *Fake = @ptrCast(@alignCast(ctx));
        if (f.fail == .typed) return error.OutOfMemory;
        const eql = std.mem.eql;
        const calc = eql(u8, name, "calc") and (eql(u8, key, "n") or eql(u8, key, "list") or eql(u8, key, "q"));
        if (!calc and !eql(u8, key, "bad")) return false;
        @memcpy(f.key[0..key.len], key);
        f.key_len = key.len;
        return true;
    }

    fn encode(ctx: *anyopaque, value: []const u8) Allocator.Error![]const u8 {
        const f: *Fake = @ptrCast(@alignCast(ctx));
        if (f.fail == .encode) return error.OutOfMemory;
        f.encodes += 1;
        f.last.clearRetainingCapacity();
        try f.last.appendSlice(testing.allocator, value);
        f.out.clearRetainingCapacity();
        const key = f.key[0..f.key_len];
        if (std.mem.eql(u8, key, "bad")) return "\"\xed\xa0\x80\"";
        if (!std.mem.eql(u8, key, "q")) {
            try f.out.appendSlice(testing.allocator, value);
            return f.out.items;
        }
        try f.out.append(testing.allocator, '"');
        var buf: [6]u8 = undefined;
        for (value) |b| try f.out.appendSlice(testing.allocator, dialects.escape(b, &buf));
        try f.out.append(testing.allocator, '"');
        return f.out.items;
    }
};

fn sameSegments(a: *const Collector, b: *const Collector) !void {
    try testing.expectEqual(a.segments.items.len, b.segments.items.len);
    for (a.segments.items, b.segments.items) |x, y| {
        try testing.expectEqual(x.kind, y.kind);
        try testing.expectEqual(x.index, y.index);
        try testing.expectEqualStrings(x.bytes.items, y.bytes.items);
    }
}

/// Every ended call's arguments are strict JSON; `std.json` refuses a lone surrogate escape, which RFC 8259 allows.
fn expectEndedJson(c: *const Collector) !void {
    for (c.segments.items, 0..) |s, i| {
        if (s.kind != .tool_call_end) continue;
        const args = c.segments.items[i - 1];
        try testing.expectEqual(events.Kind.tool_call_args_delta, args.kind);
        const swapped = try std.mem.replaceOwned(u8, testing.allocator, args.bytes.items, "\\ud800", "\\u0041");
        defer testing.allocator.free(swapped);
        try testing.expect(try std.json.validate(testing.allocator, swapped));
    }
}

/// Raw events equal for one-byte feeds, every 2-way split and random splits; bytes equal at a 16-byte scratch too.
fn expectTyped(cfg: parser.Config, input: []const u8, want: []const t.Seg) !void {
    var whole = try t.parseChunks(testing.allocator, cfg, input, .{ .fixed = input.len });
    defer whole.deinit();
    try t.expectSegs(&whole, want);
    try expectEndedJson(&whole);
    try testing.expectEqual(@as(usize, 0), whole.bad_utf8_deltas + whole.empty_deltas);
    for (0..input.len + 50) |i| {
        const cut = [1]usize{i};
        const sizes: t.Sizes = if (i <= input.len) .{ .cuts = &cut } else if (i == input.len + 1) .{ .fixed = 1 } else .{ .random = i };
        var other = try t.parseChunks(testing.allocator, cfg, input, sizes);
        defer other.deinit();
        try testing.expect(whole.eql(&other));
    }
    var small = cfg;
    small.scratch_bytes = 16;
    var narrow = try t.parseChunks(testing.allocator, small, input, .{ .fixed = 1 });
    defer narrow.deinit();
    try sameSegments(&whole, &narrow);
    try testing.expect(narrow.largest_delta <= 16);
    try testing.expectEqual(@as(usize, 0), narrow.bad_utf8_deltas + narrow.empty_deltas);
}

const corpus =
    \\<tool_call>
    \\<function=calc>
    \\<parameter=n>
    \\42
    \\</parameter>
    \\<parameter=s>
    \\42
    \\</parameter>
    \\<parameter=list>
    \\[1, "a\"b", {"k": ["é€😀"]}]
    \\</parameter>
    \\</function>
    \\</tool_call>
    \\<tool_call>
    \\<function=other>
    \\<parameter=n>
    \\[1]
    \\</parameter>
    \\</function>
    \\</tool_call>
;

test "typed values are held whole and sent at their close, untyped ones stay strings, under every byte split" {
    var f: Fake = .{};
    defer f.deinit();
    try expectTyped(.{ .typer = f.typer() }, corpus, &.{
        .{ .kind = .tool_call_start, .index = 0, .bytes = "calc" },
        .{ .kind = .tool_call_args_delta, .index = 0, .bytes = "{\"n\":42,\"s\":\"42\",\"list\":[1, \"a\\\"b\", {\"k\": [\"é€😀\"]}]}" },
        .{ .kind = .tool_call_end, .index = 0 },
        .{ .kind = .text_delta, .bytes = "\n" },
        .{ .kind = .tool_call_start, .index = 1, .bytes = "other" },
        .{ .kind = .tool_call_args_delta, .index = 1, .bytes = "{\"n\":\"[1]\"}" },
        .{ .kind = .tool_call_end, .index = 1 },
    });
}

test "without a typer every `<parameter=K>` value stays a JSON string" {
    try t.invariant(.{}, corpus, &.{
        .{ .kind = .tool_call_start, .index = 0, .bytes = "calc" },
        .{ .kind = .tool_call_args_delta, .index = 0, .bytes = "{\"n\":\"42\",\"s\":\"42\",\"list\":\"[1, \\\"a\\\\\\\"b\\\", {\\\"k\\\": [\\\"é€😀\\\"]}]\"}" },
        .{ .kind = .tool_call_end, .index = 0 },
        .{ .kind = .text_delta, .bytes = "\n" },
        .{ .kind = .tool_call_start, .index = 1, .bytes = "other" },
        .{ .kind = .tool_call_args_delta, .index = 1, .bytes = "{\"n\":\"[1]\"}" },
        .{ .kind = .tool_call_end, .index = 1 },
    });
}

test "quoted `<parameter name=..>` values keep their own string attribute and are never typed" {
    var f: Fake = .{};
    defer f.deinit();
    const input = "<function_calls><invoke name=\"calc\"><parameter name=\"n\">42</parameter>" ++
        "<parameter name=\"list\" string=\"false\">[1]</parameter></invoke></function_calls>";
    try t.invariant(.{ .typer = f.typer() }, input, &.{
        .{ .kind = .tool_call_start, .index = 0, .bytes = "calc" },
        .{ .kind = .tool_call_args_delta, .index = 0, .bytes = "{\"n\":\"42\",\"list\":[1]}" },
        .{ .kind = .tool_call_end, .index = 0 },
    });
    try testing.expectEqual(@as(usize, 0), f.encodes);
}

test "empty and blank typed values reach the typer as written, and an empty encoding drops the call" {
    var f: Fake = .{};
    defer f.deinit();
    const empty = "<tool_call><function=calc><parameter=n>\n\n</parameter></function></tool_call>";
    try expectTyped(.{ .typer = f.typer() }, empty, &.{
        .{ .kind = .tool_call_start, .index = 0, .bytes = "calc" },
        .{ .kind = .tool_call_args_delta, .index = 0, .bytes = "{\"n\":" },
        .{ .kind = .truncated, .index = 0, .bytes = "malformed_tool_call" },
    });
    try testing.expectEqualStrings("", f.last.items);
    try expectTyped(.{ .typer = f.typer() }, "<tool_call><function=calc><parameter=q>\n</parameter></function></tool_call>", &.{
        .{ .kind = .tool_call_start, .index = 0, .bytes = "calc" },
        .{ .kind = .tool_call_args_delta, .index = 0, .bytes = "{\"q\":\"\"}" },
        .{ .kind = .tool_call_end, .index = 0 },
    });
    try testing.expectEqualStrings("", f.last.items);
    try expectTyped(.{ .typer = f.typer() }, "<tool_call><function=calc><parameter=q>\n  \t\n</parameter></function></tool_call>", &.{
        .{ .kind = .tool_call_start, .index = 0, .bytes = "calc" },
        .{ .kind = .tool_call_args_delta, .index = 0, .bytes = "{\"q\":\"  \\t\"}" },
        .{ .kind = .tool_call_end, .index = 0 },
    });
    try testing.expectEqualStrings("  \t", f.last.items);
}

test "typer output that is not exactly one JSON value drops the call before any of its value is sent" {
    var f: Fake = .{};
    defer f.deinit();
    const wrong = [_][]const u8{ "  \t", "NaN", "Infinity", "[1,", "1 2", "{\"a\":1}}", "[1]x", "01", "-", "1.", "\"a", "\"\\x\"", "{\"a\" 1}", "[1,]" };
    for (wrong) |value| {
        const input = try std.mem.concat(testing.allocator, u8, &.{ "<tool_call><function=calc><parameter=list>", value, "</parameter></function></tool_call>" });
        defer testing.allocator.free(input);
        try expectTyped(.{ .typer = f.typer() }, input, &.{
            .{ .kind = .tool_call_start, .index = 0, .bytes = "calc" },
            .{ .kind = .tool_call_args_delta, .index = 0, .bytes = "{\"list\":" },
            .{ .kind = .truncated, .index = 0, .bytes = "malformed_tool_call" },
        });
        try testing.expectEqualStrings(value, f.last.items);
    }
}

test "typer output keeps lone surrogate escapes, any depth and long numbers" {
    var f: Fake = .{};
    defer f.deinit();
    var value: std.ArrayList(u8) = .empty;
    defer value.deinit(testing.allocator);
    for (0..200) |_| try value.append(testing.allocator, '[');
    try value.appendSlice(testing.allocator, " \"\\ud800 \\uD83D\\ude00 é\\/\" , {\"k\" : -12345678901234567890123456789012345678901234567890.5e-400,");
    try value.appendSlice(testing.allocator, " \"t\":[true,false,null,0,-0.0,1E+2,{}, []]}\t");
    for (0..200) |_| try value.append(testing.allocator, ']');
    const input = try std.mem.concat(testing.allocator, u8, &.{ "<tool_call><function=calc><parameter=list>", value.items, "</parameter></function></tool_call>" });
    defer testing.allocator.free(input);
    const args = try std.mem.concat(testing.allocator, u8, &.{ "{\"list\":", value.items, "}" });
    defer testing.allocator.free(args);
    try expectTyped(.{ .typer = f.typer() }, input, &.{
        .{ .kind = .tool_call_start, .index = 0, .bytes = "calc" },
        .{ .kind = .tool_call_args_delta, .index = 0, .bytes = args },
        .{ .kind = .tool_call_end, .index = 0 },
    });
}

test "typer output that is empty or not valid UTF-8 drops the call before any of it is sent" {
    var f: Fake = .{};
    defer f.deinit();
    const input = "<tool_call><function=calc><parameter=n>1</parameter><parameter=bad>[\"\\ud800\"]</parameter></function></tool_call>";
    try expectTyped(.{ .typer = f.typer() }, input, &.{
        .{ .kind = .tool_call_start, .index = 0, .bytes = "calc" },
        .{ .kind = .tool_call_args_delta, .index = 0, .bytes = "{\"n\":1,\"bad\":" },
        .{ .kind = .truncated, .index = 0, .bytes = "malformed_tool_call" },
    });
}

test "a long typed value goes out in scratch-sized pieces cut between codepoints" {
    var f: Fake = .{};
    defer f.deinit();
    var input: std.ArrayList(u8) = .empty;
    defer input.deinit(testing.allocator);
    try input.appendSlice(testing.allocator, "<tool_call><function=calc><parameter=list>[\"");
    for (0..2048) |i| try input.appendSlice(testing.allocator, if (i % 7 == 0) "€" else "ab");
    try input.appendSlice(testing.allocator, "\"]</parameter></function></tool_call>");
    for ([_]usize{ 16, 17, 18, 1024 }) |scratch| {
        var c = try t.parseChunks(testing.allocator, .{ .typer = f.typer(), .scratch_bytes = scratch }, input.items, .{ .fixed = 1 });
        defer c.deinit();
        try testing.expectEqual(@as(usize, 0), c.bad_utf8_deltas + c.empty_deltas);
        try testing.expect(c.largest_delta <= scratch);
        try expectEndedJson(&c);
        const value = input.items[42 .. input.items.len - 35];
        try testing.expectEqual(@as(usize, 9 + value.len), c.segments.items[1].bytes.items.len);
        // the key and punctuation go out per codepoint; the value only in pieces of nearly `scratch` bytes
        try testing.expect(c.raw.items.len < 16 + (value.len / (scratch - 3)) + 1);
    }
}

test "a typed value that outgrows the argument limit when encoded sends none of itself" {
    var f: Fake = .{};
    defer f.deinit();
    const quotes = "\"\"\"\"\"\"\"\"\"\"\"\"\"\"\"\"\"\"\"\"";
    const input = "<tool_call><function=calc><parameter=q>" ++ quotes ++ "</parameter></function></tool_call>";
    try expectTyped(.{ .typer = f.typer(), .max_argument_bytes = 40 }, input, &.{
        .{ .kind = .tool_call_start, .index = 0, .bytes = "calc" },
        .{ .kind = .tool_call_args_delta, .index = 0, .bytes = "{\"q\":" },
        .{ .kind = .truncated, .index = 0, .bytes = "argument_limit" },
    });
    try expectTyped(.{ .typer = f.typer(), .max_argument_bytes = 48 }, input, &.{
        .{ .kind = .tool_call_start, .index = 0, .bytes = "calc" },
        .{ .kind = .tool_call_args_delta, .index = 0, .bytes = "{\"q\":\"\\\"\\\"\\\"\\\"\\\"\\\"\\\"\\\"\\\"\\\"\\\"\\\"\\\"\\\"\\\"\\\"\\\"\\\"\\\"\\\"\"}" },
        .{ .kind = .tool_call_end, .index = 0 },
    });
}

test "a held typed value counts toward the argument limit and is never encoded past it" {
    var f: Fake = .{};
    defer f.deinit();
    const input = "<tool_call><function=calc><parameter=n>[1,2,3,4,5,6,7,8,9]</parameter></function></tool_call>";
    try expectTyped(.{ .typer = f.typer(), .max_argument_bytes = 16 }, input, &.{
        .{ .kind = .tool_call_start, .index = 0, .bytes = "calc" },
        .{ .kind = .tool_call_args_delta, .index = 0, .bytes = "{\"n\":" },
        .{ .kind = .truncated, .index = 0, .bytes = "argument_limit" },
    });
    try testing.expectEqual(@as(usize, 0), f.encodes);
}

test "a typed value cut by a stop or the end of the stream is never encoded" {
    var f: Fake = .{};
    defer f.deinit();
    try expectTyped(.{ .typer = f.typer() }, "<tool_call><function=calc><parameter=n>[1, 2", &.{
        .{ .kind = .tool_call_start, .index = 0, .bytes = "calc" },
        .{ .kind = .tool_call_args_delta, .index = 0, .bytes = "{\"n\":" },
        .{ .kind = .truncated, .index = 0, .bytes = "unclosed_tool_call" },
    });
    try expectTyped(.{ .typer = f.typer(), .stop_sequences = &.{"STOP"} }, "<tool_call><function=calc><parameter=n>[1, STOP 2]</parameter>", &.{
        .{ .kind = .tool_call_start, .index = 0, .bytes = "calc" },
        .{ .kind = .tool_call_args_delta, .index = 0, .bytes = "{\"n\":" },
        .{ .kind = .truncated, .index = 0, .bytes = "unclosed_tool_call" },
        .{ .kind = .stop_matched, .index = 0 },
    });
    try testing.expectEqual(@as(usize, 0), f.encodes);
}

test "allocation failures in the typer and in the held value return OutOfMemory and leak nothing" {
    var f: Fake = .{};
    defer f.deinit();
    const input = "<tool_call><function=calc><parameter=list>[1, 2, 3, 4, 5, 6, 7, 8]</parameter></function></tool_call>";
    for ([_]@TypeOf(f.fail){ .typed, .encode }) |mode| {
        f.fail = mode;
        try testing.expectError(error.OutOfMemory, t.parseChunks(testing.allocator, .{ .typer = f.typer() }, input, .{ .fixed = 1 }));
    }
    f.fail = .none;
    var reference = try t.parseChunks(testing.allocator, .{ .typer = f.typer() }, input, .{ .fixed = 1 });
    defer reference.deinit();
    var failures: usize = 0;
    var index: usize = 0;
    while (true) : (index += 1) {
        var fa = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = index, .resize_fail_index = 0 });
        if (t.parseChunks(fa.allocator(), .{ .typer = f.typer() }, input, .{ .fixed = 1 })) |done| {
            var c = done;
            defer c.deinit();
            try testing.expect(c.eql(&reference));
            break;
        } else |err| {
            try testing.expectEqual(error.OutOfMemory, err);
            failures += 1;
        }
    }
    try testing.expect(failures > 0);
}
