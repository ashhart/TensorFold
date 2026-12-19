//! Split-invariance, UTF-8 and earliest-boundary tests for the streaming tool-call parser.

const std = @import("std");
const events = @import("events.zig");
const parser = @import("parser.zig");
const boundary = @import("boundary.zig");

const testing = std.testing;
const Allocator = std.mem.Allocator;
const Collector = events.Collector;
const Config = parser.Config;
const no = events.no_index;

pub const Error = parser.InitError || events.Sink.Error;

pub const Sizes = union(enum) { fixed: usize, cuts: []const usize, random: u64 };

pub const Seg = struct { kind: events.Kind, index: u32 = no, bytes: []const u8 = "" };

/// Parse `input` fed in the given pieces, then finish; the caller owns the transcript.
pub fn parseChunks(gpa: Allocator, cfg: Config, input: []const u8, sizes: Sizes) Error!Collector {
    var c = Collector.init(gpa);
    c.raw_events = true;
    errdefer c.deinit();
    var p = try parser.StreamParser.init(gpa, cfg);
    defer p.deinit();
    var prng = std.Random.DefaultPrng.init(switch (sizes) {
        .random => |seed| seed,
        else => 0,
    });
    var pos: usize = 0;
    var cut: usize = 0;
    while (pos < input.len) {
        const next = switch (sizes) {
            .fixed => |n| @min(input.len, pos + n),
            .cuts => |cs| if (cut < cs.len) cs[cut] else input.len,
            .random => @min(input.len, pos + prng.random().intRangeAtMost(usize, 1, 23)),
        };
        cut += 1;
        try p.feed(input[pos..next], c.sink());
        pos = next;
    }
    try p.finish(c.sink());
    return c;
}

fn checkClean(c: *const Collector, input: []const u8) !void {
    try testing.expectEqual(@as(usize, 0), c.empty_deltas);
    _ = input;
    try testing.expectEqual(@as(usize, 0), c.bad_utf8_deltas);
}

fn same(whole: *const Collector, other_: Error!Collector, input: []const u8) !void {
    var other = try other_;
    defer other.deinit();
    try checkClean(&other, input);
    if (whole.eql(&other)) return;
    std.debug.print("split mismatch; whole:\n", .{});
    whole.dump();
    std.debug.print("split:\n", .{});
    other.dump();
    return error.SplitMismatch;
}

/// Whole-buffer parse, checked equal to 1-byte, every 2-way split, every 3-way split of short input, and random.
pub fn expectInvariant(gpa: Allocator, cfg: Config, input: []const u8) !Collector {
    var whole = try parseChunks(gpa, cfg, input, .{ .fixed = @max(input.len, 1) });
    errdefer whole.deinit();
    try checkClean(&whole, input);
    try same(&whole, parseChunks(gpa, cfg, input, .{ .fixed = 1 }), input);
    var small = cfg;
    small.scratch_bytes = 16;
    try same(&whole, parseChunks(gpa, small, input, .{ .fixed = 1 }), input);
    try same(&whole, parseChunks(gpa, small, input, .{ .fixed = input.len }), input);
    for (0..input.len + 1) |i| try same(&whole, parseChunks(gpa, cfg, input, .{ .cuts = &.{i} }), input);
    if (input.len <= 96) {
        for (0..input.len + 1) |i| for (i..input.len + 1) |j| {
            try same(&whole, parseChunks(gpa, cfg, input, .{ .cuts = &.{ i, j } }), input);
        };
    }
    for (0..48) |seed| try same(&whole, parseChunks(gpa, cfg, input, .{ .random = seed }), input);
    return whole;
}

pub fn expectSegs(c: *const Collector, want: []const Seg) !void {
    errdefer c.dump();
    try testing.expectEqual(want.len, c.segments.items.len);
    for (want, c.segments.items) |w, got| {
        try testing.expectEqual(w.kind, got.kind);
        try testing.expectEqual(w.index, got.index);
        try testing.expectEqualStrings(w.bytes, got.bytes.items);
    }
}

/// Every call that ended carries arguments that parse as JSON.
pub fn expectEndedArgsAreJson(c: *const Collector) !void {
    for (c.segments.items, 0..) |s, i| {
        if (s.kind != .tool_call_end) continue;
        const args = c.segments.items[i - 1];
        try testing.expectEqual(events.Kind.tool_call_args_delta, args.kind);
        try testing.expect(try std.json.validate(testing.allocator, args.bytes.items));
    }
}

pub fn invariant(cfg: Config, input: []const u8, want: []const Seg) !void {
    var c = try expectInvariant(testing.allocator, cfg, input);
    defer c.deinit();
    try expectSegs(&c, want);
    try expectEndedArgsAreJson(&c);
}

pub const corpus_a =
    \\<think>Plan: look up "x" then edit; a literal <tool_call> here is only thought.</think>Sure, checking now.
    \\<tool_call>
    \\{"name": "search", "arguments": {"q": "say \"hi\" </tool_call> <think> {",
    \\ "opts": {"n": [1, -2.5e3, 0], "ok": true, "none": null, "u": "\u00e9\\"}}}
    \\</tool_call>
    \\<tool_call>{"name":"ping"}</tool_call> Between calls.
    \\<function_calls>
    \\<invoke name="get_weather">
    \\<parameter name="city">Paris "15e" \ ok</parameter>
    \\<parameter name="days" string="false">[1, 2]</parameter>
    \\</invoke>
    \\</function_calls>
    \\<tool_call>
    \\<function=edit_file>
    \\<parameter=path>
    \\src/a.zig
    \\</parameter>
    \\<parameter=body>
    \\line1
    \\"q" </function> <tool_call>
    \\</parameter>
    \\</function>
    \\</tool_call>
    \\Done.
;

const a_args0 =
    \\{"q": "say \"hi\" </tool_call> <think> {",
    \\ "opts": {"n": [1, -2.5e3, 0], "ok": true, "none": null, "u": "\u00e9\\"}}
;

pub const corpus_a_segs = [_]Seg{
    .{ .kind = .thinking_delta, .bytes =
    \\Plan: look up "x" then edit; a literal <tool_call> here is only thought.
    },
    .{ .kind = .text_delta, .bytes = "Sure, checking now.\n" },
    .{ .kind = .tool_call_start, .index = 0, .bytes = "search" },
    .{ .kind = .tool_call_args_delta, .index = 0, .bytes = a_args0 },
    .{ .kind = .tool_call_end, .index = 0 },
    .{ .kind = .text_delta, .bytes = "\n" },
    .{ .kind = .tool_call_start, .index = 1, .bytes = "ping" },
    .{ .kind = .tool_call_args_delta, .index = 1, .bytes = "{}" },
    .{ .kind = .tool_call_end, .index = 1 },
    .{ .kind = .text_delta, .bytes = " Between calls.\n" },
    .{ .kind = .tool_call_start, .index = 2, .bytes = "get_weather" },
    .{ .kind = .tool_call_args_delta, .index = 2, .bytes =
    \\{"city":"Paris \"15e\" \\ ok","days":[1, 2]}
    },
    .{ .kind = .tool_call_end, .index = 2 },
    .{ .kind = .text_delta, .bytes = "\n" },
    .{ .kind = .tool_call_start, .index = 3, .bytes = "edit_file" },
    .{ .kind = .tool_call_args_delta, .index = 3, .bytes =
    \\{"path":"src/a.zig","body":"line1\n\"q\" </function> <tool_call>"}
    },
    .{ .kind = .tool_call_end, .index = 3 },
    .{ .kind = .text_delta, .bytes = "\nDone." },
};

test "(a) thinking, prose and four tool calls in three dialects parse the same under every byte split" {
    try invariant(.{}, corpus_a, &corpus_a_segs);
}

test "(a) stop sequences that never occur leave the corpus unchanged" {
    try invariant(.{ .stop_sequences = &.{ "<<END>>", "\n\nUser:" } }, corpus_a, &corpus_a_segs);
}

const b_thinking = "\u{601D}\u{8003} \u{FC}n\u{EF}c\u{F6}d\u{E9} \u{1F600}";
const b_text = "\u{7B54}\u{6848}\u{FF1A}\u{1F600}\u{E9}\n";
const b_args0 = "{\"path\":\"fixture/\u{FC}\u{1F600}.txt\",\"n\":{\"k\": \"\u{20AC}\"}}";

const corpus_b =
    "<think>" ++ b_thinking ++ "</think>" ++ b_text ++
    "<\u{FF5C}DSML\u{FF5C}function_calls>\n" ++
    "<\u{FF5C}DSML\u{FF5C}invoke name=\"\u{8BFB}\u{53D6}\u{6587}\u{4EF6}\">\n" ++
    "<\u{FF5C}DSML\u{FF5C}parameter name=\"path\" string=\"true\">fixture/\u{FC}\u{1F600}.txt" ++
    "</\u{FF5C}DSML\u{FF5C}parameter>\n" ++
    "<\u{FF5C}DSML\u{FF5C}parameter name=\"n\" string=\"false\">{\"k\": \"\u{20AC}\"}" ++
    "</\u{FF5C}DSML\u{FF5C}parameter>\n" ++
    "</\u{FF5C}DSML\u{FF5C}invoke>\n" ++
    "</\u{FF5C}DSML\u{FF5C}function_calls>\n" ++
    "<tool_call>{\"name\": \"\u{8BF4}\", \"arguments\": {\"t\": \"\u{1D11E} ok\"}}</tool_call>";

test "(b) 2, 3 and 4-byte codepoints split at every boundary never reach a delta half-written" {
    try invariant(.{}, corpus_b, &.{
        .{ .kind = .thinking_delta, .bytes = b_thinking },
        .{ .kind = .text_delta, .bytes = b_text },
        .{ .kind = .tool_call_start, .index = 0, .bytes = "\u{8BFB}\u{53D6}\u{6587}\u{4EF6}" },
        .{ .kind = .tool_call_args_delta, .index = 0, .bytes = b_args0 },
        .{ .kind = .tool_call_end, .index = 0 },
        .{ .kind = .text_delta, .bytes = "\n" },
        .{ .kind = .tool_call_start, .index = 1, .bytes = "\u{8BF4}" },
        .{ .kind = .tool_call_args_delta, .index = 1, .bytes = "{\"t\": \"\u{1D11E} ok\"}" },
        .{ .kind = .tool_call_end, .index = 1 },
    });
}

test "(b) a codepoint fed one byte at a time is held until complete and sent as one delta" {
    const gpa = testing.allocator;
    var c = Collector.init(gpa);
    defer c.deinit();
    var p = try parser.StreamParser.init(gpa, .{});
    defer p.deinit();
    const clef = "\u{1D11E}";
    for (clef[0..3]) |b| try p.feed(&.{b}, c.sink());
    try testing.expectEqual(@as(usize, 0), c.events);
    try p.feed(clef[3..], c.sink());
    try testing.expectEqual(@as(usize, 1), c.events);
    try p.feed("\xe2\x82", c.sink());
    try p.finish(c.sink());
    try testing.expectEqual(@as(usize, 2), c.events);
    try testing.expectEqualStrings(clef, c.segments.items[0].bytes.items);
    try testing.expectEqualStrings("malformed_utf8", c.segments.items[1].bytes.items);
}

test "(b) a full scratch never ends a delta inside a codepoint" {
    const unit = "\u{E9}\u{20AC}\u{1F600}";
    const input = comptime blk: {
        var s: []const u8 = "";
        for (0..12) |_| s = s ++ unit;
        break :blk s;
    };
    var c = try parseChunks(testing.allocator, .{ .scratch_bytes = 16 }, input, .{ .fixed = input.len });
    defer c.deinit();
    try testing.expectEqual(@as(usize, 0), c.bad_utf8_deltas);
    try testing.expect(c.events > 6);
    try expectSegs(&c, &.{.{ .kind = .text_delta, .bytes = input }});
}

test "(c) a stop sequence sharing an opener's start wins once it completes first" {
    try invariant(.{ .stop_sequences = &.{"<tool"} }, "hi <tool_call>{\"name\":\"x\"}</tool_call>", &.{
        .{ .kind = .text_delta, .bytes = "hi " },
        .{ .kind = .stop_matched, .index = 0 },
    });
}

test "(c) an opener that starts earlier beats a stop that would complete later" {
    try invariant(.{ .stop_sequences = &.{"ol_call>x"} }, "<tool_call>x", &.{
        .{ .kind = .text_delta, .bytes = "<tool_call>x" },
    });
    try invariant(.{ .stop_sequences = &.{"k>b"} }, "a<think>b</think>", &.{
        .{ .kind = .text_delta, .bytes = "a" },
        .{ .kind = .thinking_delta, .bytes = "b" },
    });
}

test "(c) a live longer candidate blocks a later complete stop until it dies" {
    try invariant(.{ .stop_sequences = &.{"_call"} }, "<tool_calls are fun", &.{
        .{ .kind = .text_delta, .bytes = "<tool" },
        .{ .kind = .stop_matched, .index = 0 },
    });
    try invariant(.{ .stop_sequences = &.{"_call"} }, "<tool_call>{\"name\":\"f\"}</tool_call>", &.{
        .{ .kind = .tool_call_start, .index = 0, .bytes = "f" },
        .{ .kind = .tool_call_args_delta, .index = 0, .bytes = "{}" },
        .{ .kind = .tool_call_end, .index = 0 },
    });
}

test "(c) overlapping stops resolve by earliest start, then first completion" {
    try invariant(.{ .stop_sequences = &.{ "abc", "ab" } }, "xabcd", &.{
        .{ .kind = .text_delta, .bytes = "x" },
        .{ .kind = .stop_matched, .index = 1 },
    });
    try invariant(.{ .stop_sequences = &.{ "abc", "b" } }, "abc", &.{.{ .kind = .stop_matched, .index = 0 }});
    try invariant(.{ .stop_sequences = &.{ "abc", "b" } }, "abx", &.{
        .{ .kind = .text_delta, .bytes = "a" },
        .{ .kind = .stop_matched, .index = 1 },
    });
}

test "(c) a dead tag prefix is released byte by byte and a new tag can start inside it" {
    try invariant(.{}, "<tool_ca<tool_call>{\"name\":\"f\"}</tool_call>", &.{
        .{ .kind = .text_delta, .bytes = "<tool_ca" },
        .{ .kind = .tool_call_start, .index = 0, .bytes = "f" },
        .{ .kind = .tool_call_args_delta, .index = 0, .bytes = "{}" },
        .{ .kind = .tool_call_end, .index = 0 },
    });
    try invariant(.{}, "<functio<function_calls><invoke name=\"a\"></invoke></function_calls>", &.{
        .{ .kind = .text_delta, .bytes = "<functio" },
        .{ .kind = .tool_call_start, .index = 0, .bytes = "a" },
        .{ .kind = .tool_call_args_delta, .index = 0, .bytes = "{}" },
        .{ .kind = .tool_call_end, .index = 0 },
    });
}

test "(c) stops stay active inside thinking and inside JSON argument strings" {
    try invariant(.{ .stop_sequences = &.{"</th"} }, "<think>abc</think>rest", &.{
        .{ .kind = .thinking_delta, .bytes = "abc" },
        .{ .kind = .truncated, .bytes = "unclosed_thinking" },
        .{ .kind = .stop_matched, .index = 0 },
    });
    const call = "<tool_call>{\"name\":\"f\",\"arguments\":{\"a\":\"xSTOPy\"}}</tool_call>";
    try invariant(.{ .stop_sequences = &.{"STOP"} }, call, &.{
        .{ .kind = .tool_call_start, .index = 0, .bytes = "f" },
        .{ .kind = .tool_call_args_delta, .index = 0, .bytes = "{\"a\":\"x" },
        .{ .kind = .truncated, .index = 0, .bytes = "unclosed_tool_call" },
        .{ .kind = .stop_matched, .index = 0 },
    });
}

test "thinking can start open, can be turned off, and output after a stop is ignored" {
    try invariant(.{ .starts_in_thinking = true }, "why</think>so", &.{
        .{ .kind = .thinking_delta, .bytes = "why" },
        .{ .kind = .text_delta, .bytes = "so" },
    });
    const off = "<think>x</think>";
    try invariant(.{ .think = false }, off, &.{.{ .kind = .text_delta, .bytes = off }});
    const gpa = testing.allocator;
    var c = Collector.init(gpa);
    defer c.deinit();
    var p = try parser.StreamParser.init(gpa, .{ .stop_sequences = &.{"END"} });
    defer p.deinit();
    try p.feed("aEND", c.sink());
    try p.feed("<tool_call>{\"name\":\"f\"}</tool_call>", c.sink());
    try p.finish(c.sink());
    try p.finish(c.sink());
    try expectSegs(&c, &.{ .{ .kind = .text_delta, .bytes = "a" }, .{ .kind = .stop_matched, .index = 0 } });
}

test "init refuses stop sequences and limits the hold cannot honour" {
    const gpa = std.testing.allocator;
    try std.testing.expectError(error.EmptyStop, parser.StreamParser.init(gpa, .{ .stop_sequences = &.{""} }));
    const long: [boundary.max_pattern + 1]u8 = @splat('x');
    const too_long: parser.Config = .{ .stop_sequences = &.{&long} };
    try std.testing.expectError(error.StopTooLong, parser.StreamParser.init(gpa, too_long));
    const many: [parser.max_stops + 1][]const u8 = @splat("s");
    try std.testing.expectError(error.TooManyStops, parser.StreamParser.init(gpa, .{ .stop_sequences = &many }));
    try std.testing.expectError(error.ScratchTooSmall, parser.StreamParser.init(gpa, .{ .scratch_bytes = 8 }));
    try std.testing.expectError(error.HeaderTooSmall, parser.StreamParser.init(gpa, .{ .max_header_bytes = 32 }));
    try std.testing.expectError(error.NameLimitInvalid, parser.StreamParser.init(gpa, .{ .max_name_bytes = 0 }));
    var p = try parser.StreamParser.init(gpa, .{ .stop_sequences = &.{ "a", "bc" } });
    p.deinit();
}
