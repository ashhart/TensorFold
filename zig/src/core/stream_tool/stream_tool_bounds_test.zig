//! Malformed-header, bounded-memory, linear-time and allocation-failure tests for the streaming parser.

const std = @import("std");
const events = @import("events.zig");
const parser = @import("parser.zig");
const json_value = @import("json_value.zig");
const t = @import("stream_tool_test.zig");

const testing = std.testing;
const Collector = events.Collector;
const no = events.no_index;

fn expectNoStart(cfg: parser.Config, input: []const u8, want: []const t.Seg) !void {
    var c = try t.expectInvariant(testing.allocator, cfg, input);
    defer c.deinit();
    try t.expectSegs(&c, want);
    try testing.expectEqual(@as(usize, 0), c.count(.tool_call_start));
}

test "(d) partial tool headers at end of stream are reported cut and never become calls" {
    const partial = [_]t.Seg{.{ .kind = .truncated, .bytes = "partial_tool_header" }};
    for ([_][]const u8{
        "<tool_call>",
        "<tool_call>\n{\"name\": \"get_wea",
        "<tool_call>{\"name\":\"x\",\"argum",
        "<tool_call>{\"name\":\"x\",\"arguments\":  ",
        "<function_calls><invoke name=\"abc",
        "<function_calls><invoke name=\"abc\" id=\"7",
        "<tool_call>\n<function=edit",
    }) |input| try expectNoStart(.{}, input, &partial);
}

test "(d) headers that are not tool calls fall back to the literal text" {
    for ([_][]const u8{
        "say <tool_ca",
        "<tool_call>hello",
        "<tool_call>{\"nme\":\"x\"}</tool_call>!",
        "<tool_call>{\"name\":\"\"}</tool_call>",
        "<tool_call>{\"name\":\"a b\"}</tool_call>",
        "<tool_call>{\"name\":\"f\",\"args\":{}}</tool_call>",
        "<tool_call>{\"name\":\"f\"</tool_call> tail",
        "<function_calls><invoke name=\"x<y\"></invoke></function_calls>",
        "<function_calls>\nplain words",
    }) |input| try expectNoStart(.{}, input, &.{.{ .kind = .text_delta, .bytes = input }});
    try expectNoStart(.{}, "<tool_call>junk<think>x", &.{
        .{ .kind = .text_delta, .bytes = "<tool_call>junk" },
        .{ .kind = .thinking_delta, .bytes = "x" },
        .{ .kind = .truncated, .bytes = "unclosed_thinking" },
    });
}

test "(d) committed calls that break or stop early end with truncated, never tool_call_end" {
    try t.invariant(.{}, "<tool_call>{\"name\": \"x\", \"arguments\": {\"a\": tru}}</tool_call>after", &.{
        .{ .kind = .tool_call_start, .index = 0, .bytes = "x" },
        .{ .kind = .tool_call_args_delta, .index = 0, .bytes = "{\"a\": tru" },
        .{ .kind = .truncated, .index = 0, .bytes = "malformed_tool_call" },
        .{ .kind = .text_delta, .bytes = "after" },
    });
    try t.invariant(.{}, "<tool_call>{\"name\":\"x\",\"arguments\":{\"a\":\"b", &.{
        .{ .kind = .tool_call_start, .index = 0, .bytes = "x" },
        .{ .kind = .tool_call_args_delta, .index = 0, .bytes = "{\"a\":\"b" },
        .{ .kind = .truncated, .index = 0, .bytes = "unclosed_tool_call" },
    });
    try t.invariant(.{}, "<function_calls><invoke name=\"x\"></function_calls>ok", &.{
        .{ .kind = .tool_call_start, .index = 0, .bytes = "x" },
        .{ .kind = .tool_call_args_delta, .index = 0, .bytes = "{" },
        .{ .kind = .truncated, .index = 0, .bytes = "malformed_tool_call" },
        .{ .kind = .text_delta, .bytes = "ok" },
    });
    try t.invariant(.{}, "<function_calls><invoke name=\"f\"><parameter name=\"\">v</parameter></invoke>", &.{
        .{ .kind = .tool_call_start, .index = 0, .bytes = "f" },
        .{ .kind = .tool_call_args_delta, .index = 0, .bytes = "{\"" },
        .{ .kind = .truncated, .index = 0, .bytes = "malformed_tool_call" },
    });
    const raw = "<function_calls><invoke name=\"x\"><parameter name=\"n\" string=\"false\">[1,</parameter>" ++
        "</invoke></function_calls>z";
    try t.invariant(.{}, raw, &.{
        .{ .kind = .tool_call_start, .index = 0, .bytes = "x" },
        .{ .kind = .tool_call_args_delta, .index = 0, .bytes = "{\"n\":[1," },
        .{ .kind = .truncated, .index = 0, .bytes = "malformed_tool_call" },
        .{ .kind = .text_delta, .bytes = "z" },
    });
    try t.invariant(.{}, "<tool_call>{\"name\":\"x\"}", &.{
        .{ .kind = .tool_call_start, .index = 0, .bytes = "x" },
        .{ .kind = .tool_call_args_delta, .index = 0, .bytes = "{}" },
        .{ .kind = .tool_call_end, .index = 0 },
    });
    try t.invariant(.{}, "<tool_call>{\"name\":\"x\",\"arguments\":{\"a\":1}</tool_call>", &.{
        .{ .kind = .tool_call_start, .index = 0, .bytes = "x" },
        .{ .kind = .tool_call_args_delta, .index = 0, .bytes = "{\"a\":1}" },
        .{ .kind = .tool_call_end, .index = 0 },
    });
    try t.invariant(.{}, "<tool_call>{\"name\":\"x\",\"arguments\":7}</tool_call>", &.{
        .{ .kind = .tool_call_start, .index = 0, .bytes = "x" },
        .{ .kind = .tool_call_args_delta, .index = 0, .bytes = "7" },
        .{ .kind = .tool_call_end, .index = 0 },
    });
    try t.invariant(.{}, "<tool_call>{\"name\":\"x\",\"arguments\":7}}</tool_call>", &.{
        .{ .kind = .tool_call_start, .index = 0, .bytes = "x" },
        .{ .kind = .tool_call_args_delta, .index = 0, .bytes = "7" },
        .{ .kind = .tool_call_end, .index = 0 },
        .{ .kind = .text_delta, .bytes = "}</tool_call>" },
    });
}

const Adversary = enum { open_prefix, angles, long_name, long_space, deep_array, long_args };

fn adversary(gpa: std.mem.Allocator, kind: Adversary, n: usize) ![]u8 {
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(gpa);
    switch (kind) {
        .open_prefix => while (buf.items.len < n) try buf.appendSlice(gpa, "<tool_cal"),
        .angles => try buf.appendNTimes(gpa, '<', n),
        .long_name => {
            try buf.appendSlice(gpa, "<function_calls><invoke name=\"");
            try buf.appendNTimes(gpa, 'a', n);
        },
        .long_space => {
            try buf.appendSlice(gpa, "<tool_call>");
            try buf.appendNTimes(gpa, ' ', n);
        },
        .deep_array => {
            try buf.appendSlice(gpa, "<tool_call>{\"name\":\"f\",\"arguments\":");
            try buf.appendNTimes(gpa, '[', n);
        },
        .long_args => {
            try buf.appendSlice(gpa, "<tool_call>{\"name\":\"f\",\"arguments\":{\"a\":\"");
            try buf.appendNTimes(gpa, 'x', n);
        },
    }
    return buf.toOwnedSlice(gpa);
}

fn workFor(kind: Adversary, n: usize) !struct { work: u64, c: Collector } {
    const gpa = testing.allocator;
    const input = try adversary(gpa, kind, n);
    defer gpa.free(input);
    var c = Collector.init(gpa);
    errdefer c.deinit();
    var p = try parser.StreamParser.init(gpa, .{});
    defer p.deinit();
    var pos: usize = 0;
    while (pos < input.len) : (pos += 4096) try p.feed(input[pos..@min(input.len, pos + 4096)], c.sink());
    try p.finish(c.sink());
    return .{ .work = p.work, .c = c };
}

test "(e) adversarial long tags and headers cost linear work and refuse past their bounds" {
    const n = 64 * 1024;
    for (std.enums.values(Adversary)) |kind| {
        var one = try workFor(kind, n);
        defer one.c.deinit();
        var two = try workFor(kind, 2 * n);
        defer two.c.deinit();
        try testing.expect(one.work <= @as(u64, n) * 2 * 16 * 70);
        try testing.expect(two.work <= 2 * one.work + 64 * 1024);
        try testing.expect(two.c.largest_delta <= 1024);
        try testing.expectEqual(@as(usize, 0), two.c.empty_deltas);
        switch (kind) {
            .open_prefix, .angles, .long_name, .long_space => {
                try testing.expectEqual(@as(usize, 0), two.c.count(.tool_call_start));
                const input = try adversary(testing.allocator, kind, 2 * n);
                defer testing.allocator.free(input);
                try testing.expectEqualStrings(input, two.c.segments.items[0].bytes.items);
            },
            .deep_array => {
                const segs = two.c.segments.items;
                try testing.expectEqual(@as(usize, 3), segs.len);
                try testing.expectEqual(@as(usize, json_value.max_depth), segs[1].bytes.items.len);
                try testing.expectEqualStrings("malformed_tool_call", segs[2].bytes.items);
            },
            .long_args => try testing.expectEqual(@as(usize, 2 * n + 6), two.c.segments.items[1].bytes.items.len),
        }
    }
}

test "(e) arguments stream as they arrive and the parser allocates nothing after init" {
    var counting = std.testing.FailingAllocator.init(testing.allocator, .{});
    const pa = counting.allocator();
    var c = Collector.init(testing.allocator);
    defer c.deinit();
    var p = try parser.StreamParser.init(pa, .{ .scratch_bytes = 256 });
    defer p.deinit();
    const after_init = counting.allocated_bytes;
    try p.feed("<tool_call>{\"name\":\"f\",\"arguments\":{\"a\":\"", c.sink());
    const chunk: [4096]u8 = @splat('y');
    for (1..33) |k| {
        try p.feed(&chunk, c.sink());
        const args = c.segments.items[1].bytes.items;
        try testing.expectEqual(k * chunk.len + 6, args.len);
        try testing.expectEqual(after_init, counting.allocated_bytes);
    }
    try p.feed("\"}}</tool_call>", c.sink());
    try p.finish(c.sink());
    try testing.expect(c.largest_delta <= 256);
    try testing.expectEqual(@as(usize, 1), c.count(.tool_call_end));
    try testing.expectEqual(after_init, counting.allocated_bytes);
}

test "(f) every allocation failure with resize_fail_index = 0 returns OutOfMemory and leaks nothing" {
    const cfg: parser.Config = .{ .stop_sequences = &.{ "<<END>>", "\n\nUser:" } };
    var reference = try t.parseChunks(testing.allocator, cfg, t.corpus_a, .{ .fixed = 1 });
    defer reference.deinit();
    var fail_index: usize = 0;
    var failures: usize = 0;
    while (true) : (fail_index += 1) {
        var fa = std.testing.FailingAllocator.init(testing.allocator, .{
            .fail_index = fail_index,
            .resize_fail_index = 0,
        });
        if (t.parseChunks(fa.allocator(), cfg, t.corpus_a, .{ .fixed = 1 })) |done| {
            var c = done;
            defer c.deinit();
            try testing.expect(!fa.has_induced_failure);
            try testing.expect(c.eql(&reference));
            break;
        } else |err| {
            try testing.expectEqual(error.OutOfMemory, err);
            try testing.expect(fa.has_induced_failure);
            failures += 1;
        }
    }
    try testing.expect(failures >= 20);
    try t.expectSegs(&reference, &t.corpus_a_segs);
}
