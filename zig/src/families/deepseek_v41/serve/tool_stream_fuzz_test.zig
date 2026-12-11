//! Deterministic 40-seed streaming-vs-batch fuzz and adversarial suite for DeepSeek-V4.1 DSML tool parsing.
const std = @import("std");
const json = @import("json");
const tools_mod = @import("tools.zig");
const Tools = tools_mod.Tools;
const Stream = tools_mod.Stream;
const Delta = tools_mod.Delta;
const THINK_END = tools_mod.THINK_END;

const tools_schema =
    \\[{"type":"function","function":{"name":"read_file","parameters":{"type":"object","properties":{"path":{"type":"string"},"start_line":{"type":"integer"},"options":{"type":"object"},"tags":{"type":"array"}}}}},
    \\ {"type":"function","function":{"name":"run_shell","parameters":{"type":"object","properties":{"cmd":{"type":"string"},"timeout":{"type":"number"},"dry_run":{"type":"boolean"}}}}}]
;

const StreamResult = struct {
    reasoning: []const u8,
    content: []const u8,
    names: []const []const u8,
    args: []const []const u8,
    max_index: usize,
};

fn runStreamed(a: std.mem.Allocator, text: []const u8, splits: []const usize, thinking: bool, tools: Tools) !StreamResult {
    var s = Stream.init(a, thinking, tools, .{});
    var out: std.ArrayList(Delta) = .empty;
    for (splits) |end| try s.feed(text[0..end], false, &out);
    try s.finish(text, &out);
    var reasoning: std.ArrayList(u8) = .empty;
    var content: std.ArrayList(u8) = .empty;
    var names: std.ArrayList([]const u8) = .empty;
    var args: std.ArrayList(std.ArrayList(u8)) = .empty;
    var max_index: usize = 0;
    for (out.items) |d| switch (d) {
        .reasoning => |r| try reasoning.appendSlice(a, r),
        .content => |c| try content.appendSlice(a, c),
        .call => |c| {
            while (names.items.len <= c.index) {
                try names.append(a, "");
                try args.append(a, .empty);
            }
            names.items[c.index] = c.name;
            max_index = @max(max_index, c.index + 1);
        },
        .arguments => |g| {
            while (args.items.len <= g.index) {
                try names.append(a, "");
                try args.append(a, .empty);
            }
            try args.items[g.index].appendSlice(a, g.text);
            max_index = @max(max_index, g.index + 1);
        },
    };
    const flat_args = try a.alloc([]const u8, args.items.len);
    for (args.items, flat_args) |buf, *dst| dst.* = buf.items;
    return .{
        .reasoning = reasoning.items,
        .content = content.items,
        .names = names.items,
        .args = flat_args,
        .max_index = max_index,
    };
}

fn nextUtf8Boundary(text: []const u8, target: usize) usize {
    var i = @min(text.len, target);
    while (i < text.len and text[i] & 0xC0 == 0x80) i += 1;
    return i;
}

fn appendParam(a: std.mem.Allocator, buf: *std.ArrayList(u8), sp: []const u8, name: []const u8, is_str: bool, val: []const u8) !void {
    try buf.appendSlice(a, "<｜DSML｜");
    try buf.appendSlice(a, sp);
    try buf.appendSlice(a, "parameter name=\"");
    try buf.appendSlice(a, name);
    try buf.appendSlice(a, if (is_str) "\" string=\"true\">" else "\" string=\"false\">");
    try buf.appendSlice(a, val);
    try buf.appendSlice(a, "</｜DSML｜");
    try buf.appendSlice(a, sp);
    try buf.appendSlice(a, "parameter>\n");
}

test "dsml fuzz: 40 seeds of random UTF-8 chunk splits match batch parse exactly" {
    const reasonings = [_][]const u8{
        "",
        "Thinking about <｜DSML｜ fake tag and 日本語 text.",
        "Line 1\nLine 2\nChecking </thin almost-close and <｜DSML｜inv.",
    };
    const proses = [_][]const u8{
        "",
        "Sure! Let me inspect the file now.",
        "Comparison: a < b && c > d; pseudo <｜DSML｜not_a_block>.",
    };
    const steps = [_]usize{ 1, 1, 2, 3, 5, 11, 23 };
    for (0..40) |seed| {
        var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const tools_json = (try json.parseText(a, tools_schema)).ok;
        const tools = try Tools.init(a, tools_json.array);
        var prng = std.Random.DefaultPrng.init(10_000 + seed);
        const r = prng.random();
        const thinking = seed % 2 == 0;
        const spaced = seed % 4 < 2;
        const sp: []const u8 = if (spaced) " " else "";
        const blk_name: []const u8 = if (spaced) "calls" else "function_calls";
        var text: std.ArrayList(u8) = .empty;
        if (thinking) {
            try text.appendSlice(a, reasonings[r.uintLessThan(usize, reasonings.len)]);
            try text.appendSlice(a, THINK_END);
        }
        try text.appendSlice(a, proses[r.uintLessThan(usize, proses.len)]);
        try text.appendSlice(a, "\n\n<｜DSML｜");
        try text.appendSlice(a, sp);
        try text.appendSlice(a, blk_name);
        try text.appendSlice(a, ">\n<｜DSML｜");
        try text.appendSlice(a, sp);
        try text.appendSlice(a, "invoke name=\"read_file\">\n");
        const path_val = try std.fmt.allocPrint(a, "src/dir_{d}/файл.py", .{seed});
        const line_val = try std.fmt.allocPrint(a, "{d}", .{1 + r.uintLessThan(u32, 500)});
        const tags_val = try std.fmt.allocPrint(a, "[\"alpha\",\"beta\",{d}]", .{seed});
        try appendParam(a, &text, sp, "path", true, path_val);
        try appendParam(a, &text, sp, "start_line", false, line_val);
        try appendParam(a, &text, sp, "options", false, "{\"a\":[1,2,{\"k\":\"quote\\\"and\\\\slash\"}],\"flag\":true}");
        try appendParam(a, &text, sp, "tags", false, tags_val);
        try text.appendSlice(a, "</｜DSML｜");
        try text.appendSlice(a, sp);
        try text.appendSlice(a, "invoke>\n");
        const want_calls: usize = if (seed % 3 == 0) 2 else 1;
        if (want_calls == 2) {
            try text.appendSlice(a, "<｜DSML｜");
            try text.appendSlice(a, sp);
            try text.appendSlice(a, "invoke name=\"run_shell\">\n");
            try appendParam(a, &text, sp, "cmd", true, "echo \"hello\\nworld\" | grep -E \"foo|bar\"");
            try appendParam(a, &text, sp, "timeout", false, "12.5");
            try appendParam(a, &text, sp, "dry_run", false, "false");
            try text.appendSlice(a, "</｜DSML｜");
            try text.appendSlice(a, sp);
            try text.appendSlice(a, "invoke>\n");
        }
        try text.appendSlice(a, "</｜DSML｜");
        try text.appendSlice(a, sp);
        try text.appendSlice(a, blk_name);
        try text.appendSlice(a, ">");
        const whole = try tools_mod.parse(a, text.items, thinking, tools, .{});
        try std.testing.expectEqual(want_calls, whole.calls.len);
        var splits: std.ArrayList(usize) = .empty;
        var pos: usize = 0;
        while (pos < text.items.len) {
            const step = steps[r.uintLessThan(usize, steps.len)];
            pos = nextUtf8Boundary(text.items, pos + step);
            try splits.append(a, pos);
        }
        const streamed = try runStreamed(a, text.items, splits.items, thinking, tools);
        try std.testing.expectEqualStrings(whole.reasoning, streamed.reasoning);
        try std.testing.expectEqualStrings(whole.content, streamed.content);
        try std.testing.expectEqual(whole.calls.len, streamed.max_index);
        for (whole.calls, 0..) |c, idx| {
            try std.testing.expectEqualStrings(c.name, streamed.names[idx]);
            try std.testing.expectEqualStrings(try c.arguments(a), streamed.args[idx]);
        }
    }
}

test "dsml fuzz: single-codepoint splits across multibyte UTF-8 and DSML tags match batch parse" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools_json = (try json.parseText(a, tools_schema)).ok;
    const tools = try Tools.init(a, tools_json.array);
    const text = "思考中" ++ THINK_END ++ "答案如下：\n\n<｜DSML｜ calls>\n" ++
        "<｜DSML｜ invoke name=\"read_file\">\n" ++
        "<｜DSML｜ parameter name=\"path\" string=\"true\">src/中文/file.py</｜DSML｜ parameter>\n" ++
        "<｜DSML｜ parameter name=\"start_line\" string=\"false\">42</｜DSML｜ parameter>\n" ++
        "</｜DSML｜ invoke>\n</｜DSML｜ calls>";
    const whole = try tools_mod.parse(a, text, true, tools, .{});
    var splits: std.ArrayList(usize) = .empty;
    var pos: usize = 0;
    while (pos < text.len) {
        pos = nextUtf8Boundary(text, pos + 1);
        try splits.append(a, pos);
    }
    const streamed = try runStreamed(a, text, splits.items, true, tools);
    try std.testing.expectEqualStrings("思考中", whole.reasoning);
    try std.testing.expectEqualStrings(whole.reasoning, streamed.reasoning);
    try std.testing.expectEqualStrings("答案如下：", whole.content);
    try std.testing.expectEqualStrings(whole.content, streamed.content);
    try std.testing.expectEqual(@as(usize, 1), streamed.max_index);
    try std.testing.expectEqualStrings("{\"path\":\"src/中文/file.py\",\"start_line\":42}", streamed.args[0]);
}

test "dsml fuzz: unoffered tools are skipped and surviving call indices stay contiguous" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools_json = (try json.parseText(a, tools_schema)).ok;
    var tools = try Tools.init(a, tools_json.array);
    tools.unknown_calls = false;
    const text = "Checking" ++ THINK_END ++ "Running tools.\n\n<｜DSML｜ calls>\n" ++
        "<｜DSML｜ invoke name=\"unoffered_a\"><｜DSML｜ parameter name=\"x\" string=\"true\">1</｜DSML｜ parameter></｜DSML｜ invoke>\n" ++
        "<｜DSML｜ invoke name=\"read_file\"><｜DSML｜ parameter name=\"path\" string=\"true\">src/a.py</｜DSML｜ parameter></｜DSML｜ invoke>\n" ++
        "<｜DSML｜ invoke name=\"unoffered_b\"><｜DSML｜ parameter name=\"y\" string=\"true\">2</｜DSML｜ parameter></｜DSML｜ invoke>\n" ++
        "<｜DSML｜ invoke name=\"run_shell\"><｜DSML｜ parameter name=\"cmd\" string=\"true\">ls</｜DSML｜ parameter><｜DSML｜ parameter name=\"dry_run\" string=\"false\">true</｜DSML｜ parameter></｜DSML｜ invoke>\n" ++
        "</｜DSML｜ calls>";
    const whole = try tools_mod.parse(a, text, true, tools, .{});
    var splits: std.ArrayList(usize) = .empty;
    var pos: usize = 0;
    while (pos < text.len) {
        pos = nextUtf8Boundary(text, pos + 7);
        try splits.append(a, pos);
    }
    const streamed = try runStreamed(a, text, splits.items, true, tools);
    try std.testing.expectEqual(@as(usize, 2), whole.calls.len);
    try std.testing.expectEqual(@as(usize, 2), streamed.max_index);
    try std.testing.expectEqualStrings("read_file", streamed.names[0]);
    try std.testing.expectEqualStrings("{\"path\":\"src/a.py\"}", streamed.args[0]);
    try std.testing.expectEqualStrings("run_shell", streamed.names[1]);
    try std.testing.expectEqualStrings("{\"cmd\":\"ls\",\"dry_run\":true}", streamed.args[1]);
}

test "dsml fuzz: duplicate parameter keeps first value and unclosed think still extracts valid calls" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools_json = (try json.parseText(a, tools_schema)).ok;
    const tools = try Tools.init(a, tools_json.array);
    const dup = THINK_END ++ "<｜DSML｜function_calls><｜DSML｜invoke name=\"read_file\">" ++
        "<｜DSML｜parameter name=\"path\" string=\"true\">/first.py</｜DSML｜parameter>" ++
        "<｜DSML｜parameter name=\"path\" string=\"true\">/second.py</｜DSML｜parameter>" ++
        "<｜DSML｜parameter name=\"start_line\" string=\"false\">7</｜DSML｜parameter>" ++
        "</｜DSML｜invoke></｜DSML｜function_calls>";
    const whole_dup = try tools_mod.parse(a, dup, true, tools, .{});
    try std.testing.expectEqual(@as(usize, 1), whole_dup.calls.len);
    try std.testing.expectEqualStrings("{\"path\":\"/first.py\",\"start_line\":7}", try whole_dup.calls[0].arguments(a));
    const unclosed_think = "Need to inspect.\n\n<｜DSML｜ calls><｜DSML｜ invoke name=\"read_file\">" ++
        "<｜DSML｜ parameter name=\"path\" string=\"true\">/ok.py</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>";
    const whole_ut = try tools_mod.parse(a, unclosed_think, true, tools, .{});
    const streamed_ut = try runStreamed(a, unclosed_think, &.{ 5, 19, 45, unclosed_think.len }, true, tools);
    try std.testing.expectEqualStrings("Need to inspect.", whole_ut.reasoning);
    try std.testing.expectEqualStrings(whole_ut.reasoning, streamed_ut.reasoning);
    try std.testing.expectEqual(@as(usize, 1), streamed_ut.max_index);
    try std.testing.expectEqualStrings("{\"path\":\"/ok.py\"}", streamed_ut.args[0]);
}
