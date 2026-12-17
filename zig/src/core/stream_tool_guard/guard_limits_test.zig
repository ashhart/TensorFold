//! Boundary tests for public guard budgets and dropped diagnostic allocation behavior.
const std = @import("std");
const sg = @import("schema_guard.zig");
const Budget = @import("budget.zig");
const lex = @import("json_lex.zig");
const t = std.testing;
const a = t.allocator;

fn compile(text: []const u8, o: sg.CompileOptions) !sg.Schema {
    var issue: sg.Issue = .{};
    return sg.compile(a, text, o, &issue);
}

fn accepts(s: *const sg.Schema, args: []const u8, o: sg.CheckOptions, want: bool) !void {
    var r = try sg.check(a, s, args, o);
    defer r.deinit();
    try t.expectEqual(want, r.ok());
}

test "schema byte limit is checked before any allocation and parsing" {
    var fail = std.testing.FailingAllocator.init(a, .{ .fail_index = 0 });
    var issue: sg.Issue = .{};
    try t.expectError(error.SchemaLimitExceeded, sg.compile(fail.allocator(), "{}", .{ .max_schema_bytes = 1 }, &issue));
    try t.expectEqualStrings("SchemaByteLimitExceeded", issue.word());
    var s = try compile("{}", .{ .max_schema_bytes = 2 });
    defer s.deinit();
    var tools = sg.Tools.init(a);
    defer tools.deinit();
    try t.expectError(error.SchemaLimitExceeded, tools.add("f", "{}", .{ .max_schema_bytes = 1 }, &issue));
    try t.expectError(error.SchemaLimitExceeded, tools.add("ff", "{}", .{ .max_string_bytes = 1 }, &issue));
    try tools.add("f", "{}", .{ .max_schema_bytes = 2, .max_string_bytes = 1 }, &issue);
    var ok = try tools.check("f", "0 ", .{ .max_argument_bytes = 2 });
    defer ok.deinit();
    try t.expect(ok.ok());
    var bad = try tools.check("f", "0  ", .{ .max_argument_bytes = 2 });
    defer bad.deinit();
    try t.expect(!bad.ok());
    try t.expectEqual(sg.Kind.resource_limit, bad.diagnostics[0].kind);
    try accepts(&s, "0 ", .{ .max_argument_bytes = 2 }, true);
    try accepts(&s, "0  ", .{ .max_argument_bytes = 2 }, false);
    try accepts(&s, "0", .{ .max_argument_bytes = 0, .max_diagnostics = 0 }, false);
}

test "decoded strings and keys stop at the byte boundary" {
    var s = try compile("{}", .{});
    defer s.deinit();
    const cases = [_]struct { text: []const u8, bytes: usize }{
        .{ .text = "\"\"", .bytes = 0 },
        .{ .text = "\"a\"", .bytes = 1 },
        .{ .text = "\"\\u00e9\"", .bytes = 2 },
        .{ .text = "\"\xc3\xa9\"", .bytes = 2 },
        .{ .text = "\"\\ud83d\\ude00\"", .bytes = 4 },
        .{ .text = "{\"\\u00e9\":0}", .bytes = 2 },
    };
    for (cases) |c| {
        try accepts(&s, c.text, .{ .max_string_bytes = c.bytes }, true);
        if (c.bytes > 0) try accepts(&s, c.text, .{ .max_string_bytes = c.bytes - 1 }, false);
    }
    var issue: sg.Issue = .{};
    const text = "{\"x\":\"\\u00e9\"}";
    var good = try compile(text, .{ .max_string_bytes = 2, .unknown_keywords = .ignore });
    defer good.deinit();
    try t.expectError(error.SchemaLimitExceeded, sg.compile(a, text, .{
        .max_string_bytes = 1,
        .unknown_keywords = .ignore,
    }, &issue));
    try t.expectEqualStrings("StringLimitExceeded", issue.word());
    try t.expectError(error.SchemaLimitExceeded, sg.compile(a, "{\"\\u00e9\":true}", .{
        .max_string_bytes = 1,
        .unknown_keywords = .ignore,
    }, &issue));
}

test "node counts include keys and the root" {
    var s = try compile("{\"enum\":[0]}", .{ .max_nodes = 4 });
    defer s.deinit();
    var issue: sg.Issue = .{};
    try t.expectError(error.SchemaLimitExceeded, sg.compile(a, "{\"enum\":[0]}", .{ .max_nodes = 3 }, &issue));
    try t.expectEqualStrings("NodeLimitExceeded", issue.word());
    var any = try compile("{}", .{});
    defer any.deinit();
    try accepts(&any, "[0,1]", .{ .max_nodes = 3 }, true);
    try accepts(&any, "[0,1]", .{ .max_nodes = 2 }, false);
    try accepts(&any, "{\"x\":0}", .{ .max_nodes = 3 }, true);
    try accepts(&any, "{\"x\":0}", .{ .max_nodes = 2 }, false);
    try accepts(&any, "0", .{ .max_nodes = 0, .max_diagnostics = 0 }, false);
}

test "arena backing memory limits fail closed and free all allocations" {
    var issue: sg.Issue = .{};
    try t.expectError(error.SchemaLimitExceeded, sg.compile(a, "{}", .{ .max_memory_bytes = 0 }, &issue));
    var s = try compile("{}", .{});
    defer s.deinit();
    var counted = std.testing.FailingAllocator.init(a, .{});
    var r = try sg.check(counted.allocator(), &s, "[0,1,2,3,4,5,6,7,8,9]", .{ .max_memory_bytes = 64 });
    try t.expect(!r.ok());
    try t.expect(r.dropped > 0);
    try t.expect(counted.allocated_bytes <= 64 + @sizeOf(Budget));
    r.deinit();
    try t.expectEqual(counted.allocated_bytes, counted.freed_bytes);
    try accepts(&s, "0", .{ .max_memory_bytes = 0 }, false);
    try accepts(&s, "0", .{ .max_memory_bytes = 4096 }, true);
    var compiler = std.testing.FailingAllocator.init(a, .{});
    try t.expectError(error.SchemaLimitExceeded, sg.compile(compiler.allocator(), "{\"enum\":[0]}", .{
        .max_memory_bytes = 64,
    }, &issue));
    try t.expect(compiler.allocated_bytes <= 64 + @sizeOf(Budget));
    try t.expectEqual(compiler.allocated_bytes, compiler.freed_bytes);
}

test "diagnostic byte limits preserve rejection at zero and exact boundaries" {
    var s = try compile("{\"required\":[\"abc\"]}", .{});
    defer s.deinit();
    var exact = try sg.check(a, &s, "{}", .{ .max_diagnostic_bytes = 7 });
    defer exact.deinit();
    try t.expectEqual(@as(usize, 1), exact.diagnostics.len);
    try t.expect(!exact.ok());
    for ([_]usize{ 0, 6 }) |limit| {
        var r = try sg.check(a, &s, "{}", .{ .max_diagnostic_bytes = limit });
        defer r.deinit();
        try t.expectEqual(@as(usize, 0), r.diagnostics.len);
        try t.expectEqual(@as(u32, 1), r.dropped);
        try t.expect(!r.ok());
    }
    var tools = sg.Tools.init(a);
    defer tools.deinit();
    var huge: [100000]u8 = @splat('n');
    var r = try tools.check(&huge, "{}", .{ .max_diagnostic_bytes = 4 });
    defer r.deinit();
    try t.expect(!r.ok());
    try t.expectEqual(r.budget.remaining, (sg.CheckOptions{}).max_memory_bytes);
}

test "dropped type and enum findings allocate no details or paths" {
    var plain = try compile("{}", .{});
    defer plain.deinit();
    var typed = try compile("{\"items\":{\"type\":\"integer\"}}", .{});
    defer typed.deinit();
    var enums = try compile("{\"items\":{\"enum\":[0]}}", .{});
    defer enums.deinit();
    const args = comptime blk: {
        var out: [1001]u8 = undefined;
        out[0] = '[';
        for (0..200) |i| @memcpy(out[1 + i * 5 ..][0..5], "null,");
        out[1000] = ']';
        break :blk out;
    };
    var baseline = try sg.check(a, &plain, &args, .{ .max_diagnostics = 0 });
    defer baseline.deinit();
    try t.expect(baseline.ok());
    for ([_]*const sg.Schema{ &typed, &enums }) |s| {
        var r = try sg.check(a, s, &args, .{ .max_diagnostics = 0 });
        defer r.deinit();
        try t.expect(!r.ok());
        try t.expectEqual(@as(u32, 200), r.dropped);
        try t.expectEqual(baseline.budget.remaining, r.budget.remaining);
    }
}

test "unsupported positive and negative exponents are explicitly refused" {
    var issue: sg.Issue = .{};
    for ([_][]const u8{ "{\"enum\":[1e1000000000000001]}", "{\"enum\":[0e-1000000000000001]}" }) |text| {
        try t.expectError(error.SchemaMalformed, sg.compile(a, text, .{}, &issue));
        try t.expectEqualStrings("ExponentOutOfRange", issue.word());
    }
    var s = try compile("{\"enum\":[1e-1000000000000000]}", .{});
    defer s.deinit();
    try accepts(&s, "0.1e-999999999999999", .{}, true);
    try accepts(&s, "1e-1000000000000001", .{}, false);
    try accepts(&s, "1e-999999999999999", .{}, false);
    try t.expect(!lex.Decimal.parse("1e1000000000000001").supported);
    try t.expect(!lex.Decimal.parse("0e1000000000000001").eql(lex.Decimal.parse("0")));
}

test "caller depth options cannot exceed the parser stack ceiling" {
    var s = try compile("{}", .{});
    defer s.deinit();
    const at_limit = nested(128);
    const beyond = nested(129);
    try accepts(&s, &at_limit, .{ .max_depth = 65535 }, true);
    try accepts(&s, &beyond, .{ .max_depth = 65535 }, false);
}

fn nested(comptime n: usize) [2 * n + 1]u8 {
    var out: [2 * n + 1]u8 = undefined;
    @memset(out[0..n], '[');
    out[n] = '0';
    @memset(out[n + 1 ..], ']');
    return out;
}
