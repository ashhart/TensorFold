//! Independent rejection, resource, ownership and numeric boundary regressions.
const std = @import("std");
const sg = @import("schema_guard.zig");
const t = std.testing;
const a = t.allocator;

fn compile(text: []const u8) !sg.Schema {
    var issue: sg.Issue = .{};
    return sg.compile(a, text, .{}, &issue);
}

test "zero diagnostics preserves every rejection path" {
    var s = try compile("{\"type\":\"object\",\"required\":[\"x\"]}");
    defer s.deinit();
    for ([_][]const u8{ "{}", "{", "[[]]", "true" }) |args| {
        var r = try sg.check(a, &s, args, .{ .max_diagnostics = 0, .max_depth = 1 });
        defer r.deinit();
        try t.expect(!r.ok());
        try t.expectEqual(@as(usize, 0), r.diagnostics.len);
        try t.expect(r.dropped > 0);
    }
    var good = try sg.check(a, &s, "{\"x\":1}", .{ .max_diagnostics = 0 });
    defer good.deinit();
    try t.expect(good.ok());
    var tools = sg.Tools.init(a);
    defer tools.deinit();
    var unknown = try tools.check("absent", "{}", .{ .max_diagnostics = 0 });
    defer unknown.deinit();
    try t.expect(!unknown.ok());
}

test "default guard budgets refuse shallow oversized input" {
    var s = try compile("{}");
    defer s.deinit();
    const args = try a.alloc(u8, 1024 * 1024 + 1);
    defer a.free(args);
    @memset(args, ' ');
    args[0] = '0';
    var r = try sg.check(a, &s, args, .{});
    defer r.deinit();
    try t.expect(!r.ok());
}

test "compiled numeric enums own source text" {
    var text = "{\"enum\":[123]}".*;
    var s = try compile(&text);
    defer s.deinit();
    @memcpy(text[9..12], "456");
    var good = try sg.check(a, &s, "123", .{});
    defer good.deinit();
    try t.expect(good.ok());
    var bad = try sg.check(a, &s, "456", .{});
    defer bad.deinit();
    try t.expect(!bad.ok());
    var tools = sg.Tools.init(a);
    defer tools.deinit();
    var issue: sg.Issue = .{};
    try tools.add("f", &text, .{}, &issue);
    @memcpy(text[9..12], "789");
    var stored = try tools.check("f", "456", .{});
    defer stored.deinit();
    try t.expect(stored.ok());
}

test "reports own required details after schema destruction" {
    var backing: [65536]u8 = undefined;
    var fixed = std.heap.FixedBufferAllocator.init(&backing);
    var issue: sg.Issue = .{};
    var s = try sg.compile(fixed.allocator(), "{\"required\":[\"owned\"]}", .{}, &issue);
    var r = try sg.check(a, &s, "{}", .{});
    defer r.deinit();
    s.deinit();
    @memset(&backing, 'X');
    const rendered = try r.render(a);
    defer a.free(rendered);
    try t.expectEqualStrings("missing_required at \"/owned\": owned\n", rendered);
}

test "distinct enormous exponents never satisfy the same enum" {
    var s = try compile("{\"enum\":[1e1000000000000000]}");
    defer s.deinit();
    var same = try sg.check(a, &s, "10e999999999999999", .{});
    defer same.deinit();
    try t.expect(same.ok());
    for ([_][]const u8{ "1e1000000000000001", "1e10000000000000000", "1e-1000000000000001" }) |args| {
        var r = try sg.check(a, &s, args, .{});
        defer r.deinit();
        try t.expect(!r.ok());
    }
}

test "default schema budget refuses excess bytes before parsing" {
    const text = try a.alloc(u8, 1024 * 1024 + 1);
    defer a.free(text);
    @memset(text, ' ');
    @memcpy(text[0..2], "{}");
    var issue: sg.Issue = .{};
    if (sg.compile(a, text, .{}, &issue)) |schema| {
        var unexpected = schema;
        unexpected.deinit();
        return error.TestUnexpectedResult;
    } else |err| try t.expectEqualStrings("SchemaLimitExceeded", @errorName(err));
}

test "default string budget refuses oversized decoded values and keys" {
    var s = try compile("{}");
    defer s.deinit();
    const args = try a.alloc(u8, 64 * 1024 + 8);
    defer a.free(args);
    @memset(args, 'x');
    args[0] = '"';
    args[args.len - 1] = '"';
    var value = try sg.check(a, &s, args, .{});
    defer value.deinit();
    try t.expect(!value.ok());
    args[0] = '{';
    args[1] = '"';
    @memcpy(args[args.len - 4 ..], "\":0}");
    var key = try sg.check(a, &s, args, .{});
    defer key.deinit();
    try t.expect(!key.ok());
}

test "default node budget refuses a shallow large array" {
    var s = try compile("{}");
    defer s.deinit();
    const args = try a.alloc(u8, 2 * 65536 + 1);
    defer a.free(args);
    args[0] = '[';
    for (0..65536) |i| @memcpy(args[1 + 2 * i ..][0..2], "0,");
    args[args.len - 1] = ']';
    var r = try sg.check(a, &s, args, .{});
    defer r.deinit();
    try t.expect(!r.ok());
}

test "default diagnostic budget drops excess bytes without accepting" {
    var tools = sg.Tools.init(a);
    defer tools.deinit();
    const name = try a.alloc(u8, 64 * 1024 + 1);
    defer a.free(name);
    @memset(name, 'n');
    var r = try tools.check(name, "{}", .{});
    defer r.deinit();
    try t.expect(!r.ok());
    try t.expectEqual(@as(usize, 0), r.diagnostics.len);
    try t.expectEqual(@as(u32, 1), r.dropped);
}

test "discarded formatted findings consume no extra allocation" {
    var plain = try compile("{}");
    defer plain.deinit();
    var typed = try compile("{\"items\":{\"type\":\"integer\"}} ");
    defer typed.deinit();
    var counted_plain = std.testing.FailingAllocator.init(a, .{});
    var counted_typed = std.testing.FailingAllocator.init(a, .{});
    var baseline = try sg.check(counted_plain.allocator(), &plain, "[null,null,null,null]", .{ .max_diagnostics = 0 });
    defer baseline.deinit();
    var invalid = try sg.check(counted_typed.allocator(), &typed, "[null,null,null,null]", .{ .max_diagnostics = 0 });
    defer invalid.deinit();
    try t.expectEqual(counted_plain.allocated_bytes, counted_typed.allocated_bytes);
}
