//! The limits a chat template is held to: nesting when it is parsed, then steps, recursion and memory when it renders.
const std = @import("std");
const template = @import("template.zig");

/// `head`, then `open` and `close` each `n` times around `middle`, then `tail`.
fn nested(a: std.mem.Allocator, head: []const u8, open: []const u8, n: usize, middle: []const u8, close: []const u8, tail: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    try out.appendSlice(a, head);
    for (0..n) |_| try out.appendSlice(a, open);
    try out.appendSlice(a, middle);
    for (0..n) |_| try out.appendSlice(a, close);
    try out.appendSlice(a, tail);
    return out.items;
}

/// Compiling `source` fails with a message that holds `part`.
fn refused(source: []const u8, part: []const u8) !void {
    const a = std.testing.allocator;
    var diag = template.Diag{};
    defer if (diag.msg.len > 0) a.free(diag.msg);
    var t = template.compile(a, source, &diag) catch |err| {
        try std.testing.expectEqual(error.TemplateFailed, err);
        return std.testing.expect(std.mem.indexOf(u8, diag.msg, part) != null);
    };
    t.deinit();
    return error.TestExpectedError;
}

/// `source` rendered with no variables under `limits`: its text, or a failure whose message holds one of `part`.
fn rendered(source: []const u8, limits: ?template.Limits, want: []const u8, part: ?[]const u8) !void {
    const a = std.testing.allocator;
    var diag = template.Diag{};
    defer if (diag.msg.len > 0) a.free(diag.msg);
    var t = try template.compile(a, source, &diag);
    defer t.deinit();
    if (limits) |l| t.limits = l;
    const out = template.render(a, &t, .null, .null, .null, true, &diag) catch |err| {
        try std.testing.expectEqual(error.TemplateFailed, err);
        var parts = std.mem.splitScalar(u8, part orelse return error.TestUnexpectedError, '|');
        while (parts.next()) |one| if (std.mem.indexOf(u8, diag.msg, one) != null) return;
        std.debug.print("failed with: {s}\n", .{diag.msg});
        return error.TestUnexpectedError;
    };
    defer a.free(out);
    try std.testing.expect(part == null);
    try std.testing.expectEqualStrings(want, out);
}

test "security: a template nested past the parser's depth is refused before anything recurses through it" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const n = 100_000;
    // each shape recursed once a level in the parser, or built a tree that tall for the scope pass and the renderer
    const shapes = [_][5][]const u8{
        .{ "{{ ", "(", "1", ")", " }}" },           .{ "{{ ", "[", "1", "]", " }}" },
        .{ "{{ ", "not ", "x", "", " }}" },         .{ "{{ ", "- ", "1", "", " }}" },
        .{ "{{ 1", "", "", " if x else 1", " }}" }, .{ "", "{% if x %}", "", "{% endif %}", "" },
        .{ "{{ 1", "", "", " + 1", " }}" },         .{ "{{ x", "", "", ".a", " }}" },
        .{ "{{ x", "", "", "|string", " }}" },      .{ "{{ x", "", "", " or x", " }}" },
        .{ "{% set ", "(", "y", ")", " = 1 %}" },   .{ "{{ f", "", "", "(1)", " }}" },
    };
    for (shapes) |s| try refused(try nested(a, s[0], s[1], n, s[2], s[3], s[4]), "nested more than");
    // what a real template nests is far inside the limit and renders as before
    try rendered(try nested(a, "{{ ", "(", 100, "1", ")", " }}"), null, "1", null);
    try rendered(try nested(a, "{{ 1", "", 199, "", " + 1", " }}"), null, "200", null);
    try rendered(try nested(a, "", "{% if true %}", 40, "deep", "{% endif %}", ""), null, "deep", null);
}

test "security: a render stops at its steps, its recursion and its memory, and says which" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const loops = "{% for a in range(100000) %}{% for b in range(100000) %}{% endfor %}{% endfor %}done";
    try rendered(loops, .{ .steps = 100_000 }, "", "ran more than 100000 steps");
    try rendered("{% for a in range(1000) %}{% endfor %}done", .{ .steps = 100_000 }, "done", null);
    // a macro that calls itself stops at the macro limit, or sooner at the stack's when its frames are large
    try rendered("{% macro f(n) %}{{ f(n + 1) }}{% endmacro %}{{ f(0) }}", null, "", "recursion depth exceeded|of stack deep");
    // whatever the call is nested in, the stack limit stops it: each shape's frames are a different size
    for ([_][2][]const u8{ .{ "not ", "" }, .{ "", " | string" }, .{ "[", "]" }, .{ "namespace(a=", ")" }, .{ "- ", "" } }) |shape| {
        const source = try nested(a, "{% macro f(n) %}{{ ", shape[0], 40, "f(n + 1)", shape[1], " }}{% endmacro %}{{ f(0) }}");
        try rendered(source, null, "", "recursion depth exceeded|of stack deep");
        try rendered(source, .{ .stack = 256 << 10 }, "", "recursed more than 256 KiB of stack deep");
    }
    const doubling = "{% set ns = namespace(s='0123456789abcdef') %}{% for i in range(40) %}{% set ns.s = ns.s ~ ns.s %}{% endfor %}{{ ns.s | length }}";
    try rendered(doubling, .{ .bytes = 8 << 20 }, "", "needs more than 8 MiB");
    try rendered("{% set s = '0123456789abcdef' * 1000 %}{{ s | length }}", .{ .bytes = 8 << 20 }, "16000", null);
    // an empty sequence repeated is empty at once, whatever the count
    try rendered("{{ ('' * 1000000000000000000) | length }}|{{ ([] * 1000000000000000000) | length }}", null, "0|0", null);
}

test "security: a value nested without end stops every walk of it at the nesting limit, and request JSON stays inside" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const limit = "nested more than 1100 levels deep";
    // a namespace that holds itself has no end to print
    try rendered("{% set ns = namespace() %}{% set ns.self = ns %}{{ ns }}", null, "", limit);
    // nor in practice has a list a loop nests: printing, JSON, ordering and sorting stop at the limit
    const deep = "{% set ns = namespace(x=[1], y=[2]) %}{% for i in range(100000) %}{% set ns.x = [ns.x] %}{% set ns.y = [ns.y, 0] %}{% endfor %}";
    for ([_][]const u8{ "ns.x", "ns.x | tojson", "ns.x < ns.y", "[ns.y, ns.x] | sort" }) |walk|
        try rendered(try std.mem.concat(a, u8, &.{ deep, "{{ ", walk, " }}" }), null, "", limit);
    // equality has no failure to raise: a value equals itself at any depth, and no other nested past the limit
    try rendered(try std.mem.concat(a, u8, &.{ deep, "{{ ns.x == ns.x }}|{{ ns.x in [ns.x] }}|{{ [ns.x].count(ns.x) }}|{{ ns.x == ns.y }}" }), null, "True|True|1|False", null);
    const twins = "{% set ns = namespace(x=[1], z=[1]) %}{% for i in range(2000) %}{% set ns.x = [ns.x] %}{% set ns.z = [ns.z] %}{% endfor %}";
    try rendered(twins ++ "{{ ns.x == ns.z }}|{{ ns.x == ns.x }}|{{ [[1]] == [[1]] }}", null, "False|True|True", null);
    // request JSON at its deepest, 1001 arrays, still prints, serializes and compares, a template's list around it too
    const request = try nested(a, "", "[", 1001, "", "]", "");
    var t = try template.compile(a, "{{ messages | tojson }}|{{ [messages] }}|{{ messages == messages }}|{{ messages < messages }}", null);
    defer t.deinit();
    const out = try template.render(a, &t, try std.json.parseFromSliceLeaky(std.json.Value, a, request, .{}), .null, .null, true, null);
    try std.testing.expectEqualStrings(try std.mem.concat(a, u8, &.{ request, "|[", request, "]|True|False" }), out);
}

test "security: integers at the ends of i64 slice, range and divide as Python's do, and none overflows" {
    // a step past the last index ends the slice, whatever the sequence
    try rendered("{{ 'abc'[1::9223372036854775807] }}|{{ [1, 2, 3][1::9223372036854775807] }}|{{ 'abc'[::-9223372036854775807] }}", null, "b|[2]|c", null);
    // a range's length and items are exact where its bounds are 2^64 apart; one too long is refused as any other
    try rendered("{{ range(-2, 9223372036854775807) | length }}", null, "", "Range too big");
    try rendered("{{ range(9223372036854775807, -9223372036854775807 - 1, -1) | length }}", null, "", "Range too big");
    const ranges = "{{ range(0, 1, -9223372036854775807 - 1) | list }}|{{ range(9223372036854775807, -9223372036854775807 - 1, -9223372036854775807 - 1) | list }}" ++
        "|{{ range(-9223372036854775807 - 1, 9223372036854775807, 4611686018427387904) | list }}";
    try rendered(ranges, null, "[]|[9223372036854775807, -1]|[-9223372036854775808, -4611686018427387904, 0, 4611686018427387904]", null);
    // the one remainder a processor's signed divide cannot take
    const least = "(-9223372036854775807 - 1)";
    try rendered("{{ " ++ least ++ " % -1 }}|{{ 7 % -1 }}|{{ " ++ least ++ " is divisibleby(-1) }}|{{ 7 is divisibleby(-1) }}", null, "0|0|True|True", null);
}

test "security: a loop's filter takes a step for each item it tests" {
    // the filter runs no statement list, so each item it tests is counted where it is tested
    try rendered("{% for b in range(100000) if b < 0 %}{% endfor %}done", .{ .steps = 50_000 }, "", "ran more than 50000 steps");
    try rendered("{% for b in range(10) if b is even %}{{ b }}{% endfor %}", .{ .steps = 50_000 }, "02468", null);
}

fn renderDoubledList() !void {
    const double_len = "{% set ns = namespace(xs=[1]) %}{% for i in range(63) %}{% set ns.xs = ns.xs + ns.xs %}{% endfor %}{{ ns.xs | length }}";
    try rendered(double_len, .{ .bytes = 8 << 20 }, "", "needs more than 8 MiB");
}

test "security: list doubling is held to the render byte cap and concatenated list multiplication stays exact" {
    const isolate = @import("sys").isolate;
    try std.testing.expectEqual(isolate.Outcome.passed, try isolate.run(renderDoubledList, .{}));
    const double_eq = "{% set ns = namespace(a=[1], b=[1]) %}{% for i in range(20) %}{% set ns.a = ns.a + ns.a %}{% set ns.b = ns.b + ns.b %}{% endfor %}{{ ns.a == ns.b }}";
    try rendered(double_eq, .{ .bytes = 8 << 20 }, "", "needs more than 8 MiB");
    try rendered("{{ (([1] + [2]) * 3) | join(',') }}|{{ (([1, 2, 3][0:2]) * 2) | join(',') }}|{{ (([] + []) * 1000000000000000000) | length }}", null, "1,2,1,2,1,2|1,2,1,2|0", null);
    try rendered("{{ ('a' * 1000000000000) | length }}", .{ .bytes = 8 << 20 }, "", "needs more than 8 MiB");
    try rendered("{{ ([1] * 1000000000000) | length }}", .{ .bytes = 8 << 20 }, "", "needs more than 8 MiB");
}

test "security: unique deduplicates scalars linearly and counts fallback tuple steps against the budget" {
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const d = arena.allocator();
    try rendered("{{ [1, true, 1.0, 0, false, 0.0, 'a', 'A', 'b', none, none] | unique | list }}", null, "[1, 0, 'a', 'b', None]", null);
    var tuples = std.json.Array.init(d);
    for (0..400) |i| {
        var item = std.json.Array.init(d);
        try item.append(.{ .integer = @intCast(i) });
        try tuples.append(.{ .array = item });
    }
    var t = try template.compile(a, "{% set ns = namespace(ts=[]) %}{% for m in messages %}{% set ns.ts = ns.ts + [(m[0],)] %}{% endfor %}{{ ns.ts | unique | list | length }}", null);
    defer t.deinit();
    t.limits.steps = 20_000;
    var diag = template.Diag{};
    defer if (diag.msg.len > 0) a.free(diag.msg);
    try std.testing.expectError(error.TemplateFailed, template.render(a, &t, .{ .array = tuples }, .null, .null, true, &diag));
    try std.testing.expect(std.mem.indexOf(u8, diag.msg, "ran more than 20000 steps") != null);
}

test "security: rsplit and list provenance stay linear and exact on large inputs" {
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const d = arena.allocator();
    var text: std.ArrayList(u8) = .empty;
    for (0..4000) |i| {
        if (i > 0) try text.appendSlice(d, "  ");
        try text.appendSlice(d, "éa");
    }
    var ctx: std.json.ObjectMap = .empty;
    try ctx.put(d, "s", .{ .string = text.items });
    const out = try template.renderChat(a, "{{ s.rsplit() == s.split() }}|{{ s.rsplit(none, 2) | join(',') }}", .null, .null, .{ .object = ctx }, false, null);
    defer a.free(out);
    try std.testing.expect(std.mem.startsWith(u8, out, "True|"));
    try std.testing.expect(std.mem.endsWith(u8, out, ",éa,éa"));
    var msgs = std.json.Array.init(d);
    for (0..3000) |i| try msgs.append(.{ .integer = @intCast(i) });
    var t = try template.compile(a, "{% set ns = namespace(xs=[]) %}{% for m in messages %}{% set ns.xs = ns.xs + [m] %}{% endfor %}{{ ns.xs | tojson | length }}", null);
    defer t.deinit();
    const prov = try template.renderProvenance(a, &t, .{ .array = msgs }, .null, .null, false, null);
    defer a.free(prov.s);
    defer a.free(prov.spans);
    try std.testing.expect(prov.s.len > 0);
}

test "security: a macro's defaults and a chain of maps stop at the recursion limit, and the stack never overflows" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const deep = "recursion depth exceeded|of stack deep";
    // a default that calls its own macro recursed before the depth was counted: no body ever ran to count it
    try rendered("{% macro f(a=f()) %}{% endmacro %}{{ f() }}", null, "", deep);
    try rendered("{% macro f(a=f()) %}{% endmacro %}{{ f() }}", .{ .stack = 256 << 10 }, "", "recursion depth exceeded|256 KiB of stack deep");
    try rendered("{% macro g() %}x{% endmacro %}{% macro f(a=g()) %}{{ a }}{% endmacro %}{{ f() }}", null, "x", null);
    try rendered("{% macro f(n, s='.') %}{% if n > 0 %}{{ f(n - 1) }}{% else %}{{ s }}{% endif %}{% endmacro %}{{ f(50) }}", null, ".", null);
    // each map applies the next as its filter, one level a name: past the limit the innermost is a failed generator
    const chain = try nested(a, "{{ 'a' | map(", "'map', ", 100_000, "'upper'", "", ") | list }}");
    try rendered(chain, null, "", deep ++ "|printing a generator is not supported");
    try rendered("{{ 'ab' | map('map', 'upper') | map('list') | list }}", null, "[['A'], ['B']]", null);
}

test "security: a template that is not valid UTF-8 is refused before it is lexed" {
    try refused("{{ '\xff' }}", "not valid UTF-8");
    try refused("abc\xe2\x82", "not valid UTF-8");
    try refused("{% if x %}\xed\xa0\x80{% endif %}", "not valid UTF-8");
    try rendered("{{ 'caf\xc3\xa9' | upper }}", null, "CAF\xc3\x89", null);
}
