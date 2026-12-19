//! The compiler's byte limit applies after serializing the non-binding tool body.
const std = @import("std");
const lanes = @import("lanes");
const json = @import("json");
const tools = @import("tool_grammar.zig");
const support = @import("tool_required_test.zig");
const fixture = @import("draft_hint_fixture.zig");
const Server = @import("server.zig").Server;
const a = std.testing.allocator;

test "serving draft hint: final ASCII serialization fits at the byte boundary and quietly omits larger bodies" {
    const old = lanes.grammar_fake.install();
    defer _ = lanes.grammar.swapLibrary(old);
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    var g: fixture.Grammar = .{};
    var c = g.compiler();
    var text: support.Text = .{ .form = .xml };
    var stub: support.Stub = .{};
    const srv = try Server.init(a, std.testing.io, stub.engine(), text.text(), .{ .served_name = "m", .model_ids = &.{"m"} }, null);
    defer srv.deinit();
    var cx: @import("errors.zig").Cx = .{ .a = mem };
    const max = @import("grammar.zig").max_text;
    const name = try mem.alloc(u8, 2 * 87000);
    for (0..name.len / 2) |i| @memcpy(name[2 * i ..][0..2], "é");
    const function = try json.newObject(mem);
    try function.put(mem, "name", .{ .string = name });
    const offered: []const json.Value = &.{.{ .object = function }};
    const initial = (try tools.draftHint(srv, &cx, offered, &c)).?;
    initial.free();
    try std.testing.expect(g.source.len < max);
    const padding = max - g.source.len;
    const edge = try mem.alloc(u8, name.len + 4096);
    @memcpy(edge[0..name.len], name);
    @memset(edge[name.len..], 'x');
    try std.testing.expect(padding + 1 <= 4096);
    for ([_]usize{ padding - 1, padding, padding + 1 }) |extra| {
        try function.put(mem, "name", .{ .string = edge[0 .. name.len + extra] });
        try std.testing.expect((try tools.optional(mem, .xml, offered, false, false)).len < max);
        const before = g.compiles;
        const hint = try tools.draftHint(srv, &cx, offered, &c);
        defer if (hint) |h| h.free();
        if (extra > padding) {
            try std.testing.expect(hint == null);
            try std.testing.expectEqual(before, g.compiles);
        } else {
            try std.testing.expect(hint != null);
            try std.testing.expectEqual(max - padding + extra, g.source.len);
            try std.testing.expectEqual(before + 1, g.compiles);
        }
        try std.testing.expectEqual(@as(usize, 0), cx.message.len);
    }
    try std.testing.expectEqual(g.compiles, g.frees);
}

test "security: serving draft hint omits strict tool schemas whose wrapper exceeds JSON nesting" {
    const old = lanes.grammar_fake.install();
    defer _ = lanes.grammar.swapLibrary(old);
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    var g: fixture.Grammar = .{};
    var c = g.compiler();
    var text: support.Text = .{ .form = .xml };
    var stub: support.Stub = .{};
    const srv = try Server.init(a, std.testing.io, stub.engine(), text.text(), .{ .served_name = "m", .model_ids = &.{"m"} }, null);
    defer srv.deinit();
    var cx: @import("errors.zig").Cx = .{ .a = mem };
    var deep = try json.newObject(mem);
    for (0..895) |_| {
        const next = try json.newObject(mem);
        try next.put(mem, "a", .{ .object = deep });
        deep = next;
    }
    const function = try json.newObject(mem);
    try function.put(mem, "name", .{ .string = "nested" });
    try function.put(mem, "strict", .{ .bool = true });
    try function.put(mem, "parameters", .{ .object = deep });
    const offered: []const json.Value = &.{.{ .object = function }};
    const hint = try tools.draftHint(srv, &cx, offered, &c);
    try std.testing.expect(hint == null);
    try std.testing.expectEqual(@as(usize, 0), g.compiles);
    try std.testing.expectEqual(@as(usize, 0), cx.message.len);
}
