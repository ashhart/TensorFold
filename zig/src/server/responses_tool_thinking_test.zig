//! Named tool validation and streamed channel ownership use the real request/parser boundaries.
const std = @import("std");
const t = std.testing;
const json = @import("json");
const errors = @import("errors.zig");
const specs = @import("tool_specs.zig");
const translate = @import("responses_translate.zig");

fn value(a: std.mem.Allocator, text: []const u8) !json.Value {
    return (try json.parse(a, text)).ok;
}
const NoHistory = struct {
    pub fn conversation(_: @This(), _: *errors.Cx, _: json.Value) errors.Refused![]json.Value {
        return &.{};
    }
};
test "responses tool/thinking: named tool kinds and namespaces refuse mismatches before any generation" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = try value(a, "[{\"type\":\"function\",\"function\":{\"name\":\"lookup\"}}]");
    for ([_][]const u8{
        "{\"type\":\"unknown\",\"function\":{\"name\":\"lookup\"}}",
        "{\"type\":5,\"function\":{\"name\":\"lookup\"}}",
        "{\"function\":{\"name\":\"lookup\"}}",
        "{\"type\":\"custom\",\"name\":\"lookup\"}",
    }) |raw| {
        var cx: errors.Cx = .{ .a = a };
        try t.expectError(error.Refused, specs.active(&cx, tools, try value(a, raw)));
        try t.expectEqual(@as(u16, 400), cx.status());
    }
    const offered = try value(a, "[{\"type\":\"custom\",\"name\":\"real\",\"function\":{\"name\":\"wrong\"}}]");
    var cx: errors.Cx = .{ .a = a };
    try t.expectError(error.Refused, specs.active(&cx, offered, try value(a, "{\"type\":\"custom\",\"name\":\"wrong\"}")));
    try t.expectEqual(@as(u16, 400), cx.status());
}
test "responses tool/thinking: Responses named selections validate kind and explicit namespace in both policies" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_]bool{ false, true }) |strict| for ([_][]const u8{
        "{\"input\":\"x\",\"tools\":[{\"type\":\"custom\",\"name\":\"lookup\"}],\"tool_choice\":{\"type\":\"function\",\"name\":\"lookup\"}}",
        "{\"input\":\"x\",\"tools\":[{\"type\":\"function\",\"name\":\"lookup\"}],\"tool_choice\":{\"type\":\"function\",\"name\":\"lookup\",\"namespace\":\"wrong\"}}",
        "{\"input\":\"x\",\"tools\":[{\"type\":\"namespace\",\"name\":\"good\",\"description\":\"fixture tools\",\"tools\":[{\"type\":\"function\",\"name\":\"lookup\"}]},{\"type\":\"function\",\"name\":\"lookup\"}],\"tool_choice\":{\"type\":\"function\",\"name\":\"lookup\",\"namespace\":\"wrong\"}}",
    }) |raw| {
        var cx: errors.Cx = .{ .a = a };
        try t.expectError(error.Refused, translate.translateMode(&cx, try value(a, raw), NoHistory{}, strict));
        try t.expectEqual(@as(u16, 400), cx.status());
    };
}
test "responses tool/thinking: invalid named kind and namespace are HTTP 400 before whole or streamed output" {
    const pre = @import("think_split_test.zig");
    const ids = pre.tokensOf("ok") ++ [_]u32{pre.eos};
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    for ([_]bool{ false, true }) |streamed| for ([_][]const u8{
        "{\"type\":\"unknown\",\"function\":{\"name\":\"lookup\"}}",
        "{\"type\":\"function\",\"function\":{\"name\":\"lookup\"},\"namespace\":\"wrong\"}",
    }) |choice| {
        const raw = try std.fmt.allocPrint(arena.allocator(), "{{\"model\":\"test-model\",\"messages\":[{{\"role\":\"user\",\"content\":\"x\"}}],\"stream\":{},\"tools\":[{{\"type\":\"function\",\"function\":{{\"name\":\"lookup\",\"parameters\":{{\"type\":\"object\"}}}}}}],\"tool_choice\":{s}}}", .{ streamed, choice });
        var got = try pre.sendText(&ids, false, raw, .{}, null);
        defer got.deinit();
        try t.expectEqual(@as(u16, 400), got.status);
        try t.expect(std.mem.indexOf(u8, got.body, "tool_choice") != null);
        try t.expectEqual(@as(usize, 0), got.events.items.len);
    };
}

test "responses tool/thinking: valid namespace selectors refuse mismatches and accept the matching child" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_]bool{ false, true }) |strict| {
        const body = try value(a, "{\"input\":\"x\",\"tools\":[{\"type\":\"namespace\",\"name\":\"good\",\"description\":\"fixture tools\",\"tools\":[{\"type\":\"function\",\"name\":\"lookup\"}]},{\"type\":\"function\",\"name\":\"lookup\"}],\"tool_choice\":{\"type\":\"function\",\"name\":\"lookup\",\"namespace\":\"wrong\"}}");
        var refused: errors.Cx = .{ .a = a };
        try t.expectError(error.Refused, translate.translateMode(&refused, body, NoHistory{}, strict));
        try t.expectEqual(@as(u16, 400), refused.status());
        try t.expectEqualStrings("tool_choice namespace does not match the named tool", refused.message);
        try body.get("tool_choice").?.object.put(a, "namespace", .{ .string = "good" });
        var accepted: errors.Cx = .{ .a = a };
        const request = try translate.translateMode(&accepted, body, NoHistory{}, strict);
        const choice = request.chat.get("tool_choice").?;
        try t.expectEqualStrings("good__lookup", choice.get("function").?.strField("name").?);
    }
}
