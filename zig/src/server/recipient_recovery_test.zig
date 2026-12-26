//! Malformed ATEM invoke openers in recipient replies recover when an offered tool or recipient is unambiguous.
const std = @import("std");
const server = @import("root.zig");
const json = server.json;
const recipient_reply = @import("recipient_reply.zig");
const tool_parse = @import("tool_parse.zig");
const harness = @import("recipient_reply_test.zig");

const ask = "{\"model\":\"test-model\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}]";
const weather = ",\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\"," ++
    "\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"},\"days\":{\"type\":\"integer\"}}}}}]";

test "recipient replies: stuttered invoke opener recovers in call and inline messages" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try json.parse(a, weather[",\"tools\":".len..])).ok.array;
    const stutter = "<atem:function_calls>\n<atem:invoke name:invoke name=\"get_weather\">\n" ++
        "<atem:parameter name=\"city\">Oslo</atem:parameter>\n<atem:parameter name=\"days\">2</atem:parameter>\n" ++
        "</atem:invoke>\n</atem:function_calls>";
    const raw = (try recipient_reply.calls(a, stutter, "get_weather", tools, .ended)) orelse return error.TestUnexpectedResult;
    const parsed = try tool_parse.parse(a, raw, tools, null);
    try std.testing.expectEqualStrings("get_weather", parsed.calls.?[0].get("function").?.strField("name").?);
    try std.testing.expectEqualStrings("{\"city\":\"Oslo\",\"days\":2}", parsed.calls.?[0].get("function").?.strField("arguments").?);
    for ([_][]const u8{
        " to=get_weather<|message|>" ++ stutter ++ "<|eot|>",
        " to=user<|message|>Checking now.\n\n" ++ stutter ++ "<|eot|>",
    }) |reply| {
        var whole = try harness.send(.{}, reply, 4096, ask ++ weather ++ "}");
        defer whole.deinit();
        try std.testing.expectEqual(@as(u16, 200), whole.status);
        for ([_]usize{ 1, 7, 4096 }) |stride| {
            var streamed = try harness.send(.{}, reply, stride, ask ++ weather ++ ",\"stream\":true}");
            defer streamed.deinit();
            for ([_]*const harness.Shown{ &whole, &streamed }) |s| {
                try std.testing.expectEqualStrings("{\"city\":\"Oslo\",\"days\":2}", s.arguments.items);
                try std.testing.expectEqual(@as(usize, 1), s.calls);
                try std.testing.expect(std.mem.indexOf(u8, s.content.items, "atem") == null);
            }
        }
    }
}

test "recipient replies: damaged invoke opener falls back to offered recipient only with parameters" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try json.parse(a, weather[",\"tools\":".len..])).ok.array;
    const damaged = "<atem:function_calls>\n<atem:invoke namexample_tool_name_1\">get_weather</atem:parameter>\n" ++
        "<atem:parameter name=\"city\">Oslo</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
    const raw = (try recipient_reply.calls(a, damaged, "get_weather", tools, .ended)) orelse return error.TestUnexpectedResult;
    const parsed = try tool_parse.parse(a, raw, tools, null);
    try std.testing.expectEqualStrings("get_weather", parsed.calls.?[0].get("function").?.strField("name").?);
    try std.testing.expectEqualStrings("{\"city\":\"Oslo\"}", parsed.calls.?[0].get("function").?.strField("arguments").?);
    var whole = try harness.send(.{}, " to=get_weather<|message|>" ++ damaged ++ "<|eot|>", 4096, ask ++ weather ++ "}");
    defer whole.deinit();
    var streamed = try harness.send(.{}, " to=get_weather<|message|>" ++ damaged ++ "<|eot|>", 1, ask ++ weather ++ ",\"stream\":true}");
    defer streamed.deinit();
    for ([_]*const harness.Shown{ &whole, &streamed }) |s| {
        try std.testing.expectEqualStrings("{\"city\":\"Oslo\"}", s.arguments.items);
        try std.testing.expectEqual(@as(usize, 1), s.calls);
    }
    // negative controls: missing parameters, clean unoffered tool, and inline without recipient stay text
    const no_params = "<atem:function_calls>\n<atem:invoke namexample</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
    try std.testing.expect((try recipient_reply.calls(a, no_params, "get_weather", tools, .ended)) == null);
    const wrong_clean = "<atem:function_calls>\n<atem:invoke name=\"get_time\">\n" ++
        "<atem:parameter name=\"city\">Oslo</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
    try std.testing.expect((try recipient_reply.calls(a, wrong_clean, "get_weather", tools, .ended)) == null);
    try std.testing.expect((try recipient_reply.calls(a, damaged, "", tools, .ended)) == null);
}

test "recipient replies: bare invoke omitting function_calls recovers only in call messages" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try json.parse(a, weather[",\"tools\":".len..])).ok.array;
    const bare = "<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Oslo</atem:parameter>\n</atem:invoke>";
    const bare_stutter = "<atem:invoke name:invoke name=\"get_weather\">\n" ++
        "<atem:parameter name=\"city\">Oslo</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
    inline for ([_][]const u8{ bare, bare_stutter }) |body| {
        const raw = (try recipient_reply.calls(a, body, "get_weather", tools, .ended)) orelse return error.TestUnexpectedResult;
        const parsed = try tool_parse.parse(a, raw, tools, null);
        try std.testing.expectEqualStrings("get_weather", parsed.calls.?[0].get("function").?.strField("name").?);
        try std.testing.expectEqualStrings("{\"city\":\"Oslo\"}", parsed.calls.?[0].get("function").?.strField("arguments").?);
        var whole = try harness.send(.{}, " to=get_weather<|message|>" ++ body ++ "<|eot|>", 4096, ask ++ weather ++ "}");
        defer whole.deinit();
        var streamed = try harness.send(.{}, " to=get_weather<|message|>" ++ body ++ "<|eot|>", 1, ask ++ weather ++ ",\"stream\":true}");
        defer streamed.deinit();
        for ([_]*const harness.Shown{ &whole, &streamed }) |s| {
            try std.testing.expectEqualStrings("{\"city\":\"Oslo\"}", s.arguments.items);
            try std.testing.expectEqual(@as(usize, 1), s.calls);
        }
    }
    try std.testing.expect((try recipient_reply.calls(a, bare, "", tools, .ended)) == null);
}
