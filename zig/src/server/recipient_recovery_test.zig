//! Malformed ATEM invoke openers in recipient replies recover when an offered tool or recipient is unambiguous.
const std = @import("std");
const server = @import("root.zig");
const json = server.json;
const recipient_reply = @import("recipient_reply.zig");
const tool_parse = @import("tool_parse.zig");
const harness = @import("recipient_reply_test.zig");

const ask = "{\"model\":\"test-model\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}]";
const weather = ",\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\"," ++
    "\"parameters\":{\"type\":\"object\",\"properties\":" ++
    "{\"city\":{\"type\":\"string\"},\"days\":{\"type\":\"integer\"}}}}}]";

test "recipient replies: stuttered invoke opener recovers in call and inline messages" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try json.parse(a, weather[",\"tools\":".len..])).ok.array;
    const stutter = "<atem:function_calls>\n<atem:invoke name:invoke name=\"get_weather\">\n" ++
        "<atem:parameter name=\"city\">Oslo</atem:parameter>\n" ++
        "<atem:parameter name=\"days\">2</atem:parameter>\n" ++
        "</atem:invoke>\n</atem:function_calls>";
    const raw = (try recipient_reply.calls(a, stutter, "get_weather", tools, .ended)) orelse
        return error.TestUnexpectedResult;
    const parsed = try tool_parse.parse(a, raw, tools, null);
    const fn_obj = parsed.calls.?[0].get("function").?;
    try std.testing.expectEqualStrings("get_weather", fn_obj.strField("name").?);
    try std.testing.expectEqualStrings("{\"city\":\"Oslo\",\"days\":2}", fn_obj.strField("arguments").?);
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
    const damaged = "<atem:function_calls>\n" ++
        "<atem:invoke namexample_tool_name_1\">get_weather</atem:parameter>\n" ++
        "<atem:parameter name=\"city\">Oslo</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
    const raw = (try recipient_reply.calls(a, damaged, "get_weather", tools, .ended)) orelse
        return error.TestUnexpectedResult;
    const parsed = try tool_parse.parse(a, raw, tools, null);
    const fn_obj = parsed.calls.?[0].get("function").?;
    try std.testing.expectEqualStrings("get_weather", fn_obj.strField("name").?);
    try std.testing.expectEqualStrings("{\"city\":\"Oslo\"}", fn_obj.strField("arguments").?);
    const damaged_reply = " to=get_weather<|message|>" ++ damaged ++ "<|eot|>";
    var whole = try harness.send(.{}, damaged_reply, 4096, ask ++ weather ++ "}");
    defer whole.deinit();
    var streamed = try harness.send(.{}, damaged_reply, 1, ask ++ weather ++ ",\"stream\":true}");
    defer streamed.deinit();
    for ([_]*const harness.Shown{ &whole, &streamed }) |s| {
        try std.testing.expectEqualStrings("{\"city\":\"Oslo\"}", s.arguments.items);
        try std.testing.expectEqual(@as(usize, 1), s.calls);
    }
    // negative controls: missing '>', trailing unoffered name, missing params, wrong clean tool, inline
    const missing_gt = "<atem:function_calls>\n<atem:invoke name=\"get_weather\"\n" ++
        "<atem:parameter name=\"city\">Oslo</atem:parameter>\n" ++
        "<atem:parameter name=\"days\">2</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
    try std.testing.expect((try recipient_reply.calls(a, missing_gt, "get_weather", tools, .ended)) == null);
    const cut_missing_gt = "<atem:function_calls>\n<atem:invoke name=\"get_weather\"\n" ++
        "<atem:parameter name=\"city\"";
    try std.testing.expect((try recipient_reply.calls(a, cut_missing_gt, "get_weather", tools, .cut)) == null);
    const missing_reply = " to=get_weather<|message|>" ++ missing_gt ++ "<|eot|>";
    var missing_whole = try harness.send(.{}, missing_reply, 4096, ask ++ weather ++ "}");
    defer missing_whole.deinit();
    var missing_stream = try harness.send(.{}, missing_reply, 1, ask ++ weather ++ ",\"stream\":true}");
    defer missing_stream.deinit();
    try std.testing.expectEqual(@as(usize, 0), missing_whole.calls);
    try std.testing.expectEqual(@as(usize, 0), missing_stream.calls);
    const double_unoffered = "<atem:function_calls>\n<atem:invoke name=\"get_weather\" name=\"get_time\">\n" ++
        "<atem:parameter name=\"city\">Oslo</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
    try std.testing.expect((try recipient_reply.calls(a, double_unoffered, "get_weather", tools, .ended)) == null);
    const no_params = "<atem:function_calls>\n<atem:invoke namexample</atem:parameter>\n" ++
        "</atem:invoke>\n</atem:function_calls>";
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
    const bare = "<atem:invoke name=\"get_weather\">\n" ++
        "<atem:parameter name=\"city\">Oslo</atem:parameter>\n</atem:invoke>";
    const bare_stutter = "<atem:invoke name:invoke name=\"get_weather\">\n" ++
        "<atem:parameter name=\"city\">Oslo</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
    inline for ([_][]const u8{ bare, bare_stutter }) |body| {
        const raw = (try recipient_reply.calls(a, body, "get_weather", tools, .ended)) orelse
            return error.TestUnexpectedResult;
        const parsed = try tool_parse.parse(a, raw, tools, null);
        const fn_obj = parsed.calls.?[0].get("function").?;
        try std.testing.expectEqualStrings("get_weather", fn_obj.strField("name").?);
        try std.testing.expectEqualStrings("{\"city\":\"Oslo\"}", fn_obj.strField("arguments").?);
        const reply = " to=get_weather<|message|>" ++ body ++ "<|eot|>";
        var whole = try harness.send(.{}, reply, 4096, ask ++ weather ++ "}");
        defer whole.deinit();
        var streamed = try harness.send(.{}, reply, 1, ask ++ weather ++ ",\"stream\":true}");
        defer streamed.deinit();
        for ([_]*const harness.Shown{ &whole, &streamed }) |s| {
            try std.testing.expectEqualStrings("{\"city\":\"Oslo\"}", s.arguments.items);
            try std.testing.expectEqual(@as(usize, 1), s.calls);
        }
    }
    try std.testing.expect((try recipient_reply.calls(a, bare, "", tools, .ended)) == null);
}
