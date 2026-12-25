//! recipient_grammar through a real libtfgrammar (zig build test-grammar-tools), a character a token.
const std = @import("std");
const json = @import("json");
const errors = @import("errors.zig");
const grammar = @import("grammar.zig");
const recipient_reply = @import("recipient_reply.zig");
const wrapped = @import("recipient_grammar.zig").wrapped;
const Lib = @import("tool_grammar_xgrammar_test.zig").Lib;

const self = " to=self<|message|>";
const user = " to=user<|message|>";
const next = "<|eom|><|start|>assistant";

fn compile(l: Lib, kind: grammar.Kind, text: []const u8) !*anyopaque {
    var err: [512]u8 = @splat(0);
    return l.f.compile(l.h, @backingInt(kind), text.ptr, text.len, &err, err.len) orelse {
        std.debug.print("compile {s}: {s}\n", .{ text, std.mem.sliceTo(&err, 0) });
        return error.Grammar;
    };
}

const Case = struct { place: recipient_reply.Place = .header, thinking: bool = true, reply: []const u8, ok: bool };

const cases = [_]Case{
    .{ .ok = true, .reply = self ++ "Hm." ++ next ++ user ++ "{\"a\": \"<|eom|> <|start|>\"}" },
    .{ .ok = true, .reply = self ++ "a < b, <|e <|eo <|message|>" ++ next ++ "<|message|>{}" },
    .{ .ok = true, .reply = user ++ "{\"a\": 1}" },
    .{ .ok = true, .reply = "<|message|>{}" },
    .{ .ok = false, .reply = "{\"a\": 1}" },
    .{ .ok = false, .reply = user ++ "Sure: {}" },
    .{ .ok = false, .reply = user ++ "{}<|eom|>" },
    .{ .ok = false, .reply = " to=commentary<|message|>{}" },
    .{ .ok = false, .reply = " to=get_weather<|message|>{}" },
    .{ .ok = false, .reply = self ++ "a<|start|>assistant" ++ user ++ "{}" },
    .{ .ok = false, .reply = self ++ "a<|eot|>b" ++ next ++ user ++ "{}" },
    .{ .ok = false, .reply = self ++ "a" ++ next ++ self ++ "b" ++ next ++ user ++ "{}" },
    .{ .ok = false, .reply = self ++ "a" ++ next },
    .{ .ok = true, .thinking = false, .reply = user ++ "{}" },
    .{ .ok = false, .thinking = false, .reply = self ++ "a" ++ next ++ user ++ "{}" },
    .{ .ok = true, .place = .thought, .reply = "So." ++ next ++ user ++ "{}" },
    .{ .ok = true, .place = .thought, .thinking = false, .reply = next ++ "<|message|>{}" },
    .{ .ok = false, .place = .thought, .reply = "{}" },
};

test "recipient grammar through xgrammar: one thought when thinking is on, the answer's header, then only the value" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const l = try Lib.open(a);
    defer l.f.close(l.h);
    var wrong: usize = 0;
    for (cases) |c| {
        const g = try compile(l, .structural_tag, (try wrapped(a, .{ .kind = .json }, c.place, c.thinking)).?);
        defer l.f.free(g);
        const got = try l.admits(g, c.reply);
        if (got == c.ok) continue;
        std.debug.print("{s} thinking {} {s}: want {}, got {}\n", .{ @tagName(c.place), c.thinking, c.reply, c.ok, got });
        wrong += 1;
    }
    try std.testing.expectEqual(@as(usize, 0), wrong);
}

test "recipient grammar through xgrammar: the value's masks are the request's own grammar's, token for token" {
    const requests = [_]struct { []const u8, []const []const u8 }{
        .{ "{\"response_format\":{\"type\":\"json_object\"}}", &.{ "{}", "{" ++ @as([32]u8, @splat(' ')) ++ "}", "{\"a\": [1, -2.5e3, null, {\"b\": \"c\\n\\u00e9\"}]}" } },
        .{ "{\"guided_json\":{\"type\":\"object\",\"properties\":{\"n\":{\"type\":\"integer\"},\"s\":{\"enum\":[\"x/y\",\"z\"]}},\"required\":[\"n\"]}}", &.{ "{\"n\": 12}", "{ \"n\":0 ,\"s\": \"x/y\" }" } },
        .{ "{\"guided_json\":{\"type\":\"array\",\"items\":{\"type\":\"string\",\"pattern\":\"^[a-c]{2,3}$\"},\"minItems\":1}}", &.{"[\"ab\", \"cab\"]"} },
        .{ "{\"guided_regex\":\"(yes|no) [0-9]{2,4}\"}", &.{ "yes 12", "no 1234" } },
        .{ "{\"guided_choice\":[\"a/b\",\"a \\\"q\\\"\",\"ab\"]}", &.{ "a/b", "a \"q\"", "ab" } },
        .{ "{\"guided_grammar\":\"root ::= item (\\\",\\\" item)*\\nitem ::= [a-c]+\"}", &.{"ab,c,aaa"} },
    };
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const l = try Lib.open(a);
    defer l.f.close(l.h);
    for (requests) |r| {
        var cx: errors.Cx = .{ .a = a };
        const s = (try grammar.spec(&cx, (try json.parse(a, r[0])).ok)).?;
        const alone = try compile(l, s.kind, s.text);
        defer l.f.free(alone);
        const inside = try compile(l, .structural_tag, (try wrapped(a, s, .header, true)).?);
        defer l.f.free(inside);
        for (r[1]) |value| for ([_][]const u8{ user, self ++ "Hm." ++ next ++ user }) |before| {
            const x = l.f.matcher(alone) orelse return error.Matcher;
            defer l.f.matcher_free(x);
            const y = l.f.matcher(inside) orelse return error.Matcher;
            defer l.f.matcher_free(y);
            for (0..before.len) |i| try std.testing.expect(try l.step(y, before[i..][0..1]));
            for (0..value.len) |i| {
                try std.testing.expectEqualSlices(u32, &try l.mask(x), &try l.mask(y));
                try std.testing.expect(try l.step(x, value[i..][0..1]) and try l.step(y, value[i..][0..1]));
            }
            try std.testing.expectEqualSlices(u32, &try l.mask(x), &try l.mask(y));
            try std.testing.expect((try l.mask(y))[0] & 1 != 0); // the value is whole: the reply may stop
        };
    }
}

test "recipient grammar through xgrammar: a structural_tag alone takes the model's messages, a call's included" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const l = try Lib.open(a);
    defer l.f.close(l.h);
    var cx: errors.Cx = .{ .a = a };
    const s = (try grammar.spec(&cx, (try json.parse(a, "{\"response_format\":{\"type\":\"structural_tag\",\"structures\":[{\"begin\":\"<w>\",\"schema\":{\"type\":\"object\"},\"end\":\"</w>\"}]}}")).ok)).?;
    const g = try compile(l, s.kind, s.text);
    defer l.f.free(g);
    const call = " to=get_weather<|message|><atem:function_calls></atem:function_calls>";
    for ([_][]const u8{ self ++ "Hm." ++ next ++ call, user ++ "One moment." ++ next ++ call, user ++ "<w>{\"c\": 1}</w>" }) |reply| {
        try std.testing.expect(try l.admits(g, reply));
    }
    try std.testing.expect(!try l.admits(g, user ++ "<w>c"));
}
