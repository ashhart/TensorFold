//! Split differential tests: every chunking of a stream must give the monolithic calls, text and failure.
const std = @import("std");
const asm_ = @import("assembler.zig");
const Assembler = asm_.Assembler;
const Options = asm_.Options;
const Failure = asm_.Failure;
const t = std.testing;
const gpa = t.allocator;

const tags: asm_.Framing = .{ .tagged = .{ .open = "<tool_call>", .close = "</tool_call>" } };
const tagged: Options = .{ .framing = tags };

const Case = struct {
    o: Options = .{},
    input: []const u8,
    names: []const []const u8 = &.{},
    args: []const []const u8 = &.{},
    text: []const u8 = "",
    fail: ?Failure = null,
};

const a_name = "{\"city\":\"Paris\",\"days\":3}";
const a_esc = "{\"text\": \"say \\\"hi\\\" \\\\ back\\\\\\\"slash " ++
    "\\u0041\\u00e9 \\ud83d\\ude00 \\/\\b\\f\\n\\r\\t\"}";
const a_nest = "{\"a\":{\"b\":[[],{},[{\"c\":[-0,1.5e+10,2E-3,0.25,-7]}],true,false,null]},\"d\":\"}]\\\"\"}";
const a_uni = "{\"q\":\"東京 😀 é€ 𝄞\",\"\xe5\xa4\xa9\":\"\\u6771\\u4eac\"}";
const a_ws = "{ \"k\" : [ 1 , 2 ] ,\n\t\"m\" : { } }";
const call_name = "{\"name\":\"get_weather_forecast\",\"arguments\":" ++ a_name ++ "}";
const call_esc = "{\"arguments\":" ++ a_esc ++ ",\"name\":\"echo\\u005fback\"}";
const call_nest = "{\"id\":\"c1\",\"type\":\"function\",\"name\":\"tree\",\"arguments\":" ++ a_nest ++
    ",\"x\":[1,{\"y\":null}]}";
const call_uni = "{ \"name\" : \"天気😀\" , \"arguments\" : " ++ a_uni ++ " }";
const call_ws = "{\"name\":\"spaced\",\"arguments\":" ++ a_ws ++ "}";
const four_names = [_][]const u8{ "get_weather_forecast", "echo_back", "tree", "天気😀" };
const four_args = [_][]const u8{ a_name, a_esc, a_nest, a_uni };

const cases = [_]Case{
    .{ .input = call_name, .names = four_names[0..1], .args = four_args[0..1] },
    .{ .input = call_esc, .names = four_names[1..2], .args = four_args[1..2] },
    .{ .input = call_nest, .names = four_names[2..3], .args = four_args[2..3] },
    .{ .input = call_uni, .names = four_names[3..4], .args = four_args[3..4] },
    .{ .input = " \n" ++ call_ws ++ "\r\n", .names = &.{"spaced"}, .args = &.{a_ws} },
    .{
        .input = "[" ++ call_name ++ ",\n " ++ call_esc ++ " , " ++ call_nest ++ "," ++ call_uni ++ "]",
        .names = &four_names,
        .args = &four_args,
    },
    .{
        .input = call_name ++ "\n" ++ call_esc ++ call_nest ++ " " ++ call_uni,
        .names = &four_names,
        .args = &four_args,
    },
    .{
        .o = tagged,
        .input = "Let me check 😀 <tool_<tool_call>" ++ call_name ++ "</tool_call> then <tool_call>\n[" ++
            call_esc ++ "," ++ call_nest ++ "]\n</tool_call>東京<</tool_call><tool_call>" ++ call_uni ++
            " </tool_call> done <to",
        .names = &four_names,
        .args = &four_args,
        .text = "Let me check 😀 <tool_ then 東京<</tool_call> done <to",
    },
    .{ .o = tagged, .input = "<tool_call>[]</tool_call>no calls", .text = "no calls" },
    .{
        .o = tagged,
        .input = "<tool_call>[] x/tool_call>",
        .fail = .{ .err = error.UnexpectedByte, .offset = 14 },
    },
    .{
        .o = .{ .framing = .{ .tagged = .{ .open = "aXbXc", .close = "!" } } },
        .input = "aXbXXc[]!aXbXc[]!",
        .text = "aXbXXc[]!",
    },
    .{
        .o = .{ .framing = .{ .tagged = .{ .open = "aab", .close = "!" } } },
        .input = "aaab[]!aaaab{\"name\":\"n\",\"arguments\":{}}!aa",
        .names = &.{"n"},
        .args = &.{"{}"},
        .text = "aaaaa",
    },
    .{
        .input = call_name ++ "{\"name\":\"bad\",\"arguments\":{\"s\":\"\\x\"}}",
        .names = four_names[0..1],
        .args = four_args[0..1],
        .fail = .{ .err = error.BadEscape, .offset = call_name.len + 33 },
    },
    .{
        .input = "{\"name\":\"u\",\"arguments\":{\"s\":\"\xe6\x9d\xb1\xe4\xba\"}}",
        .fail = .{ .err = error.InvalidUtf8, .offset = 35 },
    },
    .{
        .input = "[" ++ call_name ++ ",",
        .names = four_names[0..1],
        .args = four_args[0..1],
        .fail = .{ .err = error.Truncated, .offset = call_name.len + 2 },
    },
    .{
        .o = tagged,
        .input = "x <tool_call>" ++ call_name ++ " </tool_cal>",
        .names = four_names[0..1],
        .args = four_args[0..1],
        .text = "x ",
        .fail = .{ .err = error.UnexpectedByte, .offset = 13 + call_name.len + 11 },
    },
};

/// Feeds `input` in chunks of `sizes` (cycled), then finishes. Errors are kept in the assembler's failure.
fn run(o: Options, input: []const u8, sizes: []const usize) !Assembler {
    var a = try Assembler.init(gpa, o);
    var at: usize = 0;
    var i: usize = 0;
    while (at < input.len) : (i += 1) {
        const n = @min(sizes[i % sizes.len], input.len - at);
        a.feed(input[at .. at + n]) catch {};
        at += n;
    }
    a.finish() catch {};
    return a;
}

fn expectSame(want: *const Assembler, got: *const Assembler) !void {
    try t.expectEqual(want.calls.items.len, got.calls.items.len);
    for (want.calls.items, got.calls.items) |w, g| {
        try t.expectEqualStrings(w.name, g.name);
        try t.expectEqualStrings(w.arguments, g.arguments);
    }
    try t.expectEqualStrings(want.text.items, got.text.items);
    try t.expectEqual(want.failure(), got.failure());
}

fn expectCase(c: Case, a: *const Assembler) !void {
    try t.expectEqual(c.fail, a.failure());
    try t.expectEqual(c.names.len, a.calls.items.len);
    for (c.names, c.args, a.calls.items) |n, x, got| {
        try t.expectEqualStrings(n, got.name);
        try t.expectEqualStrings(x, got.arguments);
    }
    try t.expectEqualStrings(c.text, a.text.items);
}

test "monolithic parse of every corpus case matches the expected calls" {
    for (cases) |c| {
        var g = try run(c.o, c.input, &.{c.input.len + 1});
        defer g.deinit();
        try expectCase(c, &g);
    }
}

test "1, 2, 3 and 7 byte feeds and prime cycles equal the monolithic parse" {
    const primes = [_]usize{ 2, 3, 5, 7, 11, 13 };
    const patterns = [_][]const usize{ &.{1}, &.{2}, &.{3}, &.{7}, &primes, &.{ 13, 1, 31, 4, 97 } };
    for (cases) |c| {
        var whole = try run(c.o, c.input, &.{c.input.len});
        defer whole.deinit();
        for (patterns) |p| {
            var g = try run(c.o, c.input, p);
            defer g.deinit();
            try expectSame(&whole, &g);
        }
    }
}

test "every two-way split point equals the monolithic parse" {
    for (cases) |c| {
        var whole = try run(c.o, c.input, &.{c.input.len});
        defer whole.deinit();
        for (0..c.input.len + 1) |k| {
            var g = try Assembler.init(gpa, c.o);
            defer g.deinit();
            g.feed(c.input[0..k]) catch {};
            g.feed(c.input[k..]) catch {};
            g.finish() catch {};
            try expectSame(&whole, &g);
        }
    }
}

test "every three-way split of the four-call array equals the monolithic parse" {
    const c = cases[5];
    var whole = try run(c.o, c.input, &.{c.input.len});
    defer whole.deinit();
    var i: usize = 0;
    while (i <= c.input.len) : (i += 5) {
        for (i..c.input.len + 1) |j| {
            var g = try Assembler.init(gpa, c.o);
            defer g.deinit();
            for ([_][]const u8{ c.input[0..i], c.input[i..j], c.input[j..] }) |piece| g.feed(piece) catch {};
            g.finish() catch {};
            try expectSame(&whole, &g);
        }
    }
}

test "random chunkings with a fixed seed equal the monolithic parse" {
    var prng = std.Random.DefaultPrng.init(0x5eed_41);
    const r = prng.random();
    for (cases) |c| {
        var whole = try run(c.o, c.input, &.{c.input.len});
        defer whole.deinit();
        for (0..200) |_| {
            var sizes: [16]usize = undefined;
            for (&sizes) |*s| s.* = r.intRangeAtMost(usize, 1, 24);
            var g = try run(c.o, c.input, &sizes);
            defer g.deinit();
            try expectSame(&whole, &g);
        }
    }
}

test "pending arguments only ever grow toward the final bytes" {
    const c = cases[7];
    var a = try Assembler.init(gpa, c.o);
    defer a.deinit();
    for (c.input) |b| {
        try a.feed(&.{b});
        const p = a.pending() orelse continue;
        const final = c.args[a.calls.items.len];
        try t.expect(std.mem.startsWith(u8, final, p.arguments));
        if (p.name) |n| try t.expectEqualStrings(c.names[a.calls.items.len], n);
    }
    try a.finish();
    try t.expect(a.pending() == null);
}

test "every prefix either finishes cleanly at a call boundary or is truncated" {
    const c = cases[6];
    const e1 = call_name.len;
    const e2 = e1 + 1 + call_esc.len;
    const e3 = e2 + call_nest.len;
    const ends = [_]usize{ e1, e2, e3, e3 + 1 + call_uni.len };
    for (0..c.input.len + 1) |k| {
        var a = try Assembler.init(gpa, .{});
        defer a.deinit();
        try a.feed(c.input[0..k]);
        var done: usize = 0;
        while (done < ends.len and ends[done] <= k) done += 1;
        const from = if (done == 0) 0 else ends[done - 1];
        const clean = std.mem.trim(u8, c.input[from..k], " \n").len == 0;
        try t.expectEqual(done, a.calls.items.len);
        if (a.finish()) {
            try t.expect(clean);
            for (a.calls.items, 0..) |got, i| try t.expectEqualStrings(c.args[i], got.arguments);
        } else |e| {
            try t.expect(!clean);
            try t.expectEqual(error.Truncated, e);
            try t.expectEqual(Failure{ .err = error.Truncated, .offset = k }, a.failure().?);
        }
    }
}

const head = "{\"name\":\"x\",\"arguments\":";

const Reject = struct { input: []const u8, err: asm_.Error, offset: u64 };

const rejects = [_]Reject{
    .{ .input = head ++ "{\"s\":\"\\ud800x\"}}", .err = error.LoneSurrogate, .offset = 36 },
    .{ .input = head ++ "{\"s\":\"\\udc00\"}}", .err = error.LoneSurrogate, .offset = 35 },
    .{ .input = head ++ "{\"s\":\"\\ud800\\u0041\"}}", .err = error.LoneSurrogate, .offset = 41 },
    .{ .input = head ++ "{\"s\":\"\\ud800\\Udc00\"}}", .err = error.LoneSurrogate, .offset = 37 },
    .{ .input = head ++ "{\"s\":\"\\u12G4\"}}", .err = error.BadEscape, .offset = 34 },
    .{ .input = head ++ "{\"s\":\"\xc0\xaf\"}}", .err = error.InvalidUtf8, .offset = 30 },
    .{ .input = head ++ "{\"s\":\"\xe0\x80\x80\"}}", .err = error.InvalidUtf8, .offset = 31 },
    .{ .input = head ++ "{\"s\":\"\xed\xa0\x80\"}}", .err = error.InvalidUtf8, .offset = 31 },
    .{ .input = head ++ "{\"s\":\"\xf4\x90\x80\x80\"}}", .err = error.InvalidUtf8, .offset = 31 },
    .{ .input = head ++ "{\"s\":\"\xf0\x8f\xbf\xbf\"}}", .err = error.InvalidUtf8, .offset = 31 },
    .{ .input = head ++ "{\"s\":\"\xff\"}}", .err = error.InvalidUtf8, .offset = 30 },
    .{ .input = head ++ "{\"s\":\"a\nb\"}}", .err = error.ControlChar, .offset = 31 },
    .{ .input = head ++ "{\"n\":01}}", .err = error.BadNumber, .offset = 30 },
    .{ .input = head ++ "{\"n\":1.}}", .err = error.BadNumber, .offset = 31 },
    .{ .input = head ++ "{\"n\":-}}", .err = error.BadNumber, .offset = 30 },
    .{ .input = head ++ "{\"n\":1e+}}", .err = error.BadNumber, .offset = 32 },
    .{ .input = head ++ "{\"n\":.5}}", .err = error.UnexpectedByte, .offset = 29 },
    .{ .input = head ++ "{\"n\":tru}}", .err = error.BadLiteral, .offset = 32 },
    .{ .input = head ++ "{\"n\":nulL}}", .err = error.BadLiteral, .offset = 32 },
    .{ .input = head ++ "{\"n\":truex}}", .err = error.UnexpectedByte, .offset = 33 },
    .{ .input = "{\"name\":5,\"arguments\":{}}", .err = error.NameNotString, .offset = 8 },
    .{ .input = "{\"name\":\"\",\"arguments\":{}}", .err = error.EmptyName, .offset = 9 },
    .{ .input = "{\"name\":\"a\\nb\",\"arguments\":{}}", .err = error.BadName, .offset = 11 },
    .{ .input = "{\"name\":\"a\\u001f\",\"arguments\":{}}", .err = error.BadName, .offset = 15 },
    .{ .input = "{\"name\":\"a\x7f\",\"arguments\":{}}", .err = error.BadName, .offset = 10 },
    .{ .input = head ++ "[1]}", .err = error.ArgumentsNotObject, .offset = 24 },
    .{ .input = head ++ "\"{}\"}", .err = error.ArgumentsNotObject, .offset = 24 },
    .{ .input = "{}", .err = error.MissingName, .offset = 1 },
    .{ .input = "{\"arguments\":{}}", .err = error.MissingName, .offset = 15 },
    .{ .input = "{\"name\":\"x\"}", .err = error.MissingArguments, .offset = 11 },
    .{ .input = "{\"name\":\"x\",\"name\":\"y\",\"arguments\":{}}", .err = error.DuplicateKey, .offset = 17 },
    .{ .input = head ++ "{},\"\\u0061rguments\":{}}", .err = error.DuplicateKey, .offset = 42 },
    .{ .input = head ++ "{},}", .err = error.UnexpectedByte, .offset = 27 },
    .{ .input = head ++ "{\"a\":1,}}", .err = error.UnexpectedByte, .offset = 31 },
    .{ .input = head ++ "{\"a\":[1,]}}", .err = error.UnexpectedByte, .offset = 32 },
    .{ .input = head ++ "{\"a\":[1}}", .err = error.UnexpectedByte, .offset = 31 },
    .{ .input = head ++ "{\"a\" 1}}", .err = error.UnexpectedByte, .offset = 29 },
    .{ .input = head ++ "{1:2}}", .err = error.UnexpectedByte, .offset = 25 },
    .{ .input = "{\"name\":\"x\" \"arguments\":{}}", .err = error.UnexpectedByte, .offset = 12 },
    .{ .input = "{name:\"x\"}", .err = error.UnexpectedByte, .offset = 1 },
    .{ .input = "[{\"name\":\"x\",\"arguments\":{}},]", .err = error.UnexpectedByte, .offset = 29 },
    .{ .input = "[{\"name\":\"x\",\"arguments\":{}} {", .err = error.UnexpectedByte, .offset = 29 },
    .{ .input = "[1]", .err = error.UnexpectedByte, .offset = 1 },
    .{ .input = "  x", .err = error.UnexpectedByte, .offset = 2 },
    .{ .input = head ++ "{}}]", .err = error.UnexpectedByte, .offset = 27 },
    .{
        .input = "{\"name\":\"x\",\"arguments_and_then_eighteen\":{}}",
        .err = error.MissingArguments,
        .offset = 44,
    },
};

test "malformed streams fail closed at the same byte under every split" {
    for (rejects) |r| {
        var whole = try run(.{}, r.input, &.{r.input.len});
        defer whole.deinit();
        try t.expectEqual(Failure{ .err = r.err, .offset = r.offset }, whole.failure().?);
        for (0..r.input.len + 1) |k| {
            var g = try Assembler.init(gpa, .{});
            defer g.deinit();
            g.feed(r.input[0..k]) catch {};
            g.feed(r.input[k..]) catch {};
            g.finish() catch {};
            try expectSame(&whole, &g);
        }
        var g = try run(.{}, r.input, &.{1});
        defer g.deinit();
        try expectSame(&whole, &g);
    }
}

test "a failure is sticky for feed and finish" {
    var a = try Assembler.init(gpa, .{});
    defer a.deinit();
    try t.expectError(error.UnexpectedByte, a.feed("{\"name\":\"x\",\"arguments\":{}}?" ++ call_name));
    try t.expectError(error.UnexpectedByte, a.feed(call_name));
    try t.expectError(error.UnexpectedByte, a.finish());
    try t.expectEqual(Failure{ .err = error.UnexpectedByte, .offset = 27 }, a.failure().?);
    try t.expectEqual(@as(usize, 1), a.calls.items.len);
}

test "depth cap counts the arguments object as level 1, in arguments and other keys alike" {
    const o: Options = .{ .max_depth = 4 };
    var ok = try Assembler.init(gpa, o);
    defer ok.deinit();
    try ok.feed("{\"name\":\"d\",\"arguments\":{\"a\":[{\"b\":[]}]}}");
    try ok.finish();
    var deep = try Assembler.init(gpa, o);
    defer deep.deinit();
    try t.expectError(error.DepthExceeded, deep.feed("{\"name\":\"d\",\"arguments\":{\"a\":[{\"b\":[[]]}]}}"));
    try t.expectEqual(@as(u64, 36), deep.failure().?.offset);
    var other = try Assembler.init(gpa, o);
    defer other.deinit();
    try t.expectError(error.DepthExceeded, other.feed("{\"meta\":[[[[[1]]]]],\"name\":\"d\",\"arguments\":{}}"));
    try t.expectEqual(@as(u64, 12), other.failure().?.offset);
}

test "a 100000-deep bracket bomb stops at the default cap without recursion" {
    var a = try Assembler.init(gpa, .{});
    defer a.deinit();
    try a.feed("{\"name\":\"bomb\",\"arguments\":{\"x\":");
    const bomb: [100_000]u8 = @splat('[');
    try t.expectError(error.DepthExceeded, a.feed(&bomb));
    try t.expectEqual(@as(u64, 32 + 63), a.failure().?.offset);
}

test "size caps fail closed at the first byte over the limit" {
    const big = "{\"name\":\"abcd\",\"arguments\":{\"s\":\"0123456789\"}}";
    var n = try Assembler.init(gpa, .{ .max_name_bytes = 3 });
    defer n.deinit();
    try t.expectError(error.NameTooLong, n.feed(big));
    try t.expectEqual(@as(u64, 12), n.failure().?.offset);
    var x = try Assembler.init(gpa, .{ .max_arguments_bytes = 17 });
    defer x.deinit();
    try t.expectError(error.ArgumentsTooLarge, x.feed(big));
    try t.expectEqual(@as(u64, 44), x.failure().?.offset);
    var y = try Assembler.init(gpa, .{ .max_arguments_bytes = 18 });
    defer y.deinit();
    try y.feed(big);
    var c = try Assembler.init(gpa, .{ .max_call_bytes = big.len });
    defer c.deinit();
    try c.feed(big);
    try t.expectError(error.CallTooLarge, c.feed(big[0 .. big.len - 1] ++ " }"));
    try t.expectEqual(@as(u64, 2 * big.len), c.failure().?.offset);
    var b = try Assembler.init(gpa, .{ .max_buffer_bytes = 2 * (4 + 18) });
    defer b.deinit();
    try b.feed(big ++ big);
    try t.expectError(error.BufferExceeded, b.feed(big));
    try t.expectEqual(@as(u64, 2 * big.len + 9), b.failure().?.offset);
    var k = try Assembler.init(gpa, .{ .max_calls = 2 });
    defer k.deinit();
    try t.expectError(error.TooManyCalls, k.feed("[" ++ big ++ "," ++ big ++ "," ++ big ++ "]"));
    try t.expectEqual(@as(u64, 1 + 2 * (big.len + 1)), k.failure().?.offset);
}

test "kept prose counts against the buffer cap, and releaseCompleted frees it" {
    var a = try Assembler.init(gpa, .{ .framing = tags, .max_buffer_bytes = 9 });
    defer a.deinit();
    try a.feed("12345<tool_call>{\"name\":\"ab\",\"arguments\":{}}</tool_call>");
    try t.expectEqual(@as(u64, 9), a.retained);
    try t.expectError(error.BufferExceeded, a.feed("x"));
    var r = try Assembler.init(gpa, .{ .framing = tags, .max_buffer_bytes = 9 });
    defer r.deinit();
    for (0..50) |_| {
        try r.feed("12345<tool_call>{\"name\":\"ab\",\"arguments\":{}}</tool_call>");
        try t.expectEqualStrings("{}", r.calls.items[0].arguments);
        r.releaseCompleted();
        try t.expectEqual(@as(u64, 0), r.retained);
    }
    var quiet = try Assembler.init(gpa, .{ .framing = tags, .keep_text = false, .max_buffer_bytes = 4 });
    defer quiet.deinit();
    try quiet.feed("a long line of prose that is never kept ");
    try quiet.feed("<tool_call>{\"name\":\"ab\",\"arguments\":{}}</tool_call>");
    try quiet.finish();
    try t.expectEqualStrings("", quiet.text.items);
}

const long_tag: [asm_.tag_ceiling + 1]u8 = @splat('a');

test "invalid options are refused" {
    const bad = [_]Options{
        .{ .max_depth = 0 },
        .{ .max_depth = asm_.depth_ceiling + 1 },
        .{ .max_name_bytes = 0 },
        .{ .max_arguments_bytes = 1 },
        .{ .max_calls = 0 },
        .{ .framing = .{ .tagged = .{ .open = "", .close = "x" } } },
        .{ .framing = .{ .tagged = .{ .open = "x", .close = "" } } },
        .{ .framing = .{ .tagged = .{ .open = "x", .close = " y" } } },
        .{ .framing = .{ .tagged = .{ .open = &long_tag, .close = "y" } } },
    };
    for (bad) |o| try t.expectError(error.InvalidOptions, Assembler.init(gpa, o));
    _ = try Assembler.init(gpa, .{ .max_depth = asm_.depth_ceiling });
}

fn feedAllocating(a: std.mem.Allocator, input: []const u8) !void {
    var s = try Assembler.init(a, tagged);
    defer s.deinit();
    for (input) |b| try s.feed(&.{b});
    try s.finish();
    try t.expectEqual(@as(usize, 4), s.calls.items.len);
}

test "every allocation failure returns OutOfMemory and leaks nothing" {
    try t.checkAllAllocationFailures(gpa, feedAllocating, .{cases[7].input});
}
