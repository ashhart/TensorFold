const std = @import("std");
const json = @import("json");
const tool_params = @import("tool_params.zig");
const witness = @import("tool_union_witness.zig");
const stream = @import("tool_stream.zig");
const Streamer = stream.Streamer;
const Policy = stream.Policy;
const Value = json.Value;
const Allocator = std.mem.Allocator;

test "a streamed call its end token left open completes as its closing markup completes it" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try json.parse(a, "[{\"type\":\"function\",\"function\":{\"name\":\"lookup\",\"parameters\":{\"properties\":{\"n\":{\"type\":\"integer\"}}}}}]")).ok.array;
    const open = "<tool_call>\n<function=lookup>\n<parameter=q>\nfast cars\n</parameter>\n<parameter=n>\n5\n</parameter>\n";
    const sent = try sentArguments(a, try streamed(a, tools, &.{open}));
    const ended = try streamed(a, tools, &.{ open, try std.mem.concat(a, u8, &.{ open, try tool_parse.closeCall(a, open, tools) }) });
    const marked = try streamed(a, tools, &.{ open, open ++ "</function>\n</tool_call>" });
    // the arguments sent before the end, closed by closedJson, are the ones the client ends with
    try std.testing.expectEqualStrings((try tool_params.closedJson(a, sent)).?, try sentArguments(a, ended));
    try std.testing.expectEqual(marked.len, ended.len);
    for (marked[1..], ended[1..]) |x, y| try std.testing.expectEqualStrings(try json.stringify(a, x, .{}), try json.stringify(a, y, .{}));
}

test "a streamed call cut inside a value stays open" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try json.parse(a, "[{\"type\":\"function\",\"function\":{\"name\":\"lookup\"}}]")).ok.array;
    const open = "<tool_call>\n<function=lookup>\n<parameter=q>\nfast cars and more";
    try std.testing.expectEqualStrings("", try tool_parse.closeCall(a, open, tools));
    // its opening delta went out and cannot be taken back; what it sent does not close under closedJson
    const sent = try sentArguments(a, try streamed(a, tools, &.{open}));
    try std.testing.expectEqualStrings("{\"q\":\"fast c", sent);
    try std.testing.expect((try tool_params.closedJson(a, sent)) == null);
}

test "a streamed parameter whose schema is a union comes back as the value the model wrote" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for (witness.cases) |c| try std.testing.expectEqualStrings(try canonical(a, c.expected), try canonical(a, try streamedArguments(a, c)));
}

test "a streamed quoted string under a union stays the text the model wrote" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for (witness.quoted_cases) |c| try std.testing.expectEqualStrings(try canonical(a, c.expected), try canonical(a, try streamedArguments(a, c)));
}

test "a streamed parameter whose schema points at a definition comes back as the value the model wrote" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for (witness.ref_cases) |c| try std.testing.expectEqualStrings(try canonical(a, c.expected), try canonical(a, try streamedArguments(a, c)));
}

test "a streamed parameter whose schema combines branches comes back as the value the model wrote" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for (witness.combined_cases) |c| try std.testing.expectEqualStrings(try canonical(a, c.expected), try canonical(a, try streamedArguments(a, c)));
}

test "a streamed parameter whose schema names a number and an integer takes the integer" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for (witness.number_cases) |c| try std.testing.expectEqualStrings(try canonical(a, c.expected), try canonical(a, try streamedArguments(a, c)));
}

test "a streamed parameter whose schema constrains the value with every keyword comes back as the value the model wrote" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for (witness.keyword_cases) |c| try std.testing.expectEqualStrings(try canonical(a, c.expected), try canonical(a, try streamedArguments(a, c)));
}

test "a streamed parameter whose schema points at a definition by pointer comes back as the value the model wrote" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for (witness.pointer_cases) |c| try std.testing.expectEqualStrings(try canonical(a, c.expected), try canonical(a, try streamedArguments(a, c)));
}

test "a streamed parameter whose schema names no kinds constrains nothing" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for (witness.unconstrained_cases) |c| try std.testing.expectEqualStrings(try canonical(a, c.expected), try canonical(a, try streamedArguments(a, c)));
}

/// The arguments the stream gives the client for one case.
fn streamedArguments(a: Allocator, c: witness.Case) ![]const u8 {
    const tools = try witness.toolsWith(a, c.schema, c.defs);
    const deltas = try streamed(a, tools, &.{try witness.reply(a, c.value)});
    return sentArguments(a, deltas);
}

/// The arguments as one canonical JSON text.
fn canonical(a: Allocator, text: []const u8) ![]const u8 {
    return json.stringify(a, (try json.parse(a, text)).ok, .{ .compact = true });
}

test "a one-call reply retains an unoffered call and still hides an unclosed one" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try json.parse(a, "[{\"type\":\"function\",\"function\":{\"name\":\"lookup\"}}]")).ok.array;
    const single: Policy = .{ .single = true };
    const text = "Launching. <tool_call><function=launch><parameter=when>now</function></tool_call>";
    // what attachCalls makes of the reply: the parse, then the policy's content
    const r = try tool_parse.parse(a, text, tools, single.maxCalls());
    try std.testing.expect(r.calls == null);
    try std.testing.expectEqualStrings(text, r.content);
    try std.testing.expectEqualStrings(text, try single.parsedContent(a, r.content));
    try std.testing.expectEqualStrings("Launching. ", try single.parsedContent(a, "Launching. <tool_call>{\"name\""));
    // a stream that sent the prose before the block ends with the block
    try std.testing.expectEqualStrings(text["Launching. ".len..], single.kept(text, "\nLaunching. ").?);
    try std.testing.expect(single.kept("Launching.", "Launching. ") == null);
}

const tool_parse = @import("tool_parse.zig");

/// The deltas one streamer sends while the reply grows through ``texts``.
fn streamed(a: Allocator, tools: []const Value, texts: []const []const u8) Allocator.Error![]Value {
    var s = try Streamer.init(a, tools);
    var out: std.ArrayList(Value) = .empty;
    for (texts) |t| try s.feed(t, &out);
    return out.items;
}

/// The arguments a client joins from streamed deltas.
fn sentArguments(a: Allocator, deltas: []const Value) Allocator.Error![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    for (deltas) |d| for (d.get("tool_calls").?.array) |one| {
        try out.appendSlice(a, one.get("function").?.get("arguments").?.string);
    };
    return out.items;
}

/// (prefix, suffix) of a DSML call around its ``q`` value: ``tool_calls``, and V4.1's spaced ``calls``.
const dsml = [_][2][]const u8{
    .{ "<｜DSML｜tool_calls><｜DSML｜invoke name=\"lookup\"><｜DSML｜parameter name=\"q\" string=\"true\">", "</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>" },
    .{ "<｜DSML｜ calls><｜DSML｜ invoke name=\"lookup\"><｜DSML｜ parameter name=\"q\" string=\"true\">", "</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>" },
};

test "DSML containment survives every byte boundary and preserves adjacent call order" {
    const legacy = "<tool_call><function=lookup></function></tool_call>";
    for (dsml) |sp| for ([_][]const u8{ legacy, "<tool_call><function=lookup></function>" }) |literal| {
        const prefix = sp[0];
        const suffix = sp[1];
        var outer_arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
        defer outer_arena.deinit();
        const outer_a = outer_arena.allocator();
        const text = try std.mem.concat(outer_a, u8, &.{ legacy, prefix, literal, suffix, legacy });
        const expected = try std.mem.concat(outer_a, u8, &.{ "{}{\"q\":", try json.quote(outer_a, literal, .{}), "}{}" });
        for (0..text.len + 1) |boundary| {
            var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
            defer arena.deinit();
            const a = arena.allocator();
            const tools = (try json.parse(a, "[{\"type\":\"function\",\"function\":{\"name\":\"lookup\"}}]")).ok.array;
            var s = try Streamer.init(a, tools);
            var out: std.ArrayList(Value) = .empty;
            try s.feed(text[0..boundary], &out);
            try s.feed(text, &out);
            try s.feed(text, &out);
            var calls: i64 = 0;
            for (out.items) |delta| for (delta.get("tool_calls").?.array) |call| {
                if (call.get("id") == null) continue;
                try std.testing.expectEqual(calls, call.get("index").?.int64().?);
                try std.testing.expectEqualStrings("lookup", call.get("function").?.strField("name").?);
                calls += 1;
            };
            try std.testing.expectEqual(@as(i64, 3), calls);
            try std.testing.expectEqualStrings(expected, try sentArguments(a, out.items));
        }
    };
}

test "an unfinished DSML block streams the call it began, its nested XML as argument text" {
    // the nested XML literal, and the arguments its block's value streams up to the reply's end
    const literals = [_][2][]const u8{
        .{ "<tool_call><function=lookup></function></tool_call>", "{\"q\":\"<tool_call><function=lookup></function></tool_call>" },
        .{ "<tool_call><function=lookup></function>", "{\"q\":\"<tool_call><function=lookup></function>" },
        .{ "<tool_call>{\"name\":\"lookup\",\"arguments\":{}", "{\"q\":\"<tool_call>{\\\"name\\\":\\\"lookup\\\",\\\"arguments\\\":{}" },
    };
    for (dsml) |sp| for (literals) |literal| {
        var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const tools = (try json.parse(a, "[{\"type\":\"function\",\"function\":{\"name\":\"lookup\"}}]")).ok.array;
        const text = try std.mem.concat(a, u8, &.{ sp[0], literal[0] });
        const name_end = std.mem.indexOf(u8, text, "\">").? + 2; // the byte the invoke's name ends on
        var s = try Streamer.init(a, tools);
        var out: std.ArrayList(Value) = .empty;
        var last: usize = 0;
        for (0..text.len + 1) |n| {
            try s.feed(text[0..n], &out);
            // nothing before the name's ``>``, the header at it, then only its arguments' pieces
            if (n <= name_end) try std.testing.expectEqual(@as(usize, @intFromBool(n == name_end)), out.items.len);
            try std.testing.expect(out.items.len >= last); // a longer prefix only ever adds
            last = out.items.len;
        }
        const tail = try tool_parse.closeCall(a, text, tools);
        try std.testing.expectEqualStrings("", tail);
        try s.feed(try std.mem.concat(a, u8, &.{ text, tail }), &out);
        try std.testing.expectEqual(last, out.items.len); // the empty closeCall sends no delta of its own
        // the invoke's header and its value stream; the nested XML is that value's text, never a call of its own
        var headers: usize = 0;
        for (out.items) |delta| for (delta.get("tool_calls").?.array) |call| {
            if (call.get("id") == null) continue;
            try std.testing.expectEqual(@as(i64, @intCast(headers)), call.get("index").?.int64().?);
            try std.testing.expectEqualStrings("lookup", call.get("function").?.strField("name").?);
            headers += 1;
        };
        try std.testing.expectEqual(@as(usize, 1), headers);
        try std.testing.expectEqualStrings(literal[1], try sentArguments(a, out.items));
        try std.testing.expect(s.streamed);
    };
}

test "a malformed DSML block's header stands: its nested XML is argument text and the next call arrives" {
    const legacy = "<tool_call><function=lookup></function></tool_call>";
    inline for (.{ .{ dsml[0][0], "</｜DSML｜parameter></｜DSML｜tool_calls>" }, .{ dsml[1][0], "</｜DSML｜ parameter></｜DSML｜ calls>" } }) |sp| {
        const malformed = sp[0] ++ legacy ++ sp[1];
        const text = malformed ++ legacy;
        var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const tools = (try json.parse(a, "[{\"type\":\"function\",\"function\":{\"name\":\"lookup\"}}]")).ok.array;
        var s = try Streamer.init(a, tools);
        var out: std.ArrayList(Value) = .empty;
        const name_end = std.mem.indexOf(u8, text, "\">").? + 2; // the byte the invoke's name ends on
        var last: usize = 0;
        for (0..text.len + 1) |n| {
            try s.feed(text[0..n], &out);
            // nothing before the name's ``>``, the header at it, then only pieces
            if (n <= name_end) try std.testing.expectEqual(@as(usize, @intFromBool(n == name_end)), out.items.len);
            try std.testing.expect(out.items.len >= last);
            last = out.items.len;
        }
        var calls: usize = 0;
        for (out.items) |delta| for (delta.get("tool_calls").?.array) |call| {
            calls += @intFromBool(call.get("id") != null);
        };
        // the call the block began, then the next one: the nested XML stays the block's argument text
        try std.testing.expectEqual(@as(usize, 2), calls);
        try std.testing.expectEqualStrings("{\"q\":\"<tool_call><function=lookup></function></tool_call>\"{}", try sentArguments(a, out.items));
    }
}

test "text a streamed call's closer did not expect ends the envelope, and the next call still streams" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try json.parse(a, "[{\"type\":\"function\",\"function\":{\"name\":\"lookup\"}}]")).ok.array;
    const first = "<tool_call>\n<function=lookup>\n<parameter=q>\nfast cars\n</parameter>\n</function>";
    const second = "<tool_call>\n<function=lookup>\n<parameter=q>\nslow trains\n</parameter>\n</function>\n</tool_call>";
    // junk before the closer, and no closer at all before the next call, leave the envelope unclosed
    for ([_][]const u8{ "note\n</tool_call>\n", "\n" }) |middle| {
        const deltas = try streamed(a, tools, &.{try std.mem.concat(a, u8, &.{ first, middle, second })});
        var calls: usize = 0;
        for (deltas) |delta| for (delta.get("tool_calls").?.array) |call| {
            calls += @intFromBool(call.get("id") != null);
        };
        try std.testing.expectEqual(@as(usize, 2), calls);
        try std.testing.expectEqualStrings("{\"q\":\"fast cars\"}{\"q\":\"slow trains\"}", try sentArguments(a, deltas));
    }
}

test "junk between a streamed call's parameters ends the envelope, and the next call still streams" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try json.parse(a, "[{\"type\":\"function\",\"function\":{\"name\":\"lookup\"}}]")).ok.array;
    const first = "<tool_call>\n<function=lookup>\n<parameter=q>\nfast cars\n</parameter>\nnote\n<parameter=w>\nlater\n</parameter>\n</function>\n</tool_call>";
    const second = "<tool_call>\n<function=lookup>\n<parameter=q>\nslow trains\n</parameter>\n</function>\n</tool_call>";
    const deltas = try streamed(a, tools, &.{first ++ second});
    var calls: usize = 0;
    for (deltas) |delta| for (delta.get("tool_calls").?.array) |call| {
        calls += @intFromBool(call.get("id") != null);
    };
    try std.testing.expectEqual(@as(usize, 2), calls);
    try std.testing.expectEqualStrings("{\"q\":\"fast cars\"}{\"q\":\"slow trains\"}", try sentArguments(a, deltas));
}

test "same-name functions and customs keep object arguments and raw input in streamed deltas" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try json.parse(a, "[{\"type\":\"function\",\"function\":{\"name\":\"shared\"}},{\"type\":\"custom\",\"name\":\"shared\"},{\"type\":\"custom\",\"name\":\"freeform\"}]")).ok.array;
    const text = "<tool_call>{\"name\":\"shared\",\"arguments\":{\"x\":1}}</tool_call><tool_call>{\"name\":\"shared\",\"arguments\":\" raw\\n{\"}</tool_call>";
    const parsed = try tool_parse.parse(a, text, tools, null);
    try std.testing.expectEqual(@as(usize, 2), parsed.calls.?.len);
    try std.testing.expectEqualStrings("function", parsed.calls.?[0].strField("type").?);
    try std.testing.expectEqualStrings("custom", parsed.calls.?[1].strField("type").?);
    try std.testing.expectEqualStrings(" raw\n{", parsed.calls.?[1].get("custom").?.strField("input").?);
    const batch = try tool_parse.deltas(a, parsed.calls.?);
    try std.testing.expectEqual(@as(usize, 4), batch.len);
    for ([_]usize{ 0, 2 }, 0..) |at, index| {
        const head = batch[at].get("tool_calls").?.array[0];
        try std.testing.expectEqual(@as(i64, @intCast(index)), head.get("index").?.int64().?);
        const piece = batch[at + 1].get("tool_calls").?.array[0];
        if (index == 0) {
            try std.testing.expectEqualStrings("function", head.strField("type").?);
            try std.testing.expect(head.get("custom") == null);
            try std.testing.expectEqualStrings("{\"x\":1}", piece.get("function").?.strField("arguments").?);
        } else {
            try std.testing.expectEqualStrings("custom", head.strField("type").?);
            try std.testing.expectEqualStrings("", head.get("custom").?.strField("input").?);
            try std.testing.expectEqualStrings(" raw\n{", piece.get("custom").?.strField("input").?);
        }
    }
    const malformed = try tool_parse.parse(a, "<tool_call>{\"name\":\"freeform\",\"arguments\":{\"not\":\"raw\"}}</tool_call>", tools, null);
    try std.testing.expect(malformed.calls == null);
    try std.testing.expectEqual(@as(usize, 1), malformed.kept_malformed);
}

test "Mistral rewrites stream every call after prose in order" {
    const mistral = @import("tool_mistral.zig");
    const prose = "Text.";
    const first = "[TOOL_CALLS]lookup[ARGS]{\"q\":\"a long first argument delivered byte by byte\"}";
    const second = "[TOOL_CALLS]lookup[ARGS]{\"q\":\"second\"}";
    const third = "[TOOL_CALLS]lookup[ARGS]{\"q\":\"third\"}";
    const long = "lookup_abcdefghijklmnopqrstuvwxyz_0123456789";
    const bare_head = "lookup[CALL_ID]01234567890123456789012345678901234567890123456789012345678901234567890123456789[A";
    const bare = bare_head ++ "RGS]{\"q\":\"second\"}";
    const long_bare = long ++ "[ARGS]{\"q\":\"second\"}";
    const bare_first = first[mistral.open.len..];
    const short_split = (prose ++ "\n" ++ bare_first ++ bare_head).len;
    const code_prose = prose ++ "\n`" ++ bare ++ "`\n";
    const space = prose ++ "\nlookup call_0123456789ab[ARGS]{\"q\":\"space\"}";
    const draft = prose ++ "\n[TOOL_CALLS]lookup[ARGS]{\"q\":\"first\"}\n";
    const split_suffix = draft ++ long ++ " ca";
    const drafted = split_suffix ++ "ll_0123456789ab[ARGS]{\"q\":\"second\"}";
    const cases = [_]struct { []const u8, usize, usize, usize }{
        .{ prose ++ first, "Text.[TOOL_".len, (prose ++ first).len - 1, 1 },
        .{ prose ++ first ++ second, prose.len, (prose ++ first ++ second).len - 1, 2 },
        .{ prose ++ first ++ second ++ third, prose.len, (prose ++ first).len - 1, 3 },
        .{ "Text [literal] and [TOOL_C prose." ++ first, 6, 6, 1 },
        .{ prose ++ "\n`" ++ first ++ "`" ++ second, prose.len, (prose ++ "\n`" ++ first).len, 1 },
        .{ prose ++ "\n" ++ first[mistral.open.len..], prose.len, (prose ++ "\n" ++ first[mistral.open.len..]).len - 1, 1 },
        .{ prose ++ "\n" ++ bare_first ++ bare, short_split, short_split, 2 },
        .{ prose ++ first ++ long_bare, (prose ++ first).len + 40, (prose ++ first).len + 40, 2 },
        .{ prose ++ first ++ bare, (prose ++ first).len, (prose ++ first ++ bare).len - 1, 2 },
        .{ code_prose ++ bare_first ++ long_bare, prose.len, (code_prose ++ bare_first ++ long_bare).len - 1, 2 },
        .{ prose ++ "\n" ++ bare_first ++ second ++ long_bare, prose.len, (prose ++ "\n" ++ bare_first ++ second ++ long_bare).len - 1, 3 },
        .{ space, 0, space.len - 1, 1 },
        .{ drafted, draft.len, split_suffix.len, 2 },
        .{ "Text. `[TOOL_CALLS]`\nlookup[ARGS]{\"q\":\"second\"}", 0, 0, 1 },
        .{ "Text.\nlookup[ARGS]{\"q\":\"literal [TOOL_CALLS]\"}", 0, 0, 1 },
    };
    for (cases) |case| {
        const text, const start, const stop, const count = case;
        try expectMistralSchedule(text, start, stop, count, long);
        for (0..text.len) |split| try expectMistralSchedule(text, split, split, count, long);
    }
    // Reproduce the three drafted snapshots without intervening feeds.
    try expectMistralScheduleImpl(drafted, &.{ draft.len, split_suffix.len }, 2, long, true);
    try expectMistralScheduleImpl(space, &.{}, 1, long, true);
}

test "Mistral bare pending scan is linear across growing words" {
    const bare = @import("tool_mistral_bare.zig");
    const work = @import("tool_scan_work.zig");
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const tools = (try json.parse(arena.allocator(), "[{\"name\":\"lookup\"}]")).ok.array;
    const prefix = "Text. [TOOL_CALLS]lookup";
    var text: [prefix.len + 8192]u8 = undefined;
    @memcpy(text[0..prefix.len], prefix);
    @memset(text[prefix.len..], 'x');
    const w4, const w8 = counts: {
        var counts: [2]usize = undefined;
        for ([_]usize{ 4096, 8192 }, &counts) |n, *count| {
            work.reset();
            for (1..n + 1) |extra| {
                const end = prefix.len + extra;
                try std.testing.expectEqual(end, bare.pendingStart(text[0..end], tools));
            }
            count.* = work.total();
        }
        break :counts counts;
    };
    try std.testing.expect(w4 > 0 and w8 <= w4 * 9 / 4);
}

fn expectMistralSchedule(text: []const u8, start: usize, stop: usize, count: usize, long: []const u8) !void {
    var ends: [512]usize = undefined;
    for (ends[0 .. stop - start + 1], start..) |*end, i| end.* = i;
    const exact = std.mem.startsWith(u8, text, "Text.\nlookup call_");
    try expectMistralScheduleImpl(text, ends[0 .. stop - start + 1], count, long, exact);
}

fn expectMistralScheduleImpl(text: []const u8, ends: []const usize, count: usize, long: []const u8, exact: bool) !void {
    const mistral = @import("tool_mistral.zig");
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try json.parse(a, try std.fmt.allocPrint(a, "[{{\"type\":\"function\",\"function\":{{\"name\":\"lookup\"}}}},{{\"type\":\"function\",\"function\":{{\"name\":\"{s}\"}}}}]", .{long}))).ok.array;
    var s = try Streamer.init(a, tools);
    var out: std.ArrayList(Value) = .empty;
    var prose_buf: std.ArrayList(u8) = .empty;
    var sent: std.ArrayList(u8) = .empty;
    for (ends) |end| {
        const snapshot = try mistral.rewrite(a, text[0..end], tools, false);
        try s.feed(snapshot, &out);
        try mistralProse(a, snapshot, tools, &prose_buf, &sent);
    }
    const full = try mistral.rewrite(a, text, tools, false);
    try s.feed(full, &out);
    try mistralProse(a, full, tools, &prose_buf, &sent);
    try s.feed(full, &out); // repeating a snapshot must not send calls twice
    const parsed = try tool_parse.parse(a, try mistral.rewrite(a, text, tools, true), tools, null);
    if (exact) {
        try std.testing.expectEqualStrings("Text.", sent.items);
        try std.testing.expectEqualStrings(parsed.content, sent.items);
    } else try std.testing.expect(std.mem.startsWith(u8, parsed.content, sent.items));
    const expected = parsed.calls orelse return error.TestExpectedEqual;
    try std.testing.expectEqual(@as(usize, count), expected.len);
    try std.testing.expectEqual(expected.len * 2, out.items.len);
    for (expected, 0..) |call, index| {
        const head = out.items[index * 2].get("tool_calls").?.array[0];
        try std.testing.expectEqualStrings("function", head.strField("type").?);
        try std.testing.expect(head.strField("id").?.len > 0);
        const args = out.items[index * 2 + 1].get("tool_calls").?.array[0];
        for ([_]Value{ head, args }) |piece| try std.testing.expectEqual(@as(i64, @intCast(index)), piece.get("index").?.int64().?);
        const want = call.get("function").?;
        try std.testing.expectEqualStrings(want.strField("name").?, head.get("function").?.strField("name").?);
        try std.testing.expectEqualStrings(want.strField("arguments").?, args.get("function").?.strField("arguments").?);
    }
}

fn mistralProse(a: Allocator, snapshot: []const u8, tools: []const Value, buf: *std.ArrayList(u8), sent: *std.ArrayList(u8)) !void {
    const text = @import("reply_text.zig");
    const end = @import("tool_mistral_bare.zig").pendingStart(snapshot, tools);
    const visible = try text.hideInto(a, buf, snapshot[0..end], false, true, text.openersOf(text.mistral_markers));
    const shown = text.heldBack(visible, true);
    try std.testing.expect(std.mem.startsWith(u8, shown, sent.items));
    try sent.appendSlice(a, shown[sent.items.len..]);
}

test "Mistral bare pending scan caps a tool-name prefix at 256 bytes and keeps short names held back" {
    const bare = @import("tool_mistral_bare.zig");
    const work = @import("tool_scan_work.zig");
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // A client-supplied name of the form "a a ... a b": every space is a boundary the prefix loop tries.
    const big = try a.alloc(u8, 16 * 1024);
    for (big, 0..) |*ch, i| ch.* = if (i + 1 == big.len) 'b' else if (i % 2 == 0) 'a' else ' ';
    const tools_json = try std.fmt.allocPrint(a, "[{{\"name\":\"lookup\"}},{{\"name\":\"{s}\"}}]", .{big});
    const tools = (try json.parse(a, tools_json)).ok.array;
    const prose = "Text.\n";
    const window = bare.pending_name_bytes;
    // Prose that agrees with the long name up to its last byte: uncapped, each boundary costs a whole compare.
    const near = try std.mem.concat(a, u8, &.{ prose, big[0 .. big.len - 2], "x" });
    work.reset();
    try std.testing.expectEqual(near.len, bare.pendingStart(near, tools));
    try std.testing.expect(work.total() <= near.len + 2 * window * (window + 1));
    // A tail that is the long name's own prefix still reads as its start, within the last 256 bytes.
    const tail = try std.mem.concat(a, u8, &.{ prose, big[0 .. big.len - 1] });
    const start = bare.pendingStart(tail, tools);
    try std.testing.expect(start < tail.len and start >= tail.len - window);
    // Short offered names are held back exactly as before, whatever long names sit beside them.
    for ([_][]const u8{ "l", "look", "lookup", "lookup [CALL_ID]abc" }) |end| {
        const t = try std.mem.concat(a, u8, &.{ prose, end });
        try std.testing.expectEqual(@as(usize, prose.len), bare.pendingStart(t, tools));
        try std.testing.expectEqual(@as(usize, prose.len), bare.pendingStart(t, tools[0..1]));
    }
    try std.testing.expectEqual(@as(usize, "Text.\nlooked".len), bare.pendingStart("Text.\nlooked", tools));
}

test "tool stream: closing tags inside escaped JSON strings and unclosed JSON envelopes recover cleanly byte-by-byte" {
    const parse = @import("tool_parse.zig");
    const open_call = @import("tool_open_call.zig");
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try json.parse(a, "[{\"type\":\"function\",\"function\":{\"name\":\"lookup\",\"parameters\":{\"type\":\"object\",\"properties\":{\"q\":{\"type\":\"string\"}}}}}]")).ok.array;

    const Case = struct {
        text: []const u8,
        want: []const [2][]const u8,
        want_open: bool = false,
        want_open_call: ?usize = null,
    };
    const cases = [_]Case{
        // Closing tags inside JSON string with escaped quotes and trailing backslashes.
        .{
            .text = "<tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"a \\\"</tool_call>\\\" \\\\</function></parameter><|call|></invoke>\\\\\"}}</tool_call>",
            .want = &.{.{ "lookup", "{\"q\":\"a \\\"</tool_call>\\\" \\\\</function></parameter><|call|></invoke>\\\\\"}" }},
        },
        .{
            .text = "<tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"</tool_call>\\\\\"}}</tool_call>",
            .want = &.{.{ "lookup", "{\"q\":\"</tool_call>\\\\\"}" }},
        },
        // Malformed JSON call with unclosed quote + closer followed by valid call 2: never silently drops call 2.
        .{
            .text = "<tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"unclosed}</tool_call>\n<tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"ok\"}}</tool_call>",
            .want = &.{.{ "lookup", "{\"q\":\"ok\"}" }},
        },
        // Malformed JSON call with unclosed quote and no closer followed by valid call 2: recovers call 2 cleanly.
        .{
            .text = "<tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"unclosed}\n<tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"ok\"}}</tool_call>",
            .want = &.{.{ "lookup", "{\"q\":\"ok\"}" }},
        },
        // Unclosed JSON string followed by closer and trailing prose is bounded.
        .{
            .text = "<tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"unclosed}</tool_call> tail",
            .want = &.{},
        },
        // Valid call 1 followed by unclosed JSON call 2: call 1 streams and s.open() is false.
        .{
            .text = "<tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"first\"}}</tool_call>\n<tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"second\"}}",
            .want = &.{.{ "lookup", "{\"q\":\"first\"}" }},
            .want_open_call = 67,
        },
    };

    for (cases) |c| {
        // Whole-reply parser parity.
        const whole = try parse.parse(a, c.text, tools, null);
        const w_calls = whole.calls orelse &.{};
        try std.testing.expectEqual(c.want.len, w_calls.len);
        for (c.want, w_calls) |w, got| {
            try std.testing.expectEqualStrings(w[0], got.get("function").?.strField("name").?);
            try std.testing.expectEqualStrings(w[1], got.get("function").?.strField("arguments").?);
        }
        try std.testing.expectEqual(c.want_open_call, open_call.openCall(c.text));

        // Byte-by-byte streaming parity across chunk splits.
        var s = try Streamer.init(a, tools);
        var out: std.ArrayList(Value) = .empty;
        for (1..c.text.len + 1) |n| try s.feed(c.text[0..n], &out);
        try s.finish(c.text, &out);
        try std.testing.expectEqual(c.want_open, s.open());
        var s_calls: std.ArrayList([2][]const u8) = .empty;
        for (out.items) |d| for (d.get("tool_calls").?.array) |one| {
            const idx: usize = @intCast(one.get("index").?.int64().?);
            const f = one.get("function").?;
            if (idx == s_calls.items.len) try s_calls.append(a, .{ f.strField("name").?, "" });
            s_calls.items[idx][1] = try std.mem.concat(a, u8, &.{ s_calls.items[idx][1], f.strField("arguments") orelse "" });
        };
        try std.testing.expectEqual(c.want.len, s_calls.items.len);
        for (c.want, s_calls.items) |w, got| {
            try std.testing.expectEqualStrings(w[0], got[0]);
            try std.testing.expectEqualStrings(w[1], got[1]);
        }
    }

    // Also verify finishCut() still recovers the trailing unclosed JSON call on max_tokens cut.
    const cut_text = "<tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"first\"}}</tool_call>\n<tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"second\"}}";
    var sc = try Streamer.init(a, tools);
    var cout: std.ArrayList(Value) = .empty;
    for (1..cut_text.len + 1) |n| try sc.feed(cut_text[0..n], &cout);
    try sc.finishCut(cut_text, &cout);
    var c_calls: std.ArrayList([2][]const u8) = .empty;
    for (cout.items) |d| for (d.get("tool_calls").?.array) |one| {
        const idx: usize = @intCast(one.get("index").?.int64().?);
        const f = one.get("function").?;
        if (idx == c_calls.items.len) try c_calls.append(a, .{ f.strField("name").?, "" });
        c_calls.items[idx][1] = try std.mem.concat(a, u8, &.{ c_calls.items[idx][1], f.strField("arguments") orelse "" });
    };
    try std.testing.expectEqual(@as(usize, 2), c_calls.items.len);
    try std.testing.expectEqualStrings("{\"q\":\"second\"}", c_calls.items[1][1]);

    // A closed string's literal opener must not leak across a later unclosed string before a closer.
    const bounds = @import("tool_parse_bounds.zig");
    const reply_code = @import("reply_code.zig");
    var code: reply_code.Scanner = .{};
    const closed_stray = "{\"a\":\"<tool_call>\",\"b\":\"unclosed}</tool_call>";
    const closer_at = std.mem.indexOf(u8, closed_stray, "</tool_call>").?;
    try std.testing.expectEqual(@as(?usize, null), bounds.openedBefore(closed_stray, 0, closer_at, "<tool_call>", true, .json, &code));
}
