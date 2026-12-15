//! Unit tests for lazy dual raw + JSON-escaped suffix copy proposals.
const std = @import("std");
const Allocator = std.mem.Allocator;
const proposer = @import("proposer.zig");
const json_copy = @import("json_copy.zig");
const SuffixLookup = proposer.SuffixLookup;

/// Deterministic BPE-like test codec where JSON escapes (`\n`, `\"`) tokenize into distinct IDs from raw bytes.
const SplitCodec = struct {
    encode_calls: usize = 0,

    fn codec(c: *SplitCodec) proposer.TextCodec {
        return .{ .ctx = c, .decode = decodeFn, .encode = encodeFn };
    }

    fn encodeRaw(a: Allocator, text: []const u8) ![]u32 {
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(a);
        var i: usize = 0;
        while (i < text.len) {
            if (i + 1 < text.len and text[i] == '\\' and text[i + 1] == 'n') {
                try out.append(a, 500);
                i += 2;
            } else if (i + 1 < text.len and text[i] == '\\' and text[i + 1] == '"') {
                try out.append(a, 501);
                i += 2;
            } else if (i + 1 < text.len and text[i] == '\\' and text[i + 1] == '\\') {
                try out.append(a, 502);
                i += 2;
            } else if (i + 2 < text.len and std.mem.eql(u8, text[i .. i + 3], "\nfn")) {
                try out.append(a, 600);
                i += 3;
            } else {
                try out.append(a, text[i]);
                i += 1;
            }
        }
        return out.toOwnedSlice(a);
    }

    fn encodeFn(ctx: *anyopaque, a: Allocator, text: []const u8) anyerror![]u32 {
        const c: *SplitCodec = @ptrCast(@alignCast(ctx));
        c.encode_calls += 1;
        return encodeRaw(a, text);
    }

    fn decodeFn(_: *anyopaque, a: Allocator, ids: []const u32) anyerror![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);
        for (ids) |id| {
            switch (id) {
                500 => try out.appendSlice(a, "\\n"),
                501 => try out.appendSlice(a, "\\\""),
                502 => try out.appendSlice(a, "\\\\"),
                600 => try out.appendSlice(a, "\nfn"),
                else => try out.append(a, @intCast(id)),
            }
        }
        return out.toOwnedSlice(a);
    }
};

test "jsonEscape escapes quotes, backslashes, newlines, carriage returns and tabs" {
    const gpa = std.testing.allocator;
    const got = try json_copy.jsonEscape(gpa, "a=\"b\\c\"\r\n\td");
    defer gpa.free(got);
    try std.testing.expectEqualStrings("a=\\\"b\\\\c\\\"\\r\\n\\td", got);
}

test "json shadow copy recovers tokens across BPE JSON-escape boundary splits" {
    const gpa = std.testing.allocator;
    const prompt_text = "const msg = \"hi\";\nfn work() { return 1; }\n";
    const prompt_ids = try SplitCodec.encodeRaw(gpa, prompt_text);
    defer gpa.free(prompt_ids);
    const reply_prefix = try SplitCodec.encodeRaw(gpa, "{\"code\":\"const msg = \\\"hi\\\";\\nfn ");
    defer gpa.free(reply_prefix);
    const expected = try SplitCodec.encodeRaw(gpa, "work() {");
    defer gpa.free(expected);
    const history = try std.mem.concat(gpa, u32, &.{ prompt_ids, reply_prefix });
    defer gpa.free(history);

    var raw_only = try SuffixLookup.init(gpa, .{ .ngram = 3, .min_match = 6 });
    defer raw_only.deinit();
    try std.testing.expectEqual(@as(usize, 0), (try raw_only.propose(history, 8)).len);

    var sc: SplitCodec = .{};
    var dual = try SuffixLookup.init(gpa, .{ .ngram = 3, .min_match = 6, .codec = sc.codec(), .prompt_len = prompt_ids.len });
    defer dual.deinit();
    const got = try dual.propose(history, 8);
    try std.testing.expectEqualSlices(u32, expected, got);
    try std.testing.expect(dual.json.built);
    try std.testing.expectEqual(@as(usize, 1), sc.encode_calls);
    try std.testing.expect(dual.last_end <= prompt_ids.len);
}

test "lazy json trigger never builds shadow index on plain prose or code without JSON escapes" {
    const gpa = std.testing.allocator;
    const prompt_text = "const x = \"abc\";\nfn alpha() { return 42; }\n";
    const prompt_ids = try SplitCodec.encodeRaw(gpa, prompt_text);
    defer gpa.free(prompt_ids);
    const reply_ids = try SplitCodec.encodeRaw(gpa, "Here is a plain summary without escaped quotes or newlines.\n");
    defer gpa.free(reply_ids);
    const history = try std.mem.concat(gpa, u32, &.{ prompt_ids, reply_ids });
    defer gpa.free(history);

    var sc: SplitCodec = .{};
    var dual = try SuffixLookup.init(gpa, .{ .ngram = 3, .min_match = 6, .codec = sc.codec(), .prompt_len = prompt_ids.len });
    defer dual.deinit();
    _ = try dual.propose(history, 8);
    try std.testing.expect(!dual.json.built);
    try std.testing.expectEqual(@as(usize, 0), sc.encode_calls);
}

test "split backslash across adjacent tokens and speculative tail triggers json cue" {
    const gpa = std.testing.allocator;
    const prompt_text = "line1\nfn work_tail_content\n";
    const prompt_ids = try SplitCodec.encodeRaw(gpa, prompt_text);
    defer gpa.free(prompt_ids);
    const reply_start = [_]u32{ '{', '"', 's', '"', ':', '"', 'l', 'i', 'n', 'e', '1', '\\' };
    const history = try std.mem.concat(gpa, u32, &.{ prompt_ids, &reply_start });
    defer gpa.free(history);

    var sc: SplitCodec = .{};
    var dual = try SuffixLookup.init(gpa, .{ .ngram = 3, .min_match = 4, .codec = sc.codec(), .prompt_len = prompt_ids.len });
    defer dual.deinit();
    _ = try dual.propose(history, 4);
    try std.testing.expect(!dual.json.built);
    const tail = [_]u32{ 'n', 'f', 'n', ' ', 'w', 'o', 'r', 'k' };
    const got = try dual.proposeAfter(history, &tail, 5);
    try std.testing.expect(dual.json.built);
    try std.testing.expectEqualSlices(u32, &.{ '_', 't', 'a', 'i', 'l' }, got);
}

test "json shadow silence tracker is independent of raw silence and recovers after silence_rounds" {
    const gpa = std.testing.allocator;
    const prompt_text = "const k = \"v\";\nfn keep() {}\n";
    const prompt_ids = try SplitCodec.encodeRaw(gpa, prompt_text);
    defer gpa.free(prompt_ids);
    const reply_ids = try SplitCodec.encodeRaw(gpa, "{\"x\":\"const k = \\\"v\\\";\\nfn ");
    defer gpa.free(reply_ids);
    const history = try std.mem.concat(gpa, u32, &.{ prompt_ids, reply_ids });
    defer gpa.free(history);

    var sc: SplitCodec = .{};
    var dual = try SuffixLookup.init(gpa, .{ .ngram = 3, .min_match = 6, .silence_rounds = 2, .window = 2, .codec = sc.codec(), .prompt_len = prompt_ids.len });
    defer dual.deinit();
    try dual.observe(4, 0);
    try dual.observe(4, 0);
    try std.testing.expect(dual.silent_for == 2);
    const got = try dual.propose(history, 4);
    try std.testing.expectEqualSlices(u32, &.{ 'k', 'e', 'e', 'p' }, got);
    try dual.observe(4, 0);
    try dual.observe(4, 0);
    try std.testing.expectEqual(@as(usize, 0), (try dual.propose(history, 4)).len);
    try std.testing.expectEqual(@as(usize, 0), (try dual.propose(history, 4)).len);
    try std.testing.expectEqualSlices(u32, &.{ 'k', 'e', 'e', 'p' }, try dual.propose(history, 4));
}

const ascii_table = blk: {
    var t: [128]u8 = undefined;
    for (&t, 0..) |*c, i| c.* = @intCast(i);
    break :blk t;
};

test "piece fast-path scans plain prose with zero decode calls and still triggers on escapes" {
    const gpa = std.testing.allocator;
    const PieceCodec = struct {
        decode_calls: usize = 0,
        fn codec(c: *@This()) proposer.TextCodec {
            return .{ .ctx = c, .decode = dec, .encode = enc, .piece = pieceFn };
        }
        fn pieceFn(_: *anyopaque, id: u32) ?[]const u8 {
            return switch (id) {
                500 => "\\n",
                501 => "\\\"",
                else => if (id < 128) ascii_table[id .. id + 1] else null,
            };
        }
        fn dec(ctx: *anyopaque, a: Allocator, ids: []const u32) anyerror![]u8 {
            const c: *@This() = @ptrCast(@alignCast(ctx));
            c.decode_calls += 1;
            return SplitCodec.decodeFn(ctx, a, ids);
        }
        fn enc(_: *anyopaque, a: Allocator, text: []const u8) anyerror![]u32 {
            return SplitCodec.encodeRaw(a, text);
        }
    };
    const prompt_ids = try SplitCodec.encodeRaw(gpa, "const a = \"x\";\nfn run() {}\n");
    defer gpa.free(prompt_ids);
    const prose_ids = try SplitCodec.encodeRaw(gpa, "Plain prose with zero escapes.\n");
    defer gpa.free(prose_ids);
    const h_prose = try std.mem.concat(gpa, u32, &.{ prompt_ids, prose_ids });
    defer gpa.free(h_prose);

    var pc: PieceCodec = .{};
    var dual = try SuffixLookup.init(gpa, .{ .ngram = 3, .min_match = 6, .codec = pc.codec(), .prompt_len = prompt_ids.len });
    defer dual.deinit();
    _ = try dual.propose(h_prose, 8);
    try std.testing.expect(!dual.json.built);
    try std.testing.expectEqual(@as(usize, 0), pc.decode_calls);

    const json_ids = try SplitCodec.encodeRaw(gpa, "{\"s\":\"const a = \\\"x\\\";\\nfn ");
    defer gpa.free(json_ids);
    const h_json = try std.mem.concat(gpa, u32, &.{ h_prose, json_ids });
    defer gpa.free(h_json);
    const got = try dual.propose(h_json, 4);
    try std.testing.expect(dual.json.built);
    try std.testing.expectEqual(@as(usize, 1), pc.decode_calls);
    try std.testing.expectEqualSlices(u32, &.{ 'r', 'u', 'n', '(' }, got);
}

test "parseNumberedLine accepts tab, arrow, colon-space, pipe and rejects markdown lists" {
    const t = json_copy.parseNumberedLine("   12\tdef foo():").?;
    try std.testing.expectEqual(@as(u32, 12), t.num);
    try std.testing.expectEqualStrings("def foo():", t.body);

    const a = json_copy.parseNumberedLine("  42\xe2\x86\x92    return x + 1").?;
    try std.testing.expectEqual(@as(u32, 42), a.num);
    try std.testing.expectEqualStrings("    return x + 1", a.body);

    const c = json_copy.parseNumberedLine("7: const y = 3;").?;
    try std.testing.expectEqual(@as(u32, 7), c.num);
    try std.testing.expectEqualStrings("const y = 3;", c.body);

    const p = json_copy.parseNumberedLine(" 3| alpha").?;
    try std.testing.expectEqual(@as(u32, 3), p.num);
    try std.testing.expectEqualStrings("alpha", p.body);

    try std.testing.expect(json_copy.parseNumberedLine("1. markdown list") == null);
    try std.testing.expect(json_copy.parseNumberedLine("plain code line") == null);
    try std.testing.expect(json_copy.parseNumberedLine("10:00:00 timestamp") == null);
}

test "json shadow copy strips consecutive numbered tool outputs across arrow and tab runs" {
    const gpa = std.testing.allocator;
    const prompt_text =
        "Tool Read output:\n" ++
        "  10\xe2\x86\x92def calc(x):\n" ++
        "  11\xe2\x86\x92    total = x * 2\n" ++
        "  12\xe2\x86\x92    return total + 1\n" ++
        "End.\n";
    const prompt_ids = try SplitCodec.encodeRaw(gpa, prompt_text);
    defer gpa.free(prompt_ids);
    const reply_prefix = try SplitCodec.encodeRaw(gpa, "{\"old_str\":\"def calc(x):\\n    total = ");
    defer gpa.free(reply_prefix);
    const expected = try SplitCodec.encodeRaw(gpa, "x * 2\\n    return");
    defer gpa.free(expected);
    const history = try std.mem.concat(gpa, u32, &.{ prompt_ids, reply_prefix });
    defer gpa.free(history);

    var sc: SplitCodec = .{};
    var dual = try SuffixLookup.init(gpa, .{ .ngram = 3, .min_match = 6, .codec = sc.codec(), .prompt_len = prompt_ids.len });
    defer dual.deinit();
    const got = try dual.propose(history, @intCast(expected.len));
    try std.testing.expectEqualSlices(u32, expected, got);
    try std.testing.expectEqual(@as(usize, 2), sc.encode_calls);
}

test "json shadow copy ignores short or non-consecutive numbered lines and never crosses segment breaks" {
    const gpa = std.testing.allocator;
    const prompt_text =
        "1. first bullet\n2. second bullet\n3. third bullet\n" ++
        "  1\tonly two\n  2\tlines here\n" ++
        "  10\talpha_line()\n  11\tbeta_line()\n  12\tgamma_end()\n" ++
        "gap\n" ++
        "  1\tdelta_start()\n  2\tepsilon_mid()\n  3\tzeta_end()\n";
    const prompt_ids = try SplitCodec.encodeRaw(gpa, prompt_text);
    defer gpa.free(prompt_ids);
    const reply_prefix = try SplitCodec.encodeRaw(gpa, "{\"s\":\"alpha_line()\\nbeta_line()\\ngamma_");
    defer gpa.free(reply_prefix);
    const expected = try SplitCodec.encodeRaw(gpa, "end()\\n");
    defer gpa.free(expected);
    const history = try std.mem.concat(gpa, u32, &.{ prompt_ids, reply_prefix });
    defer gpa.free(history);

    var sc: SplitCodec = .{};
    var dual = try SuffixLookup.init(gpa, .{ .ngram = 3, .min_match = 6, .codec = sc.codec(), .prompt_len = prompt_ids.len });
    defer dual.deinit();
    const got = try dual.propose(history, 24);
    try std.testing.expectEqualSlices(u32, expected, got);
    for (got) |tok| try std.testing.expect(tok != 0xFFFF_FFFE);
    try std.testing.expectEqual(@as(usize, 3), sc.encode_calls);
}
