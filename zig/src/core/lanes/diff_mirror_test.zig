//! Unit tests for lazy unified-diff context (' ') and deleted ('-') shadow copy proposals.
const std = @import("std");
const Allocator = std.mem.Allocator;
const proposer = @import("proposer.zig");
const SuffixLookup = proposer.SuffixLookup;

/// Deterministic BPE-like codec where newline+prefix pairs tokenize differently from raw newlines.
const DiffCodec = struct {
    encode_calls: usize = 0,

    fn codec(c: *DiffCodec) proposer.TextCodec {
        return .{ .ctx = c, .decode = decodeFn, .encode = encodeFn };
    }

    fn encodeRaw(a: Allocator, text: []const u8) ![]u32 {
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(a);
        var i: usize = 0;
        while (i < text.len) {
            if (i + 1 < text.len and text[i] == '\n' and text[i + 1] == ' ') {
                try out.append(a, 700);
                i += 2;
            } else if (i + 1 < text.len and text[i] == '\n' and text[i + 1] == '-') {
                try out.append(a, 701);
                i += 2;
            } else if (i + 1 < text.len and text[i] == '\n' and text[i + 1] == '+') {
                try out.append(a, 702);
                i += 2;
            } else if (i + 2 < text.len and std.mem.eql(u8, text[i .. i + 3], "\nfn")) {
                try out.append(a, 703);
                i += 3;
            } else {
                try out.append(a, text[i]);
                i += 1;
            }
        }
        return out.toOwnedSlice(a);
    }

    fn encodeFn(ctx: *anyopaque, a: Allocator, text: []const u8) anyerror![]u32 {
        const c: *DiffCodec = @ptrCast(@alignCast(ctx));
        c.encode_calls += 1;
        return encodeRaw(a, text);
    }

    fn decodeFn(_: *anyopaque, a: Allocator, ids: []const u32) anyerror![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);
        for (ids) |id| {
            switch (id) {
                700 => try out.appendSlice(a, "\n "),
                701 => try out.appendSlice(a, "\n-"),
                702 => try out.appendSlice(a, "\n+"),
                703 => try out.appendSlice(a, "\nfn"),
                else => try out.append(a, @intCast(id)),
            }
        }
        return out.toOwnedSlice(a);
    }
};

test "unified diff @@ cue recovers both context and deleted lines across newlines" {
    const gpa = std.testing.allocator;
    const prompt_text = "const a = 1;\nfn keep() {}\nconst b = 2;\n";
    const prompt_ids = try DiffCodec.encodeRaw(gpa, prompt_text);
    defer gpa.free(prompt_ids);
    const reply_ctx = try DiffCodec.encodeRaw(gpa, "@@ -1,3 +1,3 @@\n const a = 1;\n fn ");
    defer gpa.free(reply_ctx);
    const want_ctx = try DiffCodec.encodeRaw(gpa, "keep() {}\n const");
    defer gpa.free(want_ctx);
    const hist_ctx = try std.mem.concat(gpa, u32, &.{ prompt_ids, reply_ctx });
    defer gpa.free(hist_ctx);

    var raw_only = try SuffixLookup.init(gpa, .{ .ngram = 3, .min_match = 6 });
    defer raw_only.deinit();
    try std.testing.expectEqual(@as(usize, 0), (try raw_only.propose(hist_ctx, @intCast(want_ctx.len))).len);

    var dc: DiffCodec = .{};
    var dual = try SuffixLookup.init(gpa, .{ .ngram = 3, .min_match = 6, .codec = dc.codec(), .prompt_len = prompt_ids.len });
    defer dual.deinit();
    const got_ctx = try dual.propose(hist_ctx, @intCast(want_ctx.len));
    try std.testing.expect(dual.diff.built);
    try std.testing.expectEqual(@as(usize, 2), dc.encode_calls);
    try std.testing.expectEqualSlices(u32, want_ctx, got_ctx);
    try std.testing.expect(dual.last_end <= prompt_ids.len);

    const reply_del = try DiffCodec.encodeRaw(gpa, "@@ -1,3 +1,3 @@\n-const a = 1;\n-fn ");
    defer gpa.free(reply_del);
    const want_del = try DiffCodec.encodeRaw(gpa, "keep() {}\n-const");
    defer gpa.free(want_del);
    const hist_del = try std.mem.concat(gpa, u32, &.{ prompt_ids, reply_del });
    defer gpa.free(hist_del);
    const got_del = try dual.propose(hist_del, @intCast(want_del.len));
    try std.testing.expectEqualSlices(u32, want_del, got_del);
}

test "diff header pair --- and +++ triggers diff mirror even when split across tokens" {
    const gpa = std.testing.allocator;
    const prompt_text = "alpha = 1;\nbeta_value = 2;\n";
    const prompt_ids = try DiffCodec.encodeRaw(gpa, prompt_text);
    defer gpa.free(prompt_ids);
    const hdr1 = try DiffCodec.encodeRaw(gpa, "--- a/f.zig\n");
    defer gpa.free(hdr1);
    const hdr2 = try DiffCodec.encodeRaw(gpa, "+++ b/f.zig\n alpha = 1;\n ");
    defer gpa.free(hdr2);
    const h1 = try std.mem.concat(gpa, u32, &.{ prompt_ids, hdr1 });
    defer gpa.free(h1);
    const h2 = try std.mem.concat(gpa, u32, &.{ h1, hdr2 });
    defer gpa.free(h2);

    var dc: DiffCodec = .{};
    var dual = try SuffixLookup.init(gpa, .{ .ngram = 3, .min_match = 6, .codec = dc.codec(), .prompt_len = prompt_ids.len });
    defer dual.deinit();
    _ = try dual.propose(h1, 6);
    try std.testing.expect(!dual.diff.built);
    const got = try dual.propose(h2, 10);
    try std.testing.expect(dual.diff.built);
    try std.testing.expectEqualSlices(u32, &.{ 'b', 'e', 't', 'a', '_', 'v', 'a', 'l', 'u', 'e' }, got);
}

test "bare markdown horizontal rule --- does not trigger diff mirror" {
    const gpa = std.testing.allocator;
    const prompt_text = "fn hello() {}\nfn world() {}\n";
    const prompt_ids = try DiffCodec.encodeRaw(gpa, prompt_text);
    defer gpa.free(prompt_ids);
    const reply_md = try DiffCodec.encodeRaw(gpa, "Summary\n---\nNo diff here, just a markdown section divider.\n");
    defer gpa.free(reply_md);
    const history = try std.mem.concat(gpa, u32, &.{ prompt_ids, reply_md });
    defer gpa.free(history);

    var dc: DiffCodec = .{};
    var dual = try SuffixLookup.init(gpa, .{ .ngram = 3, .min_match = 6, .codec = dc.codec(), .prompt_len = prompt_ids.len });
    defer dual.deinit();
    _ = try dual.propose(history, 8);
    try std.testing.expect(!dual.diff.built);
    try std.testing.expectEqual(@as(usize, 0), dc.encode_calls);
}

test "diff mirror silence tracker is independent of raw and recovers after silence_rounds" {
    const gpa = std.testing.allocator;
    const prompt_text = "const m = 1;\nfn next_line() {}\n";
    const prompt_ids = try DiffCodec.encodeRaw(gpa, prompt_text);
    defer gpa.free(prompt_ids);
    const reply_ids = try DiffCodec.encodeRaw(gpa, "@@ -1,2 +1,2 @@\n const m = 1;\n fn ");
    defer gpa.free(reply_ids);
    const history = try std.mem.concat(gpa, u32, &.{ prompt_ids, reply_ids });
    defer gpa.free(history);

    var dc: DiffCodec = .{};
    var dual = try SuffixLookup.init(gpa, .{ .ngram = 3, .min_match = 6, .silence_rounds = 2, .window = 2, .codec = dc.codec(), .prompt_len = prompt_ids.len });
    defer dual.deinit();
    try dual.observe(4, 0);
    try dual.observe(4, 0);
    try std.testing.expectEqual(@as(i64, 2), dual.silent_for);
    const got = try dual.propose(history, 4);
    try std.testing.expectEqualSlices(u32, &.{ 'n', 'e', 'x', 't' }, got);
    try dual.observe(4, 0);
    try dual.observe(4, 0);
    try std.testing.expectEqual(@as(usize, 0), (try dual.propose(history, 4)).len);
    try std.testing.expectEqual(@as(usize, 0), (try dual.propose(history, 4)).len);
    try std.testing.expectEqualSlices(u32, &.{ 'n', 'e', 'x', 't' }, try dual.propose(history, 4));
}

const ascii_table = blk: {
    var t: [128]u8 = undefined;
    for (&t, 0..) |*c, i| c.* = @intCast(i);
    break :blk t;
};

test "piece fast-path detects byte-level BPE Ċ- and Ċ+ cues with zero decode calls on prose" {
    const gpa = std.testing.allocator;
    const BpePieceCodec = struct {
        decode_calls: usize = 0,
        fn codec(c: *@This()) proposer.TextCodec {
            return .{ .ctx = c, .decode = dec, .encode = enc, .piece = pieceFn };
        }
        fn pieceFn(_: *anyopaque, id: u32) ?[]const u8 {
            return switch (id) {
                700 => "\xc4\x8a\xc4\xa0",
                701 => "\xc4\x8a-",
                702 => "\xc4\x8a+",
                else => if (id < 128) ascii_table[id .. id + 1] else null,
            };
        }
        fn dec(ctx: *anyopaque, a: Allocator, ids: []const u32) anyerror![]u8 {
            const c: *@This() = @ptrCast(@alignCast(ctx));
            c.decode_calls += 1;
            return DiffCodec.decodeFn(ctx, a, ids);
        }
        fn enc(_: *anyopaque, a: Allocator, text: []const u8) anyerror![]u32 {
            return DiffCodec.encodeRaw(a, text);
        }
    };
    const prompt_ids = try DiffCodec.encodeRaw(gpa, "const v = 1;\nfn keep_bpe() {}\n");
    defer gpa.free(prompt_ids);
    const prose_ids = try DiffCodec.encodeRaw(gpa, "Summary\n---\nPlain prose.\n");
    defer gpa.free(prose_ids);
    const h_prose = try std.mem.concat(gpa, u32, &.{ prompt_ids, prose_ids });
    defer gpa.free(h_prose);

    var bc: BpePieceCodec = .{};
    var dual = try SuffixLookup.init(gpa, .{ .ngram = 3, .min_match = 6, .codec = bc.codec(), .prompt_len = prompt_ids.len });
    defer dual.deinit();
    _ = try dual.propose(h_prose, 8);
    try std.testing.expect(!dual.diff.built);
    try std.testing.expectEqual(@as(usize, 0), bc.decode_calls);

    const diff_ids = try DiffCodec.encodeRaw(gpa, "\n-const v = 1;\n+const v = 2;\n-const v = 1;\n-fn ");
    defer gpa.free(diff_ids);
    const h_diff = try std.mem.concat(gpa, u32, &.{ h_prose, diff_ids });
    defer gpa.free(h_diff);
    const got = try dual.propose(h_diff, 8);
    try std.testing.expect(dual.diff.built);
    try std.testing.expectEqual(@as(usize, 1), bc.decode_calls);
    try std.testing.expectEqualSlices(u32, &.{ 'k', 'e', 'e', 'p', '_', 'b', 'p', 'e' }, got);
}
