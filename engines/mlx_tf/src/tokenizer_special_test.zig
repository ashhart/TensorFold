//! Added-token matching in encode: exact parity with the linear longest-first scan, and empty added tokens.
const std = @import("std");
const Tokenizer = @import("tokenizer.zig").Tokenizer;

fn loadTemp(a: std.mem.Allocator, body: []const u8) !Tokenizer {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = body });
    return Tokenizer.load(a, dir);
}

// The previous encode loop, kept as the exactness reference; it never sees an empty added token here.
fn linearEncode(tok: *const Tokenizer, a: std.mem.Allocator, text: []const u8) ![]u32 {
    var ids: std.ArrayList(u32) = .empty;
    errdefer ids.deinit(a);
    var pos: usize = 0;
    var plain_start: usize = 0;
    while (pos < text.len) {
        var matched: ?@import("tokenizer.zig").SpecialToken = null;
        if (text[pos] == '<' or text[pos] == '[') {
            for (tok.specials.items) |sp| {
                if (std.mem.startsWith(u8, text[pos..], sp.content)) {
                    matched = sp;
                    break;
                }
            }
        }
        if (matched) |sp| {
            if (pos > plain_start) try tok.encodePlain(a, text[plain_start..pos], &ids);
            try ids.append(a, sp.id);
            pos += sp.content.len;
            plain_start = pos;
        } else if (tok.ws_runs.matchAt(text, pos)) |r| {
            if (pos > plain_start) try tok.encodePlain(a, text[plain_start..pos], &ids);
            try ids.append(a, r.id);
            pos += r.len;
            plain_start = pos;
        } else {
            pos += 1;
        }
    }
    if (plain_start < text.len) try tok.encodePlain(a, text[plain_start..], &ids);
    return ids.toOwnedSlice(a);
}

const vocab =
    \\"<": 0, "a": 1, "b": 2, "c": 3, ">": 4, "[": 5, "]": 6, "|": 7, "x": 8, "Ġ": 9, "Ċ": 10
;

const rich_json = "{\"pre_tokenizer\":{\"type\":\"ByteLevel\"},\"model\":{\"type\":\"BPE\",\"vocab\":{" ++ vocab ++
    "},\"merges\":[]},\"added_tokens\":[" ++
    "{\"id\":20,\"content\":\"<\",\"special\":true},{\"id\":21,\"content\":\"<a\",\"special\":true}," ++
    "{\"id\":22,\"content\":\"<ab\",\"special\":true},{\"id\":23,\"content\":\"<ab\",\"special\":true}," ++
    "{\"id\":24,\"content\":\"<abc>\",\"special\":true},{\"id\":25,\"content\":\"[x]\",\"special\":true}," ++
    "{\"id\":26,\"content\":\"<|x|>\",\"special\":true},{\"id\":27,\"content\":\"[\",\"special\":true}," ++
    "{\"id\":28,\"content\":\"ab\",\"special\":false},{\"id\":29,\"content\":\"<|x|>[x]\",\"special\":true}]}";

const empty_json = "{\"pre_tokenizer\":{\"type\":\"ByteLevel\"},\"model\":{\"type\":\"BPE\",\"vocab\":{" ++ vocab ++
    "},\"merges\":[]},\"added_tokens\":[{\"id\":20,\"content\":\"\",\"special\":true}," ++
    "{\"id\":21,\"content\":\"<|x|>\",\"special\":true}]}";

test "special index: an empty added token never matches, so encode ends" {
    const a = std.testing.allocator;
    var tok = try loadTemp(a, empty_json);
    defer tok.deinit();
    var mem: [1 << 16]u8 = undefined;
    var fba = std.heap.FixedBufferAllocator.init(&mem);
    const ids = try tok.encode(fba.allocator(), "a<b[c<|x|>");
    try std.testing.expectEqualSlices(u32, &.{ 1, 0, 2, 5, 3, 21 }, ids);
}

test "special index: longest added token wins and the first of equal contents keeps its id" {
    const a = std.testing.allocator;
    var tok = try loadTemp(a, rich_json);
    defer tok.deinit();
    const ids = try tok.encode(a, "<abc><ab<a<|x|>[x]<|x|>[[x]ab");
    defer a.free(ids);
    try std.testing.expectEqualSlices(u32, &.{ 24, 22, 21, 29, 26, 27, 25, 1, 2 }, ids);
}

test "special index: random texts encode exactly as the linear scan did" {
    const a = std.testing.allocator;
    var tok = try loadTemp(a, rich_json);
    defer tok.deinit();
    const pieces = [_][]const u8{ "<", "<a", "<ab", "<abc>", "[x]", "<|x|>", "[", "ab", "a", "b", "c", ">", "]", "|", "x", " ", "\n" };
    var prng = std.Random.DefaultPrng.init(0x5EC1_A1_2026);
    const rng = prng.random();
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(a);
    for (0..2000) |_| {
        text.clearRetainingCapacity();
        for (0..rng.uintLessThan(usize, 40)) |_| try text.appendSlice(a, pieces[rng.uintLessThan(usize, pieces.len)]);
        const want = try linearEncode(&tok, a, text.items);
        defer a.free(want);
        const got = try tok.encode(a, text.items);
        defer a.free(got);
        try std.testing.expectEqualSlices(u32, want, got);
    }
}

test "special index: thousands of added tokens keep exact matches" {
    const a = std.testing.allocator;
    var body: std.ArrayList(u8) = .empty;
    defer body.deinit(a);
    try body.appendSlice(a, "{\"pre_tokenizer\":{\"type\":\"ByteLevel\"},\"model\":{\"type\":\"BPE\",\"vocab\":{" ++ vocab ++
        "},\"merges\":[]},\"added_tokens\":[");
    for (0..4096) |i| {
        var line: [80]u8 = undefined;
        const sep: []const u8 = if (i == 0) "" else ",";
        try body.appendSlice(a, try std.fmt.bufPrint(&line, "{s}{{\"id\":{d},\"content\":\"<unused{d}>\",\"special\":true}}", .{ sep, 100 + i, i }));
    }
    try body.appendSlice(a, "]}");
    var tok = try loadTemp(a, body.items);
    defer tok.deinit();
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(a);
    for (0..512) |i| {
        var w: [32]u8 = undefined;
        try text.appendSlice(a, try std.fmt.bufPrint(&w, "<unused{d}>a<unused{d}<b ", .{ (i * 37) % 4500, i }));
    }
    const want = try linearEncode(&tok, a, text.items);
    defer a.free(want);
    const got = try tok.encode(a, text.items);
    defer a.free(got);
    try std.testing.expectEqualSlices(u32, want, got);
    try std.testing.expectEqual(@as(u32, 100), got[0]);
}

test "special index: a turn end that only added_tokens lists still resolves, as Qwen's <|im_end|> does" {
    const a = std.testing.allocator;
    const head = "{\"pre_tokenizer\":{\"type\":\"ByteLevel\"},\"model\":{\"type\":\"BPE\",\"vocab\":{" ++ vocab ++ "},\"merges\":[]}";
    const qwen = head ++ ",\"added_tokens\":[{\"id\":30,\"content\":\"<|endoftext|>\",\"special\":true}," ++
        "{\"id\":31,\"content\":\"<|im_start|>\",\"special\":true},{\"id\":32,\"content\":\"<|im_end|>\",\"special\":true}]}";
    var tok = try loadTemp(a, qwen);
    defer tok.deinit();
    try std.testing.expectEqual(@as(?u32, null), tok.piece_to_id.get("<|im_end|>"));
    try std.testing.expectEqual(@as(?u32, 32), tok.turnEndId());
    const ids = try tok.encode(a, "ab<|im_end|>");
    defer a.free(ids);
    try std.testing.expectEqualSlices(u32, &.{ 1, 2, 32 }, ids);

    const llama = head ++ ",\"added_tokens\":[{\"id\":40,\"content\":\"<|start_header_id|>\",\"special\":true}," ++
        "{\"id\":41,\"content\":\"<|eot_id|>\",\"special\":true}]}";
    var tok3 = try loadTemp(a, llama);
    defer tok3.deinit();
    try std.testing.expectEqual(@as(?u32, 41), tok3.turnEndId());

    const listed = "{\"model\":{\"type\":\"BPE\",\"vocab\":{" ++ vocab ++ ", \"<|im_end|>\": 12},\"merges\":[]}}";
    var tok2 = try loadTemp(a, listed);
    defer tok2.deinit();
    try std.testing.expectEqual(@as(?u32, 12), tok2.turnEndId());

    var plain = try loadTemp(a, head ++ "}");
    defer plain.deinit();
    try std.testing.expectEqual(@as(?u32, null), plain.turnEndId());
}
