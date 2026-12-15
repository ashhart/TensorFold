//! Added-token matching in encode: exact parity with the linear longest-first scan, empty tokens, and OOM cleanup.
const std = @import("std");
const tokenizer = @import("tokenizer.zig");
const Tokenizer = tokenizer.Tokenizer;

// The previous encode loop, kept as the exactness reference; callers never give it an empty added token.
fn linearEncode(tok: *const Tokenizer, a: std.mem.Allocator, text: []const u8) ![]u32 {
    var ids: std.ArrayList(u32) = .empty;
    errdefer ids.deinit(a);
    var pos: usize = 0;
    var plain_start: usize = 0;
    while (pos < text.len) {
        var matched: ?tokenizer.SpecialToken = null;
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
        } else {
            pos += 1;
        }
    }
    if (plain_start < text.len) try tok.encodePlain(a, text[plain_start..], &ids);
    return ids.toOwnedSlice(a);
}

const head = "{\"pre_tokenizer\":{\"type\":\"ByteLevel\"},\"model\":{\"type\":\"BPE\",\"vocab\":{" ++
    "\"<\":0,\"a\":1,\"b\":2,\"c\":3,\">\":4,\"[\":5,\"]\":6,\"|\":7,\"x\":8,\"Ġ\":9,\"Ċ\":10" ++
    "},\"merges\":[]},\"added_tokens\":[";

fn added(comptime id: u32, comptime content: []const u8) []const u8 {
    return std.fmt.comptimePrint("{{\"id\":{d},\"content\":\"{s}\",\"special\":true}}", .{ id, content });
}

const user = "<\xEF\xBD\x9CUser\xEF\xBD\x9C>";
const asst = "<\xEF\xBD\x9CAssistant\xEF\xBD\x9C>";

const rich_json = head ++ added(20, "<") ++ "," ++ added(21, "<a") ++ "," ++ added(22, "<ab") ++ "," ++
    added(23, "<ab") ++ "," ++ added(24, "<abc>") ++ "," ++ added(25, "[x]") ++ "," ++ added(26, "<|x|>") ++ "," ++
    added(27, "[") ++ "," ++ added(28, "ab") ++ "," ++ added(29, "<|x|>[x]") ++ "," ++ added(30, user) ++ "," ++
    added(31, asst) ++ "]}";

const empty_json = head ++ added(20, "") ++ "," ++ added(21, "<|x|>") ++ "]}";

test "added tokens: an empty added token never matches, so encode ends" {
    const a = std.testing.allocator;
    var tok = try Tokenizer.loadFromSlice(a, empty_json);
    defer tok.deinit();
    var mem: [1 << 16]u8 = undefined;
    var fba = std.heap.FixedBufferAllocator.init(&mem);
    const ids = try tok.encode(fba.allocator(), "a<b[c<|x|>");
    try std.testing.expectEqualSlices(u32, &.{ 1, 0, 2, 5, 3, 21 }, ids);
}

test "added tokens: longest wins, equal contents keep the first id, and UTF-8 tokens split at byte offsets" {
    const a = std.testing.allocator;
    var tok = try Tokenizer.loadFromSlice(a, rich_json);
    defer tok.deinit();
    const ids = try tok.encode(a, "<abc><ab<a<|x|>[x]<|x|>[[x]ab" ++ user ++ "\xC3\xA9" ++ asst ++ "<\xEF\xBD\x9C");
    defer a.free(ids);
    const want = try linearEncode(&tok, a, "<abc><ab<a<|x|>[x]<|x|>[[x]ab" ++ user ++ "\xC3\xA9" ++ asst ++ "<\xEF\xBD\x9C");
    defer a.free(want);
    try std.testing.expectEqualSlices(u32, want, ids);
    try std.testing.expectEqualSlices(u32, &.{ 24, 22, 21, 29, 26, 27, 25, 1, 2, 30 }, ids[0..10]);
    try std.testing.expectEqual(@as(u32, 31), ids[12]);
}

test "added tokens: random texts encode exactly as the linear scan did" {
    const a = std.testing.allocator;
    var tok = try Tokenizer.loadFromSlice(a, rich_json);
    defer tok.deinit();
    const pieces = [_][]const u8{ "<", "<a", "<ab", "<abc>", "[x]", "<|x|>", "[", "ab", "a", "b", "c", ">", "]", "|", "x", " ", "\n", user, asst, "<\xEF\xBD\x9C", "\xC3\xA9" };
    var prng = std.Random.DefaultPrng.init(0xADD3_D_2026);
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

test "added tokens: thousands of added tokens keep exact matches" {
    const a = std.testing.allocator;
    var body: std.ArrayList(u8) = .empty;
    defer body.deinit(a);
    try body.appendSlice(a, head);
    for (0..4096) |i| {
        var line: [80]u8 = undefined;
        const sep: []const u8 = if (i == 0) "" else ",";
        try body.appendSlice(a, try std.fmt.bufPrint(&line, "{s}{{\"id\":{d},\"content\":\"<unused{d}>\",\"special\":true}}", .{ sep, 100 + i, i }));
    }
    try body.appendSlice(a, "]}");
    var tok = try Tokenizer.loadFromSlice(a, body.items);
    defer tok.deinit();
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(a);
    for (0..512) |i| {
        var w: [40]u8 = undefined;
        try text.appendSlice(a, try std.fmt.bufPrint(&w, "<unused{d}>a<unused{d}<b ", .{ (i * 37) % 4500, i }));
    }
    const want = try linearEncode(&tok, a, text.items);
    defer a.free(want);
    const got = try tok.encode(a, text.items);
    defer a.free(got);
    try std.testing.expectEqualSlices(u32, want, got);
    try std.testing.expectEqual(@as(u32, 100), got[0]);
}

fn loadAndEncode(a: std.mem.Allocator, raw: []const u8) !void {
    var tok = try Tokenizer.loadFromSlice(a, raw);
    defer tok.deinit();
    const ids = try tok.encode(a, "<ab" ++ user ++ "[x]a");
    a.free(ids);
}

test "added tokens: load and encode release everything at every allocation refusal" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, loadAndEncode, .{rich_json});
}
