//! tokenizer.json's post_processor as the token ids ``add_special_tokens`` puts around one text.
const std = @import("std");
const Allocator = std.mem.Allocator;

/// The deepest Sequence processors nest one in another; a tokenizer's own nest once.
const max_depth = 8;

pub const Tokens = struct { prefix: std.ArrayList(u32) = .empty, suffix: std.ArrayList(u32) = .empty };

/// What a tokenizer.json adds around one text, in `a`: nothing if std.json refuses it. `scratch` holds the parse.
pub fn ofJson(a: Allocator, scratch: Allocator, json: []const u8, vocab: usize) !Tokens {
    // the rest of a file whose processor adds nothing can only make the whole parse fail, which adds nothing too
    if (addsNone(scratch, json, vocab)) return .{};
    return whole(a, scratch, json, vocab);
}

/// `read` of the post_processor in a parse of the whole file, its vocabulary and merges included.
fn whole(a: Allocator, scratch: Allocator, json: []const u8, vocab: usize) !Tokens {
    const doc = std.json.parseFromSliceLeaky(std.json.Value, scratch, json, .{}) catch return .{};
    if (doc != .object) return .{};
    return read(a, doc.object.get("post_processor") orelse return .{}, vocab);
}

/// Whether a post_processor written before the model adds no tokens; false wherever only the whole file can tell.
fn addsNone(scratch: Allocator, json: []const u8, vocab: usize) bool {
    const pp = (beforeModel(scratch, json) catch return false) orelse return false;
    const found = read(scratch, pp, vocab) catch return false;
    return found.prefix.items.len == 0 and found.suffix.items.len == 0;
}

/// The post_processor, or null when the model, nearly all of the file, or the document's end comes first.
fn beforeModel(scratch: Allocator, json: []const u8) !?std.json.Value {
    var scanner = std.json.Scanner.initCompleteInput(scratch, json);
    defer scanner.deinit();
    const options = std.json.ParseOptions{ .max_value_len = json.len, .allocate = .alloc_always };
    if (try scanner.next() != .object_begin) return null;
    while (true) {
        const key = switch (try scanner.nextAlloc(scratch, .alloc_if_needed)) {
            .string => |s| s,
            .allocated_string => |s| s,
            else => return null,
        };
        if (std.mem.eql(u8, key, "model")) return null;
        if (std.mem.eql(u8, key, "post_processor")) return try std.json.innerParse(std.json.Value, scratch, &scanner, options);
        try scanner.skipValue();
    }
}

/// TemplateProcessing's single template, or Bert and Roberta's cls and sep; an id outside `vocab` ids is refused.
pub fn read(a: Allocator, pp: std.json.Value, vocab: usize) !Tokens {
    var out: Tokens = .{};
    try add(a, pp, &out, vocab, 0);
    return out;
}

/// `id` as a token id below `vocab`: the prompt carries it, so it must be one the model can embed.
fn tokenId(id: i64, vocab: usize) error{BadPostProcessor}!u32 {
    const n = std.math.cast(u32, id) orelse return error.BadPostProcessor;
    return if (n < vocab) n else error.BadPostProcessor;
}

fn add(a: Allocator, pp: std.json.Value, out: *Tokens, vocab: usize, depth: usize) !void {
    if (pp != .object) return;
    if (depth > max_depth) return error.BadPostProcessor;
    const kind = pp.object.get("type") orelse return;
    if (kind != .string) return;
    if (std.mem.eql(u8, kind.string, "Sequence")) {
        const list = pp.object.get("processors") orelse return;
        if (list == .array) for (list.array.items) |p| try add(a, p, out, vocab, depth + 1);
        return;
    }
    if (std.mem.eql(u8, kind.string, "BertProcessing") or std.mem.eql(u8, kind.string, "RobertaProcessing")) {
        if (pp.object.get("cls")) |c| if (c == .array and c.array.items.len == 2 and c.array.items[1] == .integer) try out.prefix.append(a, try tokenId(c.array.items[1].integer, vocab));
        if (pp.object.get("sep")) |s| if (s == .array and s.array.items.len == 2 and s.array.items[1] == .integer) try out.suffix.append(a, try tokenId(s.array.items[1].integer, vocab));
        return;
    }
    if (!std.mem.eql(u8, kind.string, "TemplateProcessing")) return;
    const single = pp.object.get("single") orelse return;
    const specials = pp.object.get("special_tokens") orelse return;
    if (single != .array or specials != .object) return;
    var after = false;
    for (single.array.items) |piece| {
        if (piece != .object) continue;
        if (piece.object.get("Sequence") != null) {
            after = true;
            continue;
        }
        const st = piece.object.get("SpecialToken") orelse continue;
        if (st != .object) continue;
        const id = st.object.get("id") orelse continue;
        if (id != .string) continue;
        const entry = specials.object.get(id.string) orelse continue;
        if (entry != .object) continue;
        const ids = entry.object.get("ids") orelse continue;
        if (ids != .array) continue;
        for (ids.array.items) |x| if (x == .integer) try (if (after) &out.suffix else &out.prefix).append(a, try tokenId(x.integer, vocab));
    }
}

const bert = "{\"type\":\"BertProcessing\",\"sep\":[\"</s>\",2],\"cls\":[\"<s>\",1]}";
const byte_level = "{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"trim_offsets\":false,\"use_regex\":false}";
const model = "\"model\":{\"type\":\"BPE\",\"vocab\":{\"x\":0,\"<s>\":1,\"</s>\":2},\"merges\":[]}";

test "tokenizer.json: the tokens are the whole parse's, wherever the processor stands and however the file ends" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const none: []const u32 = &.{};
    const cases = [_]struct { json: []const u8, prefix: []const u32, suffix: []const u32 }{
        .{ .json = "{\"post_processor\":" ++ bert ++ "," ++ model ++ "}", .prefix = &.{1}, .suffix = &.{2} },
        .{ .json = "{" ++ model ++ ",\"post_processor\":" ++ bert ++ "}", .prefix = &.{1}, .suffix = &.{2} },
        .{ .json = "{\"post\\u005fprocessor\":" ++ bert ++ "," ++ model ++ "}", .prefix = &.{1}, .suffix = &.{2} },
        .{ .json = "{\"added_tokens\":[{\"id\":1}],\"post_processor\":" ++ byte_level ++ "," ++ model ++ "}", .prefix = none, .suffix = none },
        .{ .json = "{" ++ model ++ ",\"post_processor\":" ++ byte_level ++ "}", .prefix = none, .suffix = none },
        .{ .json = "{\"post_processor\":null," ++ model ++ "}", .prefix = none, .suffix = none },
        .{ .json = "{" ++ model ++ "}", .prefix = none, .suffix = none },
        // one side alone still counts: a processor that only opens a text, or only closes it, adds a token
        .{ .json = "{\"post_processor\":{\"type\":\"BertProcessing\",\"cls\":[\"<s>\",1]}," ++ model ++ "}", .prefix = &.{1}, .suffix = none },
        .{ .json = "{\"post_processor\":{\"type\":\"BertProcessing\",\"sep\":[\"</s>\",2]}," ++ model ++ "}", .prefix = none, .suffix = &.{2} },
        // the same key inside another section is not the file's own
        .{ .json = "{\"decoder\":{\"post_processor\":null},\"post_processor\":" ++ bert ++ "," ++ model ++ "}", .prefix = &.{1}, .suffix = &.{2} },
        // std.json refuses each of these whole, and a refused file adds nothing
        .{ .json = "{\"post_processor\":" ++ bert ++ ",\"model\":{\"vocab\":{\"x\":0,\"x\":0}}}", .prefix = none, .suffix = none },
        .{ .json = "{\"post_processor\":" ++ byte_level ++ ",\"post_processor\":" ++ bert ++ "}", .prefix = none, .suffix = none },
        .{ .json = "{\"post_processor\":" ++ bert ++ ",\"post_processor\":" ++ byte_level ++ "}", .prefix = none, .suffix = none },
        .{ .json = "{\"post_processor\":" ++ bert ++ "," ++ model ++ "} x", .prefix = none, .suffix = none },
        .{ .json = "{\"post_processor\":" ++ bert ++ ",\"model\":{", .prefix = none, .suffix = none },
        .{ .json = "{\"post_processor\":" ++ byte_level ++ ",\"model\":{", .prefix = none, .suffix = none },
        .{ .json = "[" ++ bert ++ "]", .prefix = none, .suffix = none },
        .{ .json = "", .prefix = none, .suffix = none },
    };
    for (cases) |c| {
        const got = try ofJson(a, a, c.json, 3);
        const want = try whole(a, a, c.json, 3);
        try std.testing.expectEqualSlices(u32, c.prefix, got.prefix.items);
        try std.testing.expectEqualSlices(u32, c.suffix, got.suffix.items);
        try std.testing.expectEqualSlices(u32, want.prefix.items, got.prefix.items);
        try std.testing.expectEqualSlices(u32, want.suffix.items, got.suffix.items);
    }
    const past = "{\"post_processor\":" ++ bert ++ "," ++ model ++ "}";
    try std.testing.expectError(error.BadPostProcessor, ofJson(a, a, past, 2)); // id 2 with two tokens
    try std.testing.expectError(error.BadPostProcessor, whole(a, a, past, 2));
}

test "tokenizer.json: a processor that adds nothing is answered without building the vocabulary after it" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var text: std.ArrayList(u8) = .empty;
    try text.appendSlice(a, "{\"post_processor\":" ++ byte_level ++ ",\"model\":{\"vocab\":{\"t\":0");
    for (1..4096) |i| try text.print(a, ",\"t{d}\":{d}", .{ i, i });
    try text.appendSlice(a, "}}}");
    var held: [2]usize = undefined;
    for (&held, [_]bool{ true, false }) |*bytes, early| {
        var counted = std.testing.FailingAllocator.init(std.testing.allocator, .{});
        var scratch: std.heap.ArenaAllocator = .init(counted.allocator());
        defer scratch.deinit();
        const got = if (early) try ofJson(a, scratch.allocator(), text.items, 4096) else try whole(a, scratch.allocator(), text.items, 4096);
        try std.testing.expectEqual(@as(usize, 0), got.prefix.items.len + got.suffix.items.len);
        bytes.* = counted.allocated_bytes;
    }
    try std.testing.expect(held[0] < text.items.len / 4);
    try std.testing.expect(held[1] > text.items.len); // the whole parse copies every token
}
