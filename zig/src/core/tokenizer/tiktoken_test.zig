//! TikToken special-token indexing, stack/heap BPE, and FailingAllocator regressions.
const std = @import("std");
const tiktoken = @import("tiktoken.zig");
const TikToken = tiktoken.TikToken;

fn writeBaseModel(a: std.mem.Allocator, io: std.Io, tmp: std.testing.TmpDir, extras: []const []const u8) !void {
    var model: std.ArrayList(u8) = .empty;
    defer model.deinit(a);
    var b64: [64]u8 = undefined;
    for (0..256) |b| {
        const enc = std.base64.standard.Encoder.encode(&b64, &.{@as(u8, @intCast(b))});
        const line = try std.fmt.allocPrint(a, "{s} {d}\n", .{ enc, b });
        defer a.free(line);
        try model.appendSlice(a, line);
    }
    for (extras, 0..) |piece, idx| {
        const enc = std.base64.standard.Encoder.encode(&b64, piece);
        const line = try std.fmt.allocPrint(a, "{s} {d}\n", .{ enc, 256 + idx });
        defer a.free(line);
        try model.appendSlice(a, line);
    }
    try tmp.dir.writeFile(io, .{ .sub_path = "tiktoken.model", .data = model.items });
}

test "special index preserves longest-first and lowest-id matching across < and [ prefixes" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try writeBaseModel(a, io, tmp, &.{ "ab", "abc", "hello" });
    try tmp.dir.writeFile(io, .{
        .sub_path = "tokenizer_config.json",
        .data = "{\"added_tokens_decoder\":{\"259\":{\"content\":\"<|im|>\"},\"260\":{\"content\":\"<|im|>x\"},\"261\":{\"content\":\"[TOOL]\"},\"262\":{\"content\":\"[TOOL]\"},\"263\":{\"content\":\"<\"}}}",
    });
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    var tok = try TikToken.load(io, a, dir);
    defer tok.deinit();

    const ids = try tok.encodeAlloc(a, "a<b[0]<|im|>x[TOOL]<|im|>abc", true);
    defer a.free(ids);
    const decoded = try tok.decodeAlloc(a, ids);
    defer a.free(decoded);
    try std.testing.expectEqualStrings("a<b[0]<|im|>x[TOOL]<|im|>abc", decoded);
    try std.testing.expect(std.mem.indexOfScalar(u32, ids, 260) != null);
    try std.testing.expect(std.mem.indexOfScalar(u32, ids, 261) != null);
    try std.testing.expect(std.mem.indexOfScalar(u32, ids, 262) == null);
    try std.testing.expect(std.mem.indexOfScalar(u32, ids, 259) != null);
    try std.testing.expect(std.mem.indexOfScalar(u32, ids, 263) != null);
    try std.testing.expect(std.mem.indexOfScalar(u32, ids, 257) != null);
}

test "TikToken merges equal ranks from the left and never across a 25000-character cut" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try writeBaseModel(a, io, tmp, &.{"aa"});
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data = "{}" });
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    var tok = try TikToken.load(io, a, dir);
    defer tok.deinit();

    const tied = try tok.encode("aaa");
    defer a.free(tied);
    try std.testing.expectEqualSlices(u32, &.{ 256, 'a' }, tied);

    var text: [25_001]u8 = @splat('b');
    @memcpy(text[24_999..], "aa");
    const whole = try tok.encode(&text);
    defer a.free(whole);
    const first = try tok.encode(text[0..25_000]);
    defer a.free(first);
    try std.testing.expectEqual(first.len + 1, whole.len);
    try std.testing.expectEqualSlices(u32, first, whole[0..first.len]);
    try std.testing.expectEqual(@as(u32, 'a'), whole[first.len]);
}

test "TikToken load, encodeAlloc, and decodeAlloc leak nothing on allocation failure" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try writeBaseModel(a, io, tmp, &.{ "he", "ll", "lo", "hel", "hell", "hello" });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data = "{}" });
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);

    var i: usize = 0;
    while (true) : (i += 1) {
        var failing = std.testing.FailingAllocator.init(a, .{ .fail_index = i });
        const fa = failing.allocator();
        if (TikToken.load(io, fa, dir)) |loaded| {
            var tok = loaded;
            defer tok.deinit();
            if (tok.encodeAlloc(fa, "hello <world> [0] helloworld", true)) |ids| {
                defer fa.free(ids);
                if (tok.decodeAlloc(fa, ids)) |text| fa.free(text) else |err| if (!failing.has_induced_failure) return err;
            } else |err| if (!failing.has_induced_failure) return err;
        } else |err| if (!failing.has_induced_failure) return err;
        try std.testing.expectEqual(failing.allocated_bytes, failing.freed_bytes);
        if (!failing.has_induced_failure) break;
    }
    try std.testing.expect(i > 10);
}
