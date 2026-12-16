const std = @import("std");
const tokenizer = @import("tokenizer.zig");
const Tokenizer = tokenizer.Tokenizer;

fn writeTok(dir: std.Io.Dir, io: std.Io, body: []const u8) !void {
    try dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = body });
}

fn loadDuplicateAndSpecials(a: std.mem.Allocator, raw: []const u8) !void {
    var tok = try Tokenizer.loadFromSlice(a, raw);
    defer tok.deinit();
    try std.testing.expectEqual(@as(usize, 5), tok.vocab_size);
    try std.testing.expectEqualStrings("gamma", tok.decodeToken(1));
    try std.testing.expectEqualStrings("<|im_end|>", tok.decodeToken(4));
}

test "tokenizer safety: duplicate vocab ids free prior decoded bytes without leaking" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);

    const body = "{\"model\":{\"vocab\":{\"alpha\":0,\"beta\":0,\"gamma\":1}}}";
    try writeTok(tmp.dir, io, body);
    var tok = try Tokenizer.load(a, dir);
    defer tok.deinit();

    try std.testing.expectEqual(@as(?u32, 0), tok.piece_to_id.get("alpha"));
    try std.testing.expectEqual(@as(?u32, 0), tok.piece_to_id.get("beta"));
    try std.testing.expectEqualStrings("gamma", tok.decodeToken(1));
    const decoded0 = tok.decodeToken(0);
    try std.testing.expect(std.mem.eql(u8, decoded0, "alpha") or std.mem.eql(u8, decoded0, "beta"));
}

test "tokenizer safety: refuses out-of-range added_tokens ids before allocating id_to_bytes" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);

    const bad = [_][]const u8{
        "{\"model\":{\"vocab\":{\"a\":0}},\"added_tokens\":[{\"id\":4294967296,\"content\":\"x\"}]}",
        "{\"model\":{\"vocab\":{\"a\":0}},\"added_tokens\":[{\"id\":4294967295,\"content\":\"x\"}]}",
        "{\"model\":{\"vocab\":{\"a\":0}},\"added_tokens\":[{\"id\":16777216,\"content\":\"x\"}]}",
        "{\"model\":{\"vocab\":{\"a\":0}},\"added_tokens\":[{\"id\":20000000,\"content\":\"x\"}]}",
    };
    for (bad) |body| {
        try writeTok(tmp.dir, io, body);
        try std.testing.expectError(error.InvalidTokenizer, Tokenizer.load(a, dir));
        try std.testing.expectError(error.InvalidTokenizer, Tokenizer.loadFromSlice(a, body));
    }
}

test "tokenizer safety: allocation failures during duplicate vocab and added_tokens load never leak" {
    const a = std.testing.allocator;
    const raw =
        "{\"model\":{\"vocab\":{\"alpha\":0,\"beta\":0,\"gamma\":1,\"ab\":2},\"merges\":[\"alpha gamma\"]}," ++
        "\"added_tokens\":[{\"id\":4,\"content\":\"<|im_end|>\"}]}";
    try std.testing.checkAllAllocationFailures(a, loadDuplicateAndSpecials, .{raw});
}

test "tokenizer safety: valid byte-level tokenizer round-trips bit-identically via load and loadFromSlice" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);

    const raw =
        "{\"model\":{\"vocab\":{\"a\":0,\"b\":1,\"ab\":2},\"merges\":[\"a b\"]}," ++
        "\"added_tokens\":[{\"id\":3,\"content\":\"<|im_end|>\"}]}";
    try writeTok(tmp.dir, io, raw);

    var from_file = try Tokenizer.load(a, dir);
    defer from_file.deinit();
    var from_slice = try Tokenizer.loadFromSlice(a, raw);
    defer from_slice.deinit();

    const ids_file = try from_file.encode(a, "ab<|im_end|>");
    defer a.free(ids_file);
    const ids_slice = try from_slice.encode(a, "ab<|im_end|>");
    defer a.free(ids_slice);
    try std.testing.expectEqualSlices(u32, &.{ 2, 3 }, ids_file);
    try std.testing.expectEqualSlices(u32, ids_file, ids_slice);

    const dec_file = try from_file.decode(a, ids_file);
    defer a.free(dec_file);
    const dec_slice = try from_slice.decode(a, ids_slice);
    defer a.free(dec_slice);
    try std.testing.expectEqualStrings("ab<|im_end|>", dec_file);
    try std.testing.expectEqualStrings(dec_file, dec_slice);
}

test {
    _ = @import("tokenizer_added_test.zig");
}
