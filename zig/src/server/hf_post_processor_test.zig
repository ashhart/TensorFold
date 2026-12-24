//! hf_text.zig's post_processor tokens: each is an id the tokenizer has, or the checkpoint does not load.
const std = @import("std");
const HfText = @import("hf_text.zig").HfText;

/// A three-token tokenizer.json, `x` 0, `<s>` 1 and `</s>` 2, whose post_processor is `processor`.
fn write(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, processor: []const u8) !void {
    const head = "{\"model\":{\"type\":\"BPE\",\"vocab\":{\"x\":0,\"<s>\":1,\"</s>\":2},\"merges\":[]},\"added_tokens\":[],\"post_processor\":";
    try dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = try std.mem.concat(a, u8, &.{ head, processor, "}" }) });
}

/// A TemplateProcessing around one text: `<s>` with the ids `open` before it, `</s>` with `close` after.
fn single(a: std.mem.Allocator, open: []const u8, close: []const u8) ![]const u8 {
    return std.fmt.allocPrint(a, "{{\"type\":\"TemplateProcessing\",\"single\":[{{\"SpecialToken\":{{\"id\":\"<s>\",\"type_id\":0}}}},{{\"Sequence\":{{\"id\":\"A\",\"type_id\":0}}}},{{\"SpecialToken\":{{\"id\":\"</s>\",\"type_id\":0}}}}]," ++
        "\"pair\":[],\"special_tokens\":{{\"<s>\":{{\"id\":\"<s>\",\"ids\":[{s}],\"tokens\":[\"<s>\"]}},\"</s>\":{{\"id\":\"</s>\",\"ids\":[{s}],\"tokens\":[\"</s>\"]}}}}}}", .{ open, close });
}

/// `inner` as the only processor of `n` Sequence processors, one inside the other.
fn wrapped(a: std.mem.Allocator, n: usize, inner: []const u8) ![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    for (0..n) |_| try out.appendSlice(a, "{\"type\":\"Sequence\",\"processors\":[");
    try out.appendSlice(a, inner);
    for (0..n) |_| try out.appendSlice(a, "]}");
    return out.items;
}

fn refuses(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, a: std.mem.Allocator) !void {
    var problem: []const u8 = "";
    // a load that wrongly succeeds is closed before the test fails, so nothing it holds outlives the test
    if (HfText.load(gpa, io, dir, null, a, &problem)) |text| {
        text.deinit();
        return error.TestUnexpectedResult;
    } else |err| try std.testing.expectEqual(error.Load, err);
    try std.testing.expect(std.mem.indexOf(u8, problem, "post_processor") != null);
}

test "post_processor: a valid one's tokens go around a text in its order, through a Sequence too" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const cases = [_]struct { []const u8, []const u32 }{
        .{ try single(a, "1", "2"), &.{ 1, 0, 2 } },
        .{ try single(a, "1,2", ""), &.{ 1, 2, 0 } },
        .{ try wrapped(a, 2, try single(a, "2", "1,1")), &.{ 2, 0, 1, 1 } },
        .{ "{\"type\":\"BertProcessing\",\"sep\":[\"</s>\",2],\"cls\":[\"<s>\",1]}", &.{ 1, 0, 2 } },
        .{ "{\"type\":\"RobertaProcessing\",\"sep\":[\"</s>\",2],\"cls\":[\"<s>\",1],\"trim_offsets\":true,\"add_prefix_space\":false}", &.{ 1, 0, 2 } },
        .{ "{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"trim_offsets\":true,\"use_regex\":false}", &.{0} },
    };
    for (cases) |c| {
        try write(a, io, tmp.dir, c[0]);
        var problem: []const u8 = "";
        const t = try HfText.load(gpa, io, dir, null, a, &problem);
        defer t.deinit();
        try std.testing.expectEqualSlices(u32, c[1], try t.text().encode(a, "x", true));
        try std.testing.expectEqualSlices(u32, &.{0}, try t.text().encode(a, "x", false));
    }
}

test "post_processor: an id at or past the vocabulary, or Sequence processors nested without end, refuse startup" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    // with three tokens, id 3 is the first the tokenizer lacks: no client may send it, and no prompt may carry it
    for ([_][]const u8{
        try single(a, "3", "2"),
        try single(a, "1", "2,16777216"),
        try wrapped(a, 1, try single(a, "1", "4294967295")),
        "{\"type\":\"BertProcessing\",\"sep\":[\"</s>\",3],\"cls\":[\"<s>\",1]}",
        "{\"type\":\"RobertaProcessing\",\"sep\":[\"</s>\",2],\"cls\":[\"<s>\",3]}",
        try wrapped(a, 400, try single(a, "1", "2")),
    }) |processor| {
        try write(a, io, tmp.dir, processor);
        try refuses(gpa, io, dir, a);
    }
}

test "post_processor: an id no token id can hold refuses startup and does not end the process" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    for ([_][]const u8{
        "{\"type\":\"BertProcessing\",\"sep\":[\"</s>\",2],\"cls\":[\"<s>\",-1]}",
        "{\"type\":\"BertProcessing\",\"sep\":[\"</s>\",4294967296],\"cls\":[\"<s>\",1]}",
        try single(a, "4294967296", "2"),
        try single(a, "1", "-9223372036854775808"),
    }) |processor| {
        try write(a, io, tmp.dir, processor);
        try refuses(gpa, io, dir, a);
    }
}

test "post_processor: a loaded checkpoint keeps its tokens and not the tokenizer.json they were read from" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    var model: std.ArrayList(u8) = .empty;
    try model.appendSlice(a, "\"model\":{\"type\":\"BPE\",\"vocab\":{\"x\":0,\"<s>\":1,\"</s>\":2");
    for (3..4096) |id| try model.print(a, ",\"t{d}\":{d}", .{ id, id });
    try model.appendSlice(a, "},\"merges\":[]}");
    const cases = [_]struct { []const u8, []const u32 }{
        .{ "{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"trim_offsets\":true,\"use_regex\":false}", &.{0} },
        .{ try single(a, "1", "2"), &.{ 1, 0, 2 } },
    };
    for (cases) |c| {
        const json = try std.mem.concat(a, u8, &.{ "{\"added_tokens\":[],\"post_processor\":", c[0], ",", model.items, "}" });
        try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = json });
        var problem: []const u8 = "";
        const t = try HfText.load(gpa, io, dir, null, a, &problem);
        defer t.deinit();
        try std.testing.expectEqualSlices(u32, c[1], try t.text().encode(a, "x", true));
        // the arena lives as long as the server: a second vocabulary there is several times the file's own size
        try std.testing.expect(t.arena.queryCapacity() < json.len / 4);
    }
}
