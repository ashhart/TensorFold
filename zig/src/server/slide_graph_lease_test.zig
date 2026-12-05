//! The slide graph lease: a second holder cannot write the file; a damaged file keeps serving, never overwritten.
const std = @import("std");
const testing = std.testing;
const slide_graph = @import("slide_graph.zig");

fn graphPath(tmp: *testing.TmpDir) ![]u8 {
    return std.fs.path.join(testing.allocator, &.{ ".zig-cache", "tmp", &tmp.sub_path, "graph.json" });
}

const damaged = "{not valid json!!";

test "STATE-1: while one graph holds the file, a second one on it cannot write it" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try graphPath(&tmp);
    defer a.free(path);
    var first = slide_graph.Graph.init(a, io, path);
    defer first.deinit();
    _ = first.add("Fact one.", "chat", 1);
    try first.persist();
    var second = slide_graph.Graph.init(a, io, path);
    defer second.deinit();
    _ = second.add("Fact two.", "chat", 2);
    try testing.expectError(error.Busy, second.persist());
}

test "STATE-2: a damaged graph file is never overwritten" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try graphPath(&tmp);
    defer a.free(path);
    try tmp.dir.writeFile(io, .{ .sub_path = "graph.json", .data = damaged });
    {
        var g = slide_graph.Graph.init(a, io, path);
        defer g.deinit();
        _ = g.add("Fact one.", "chat", 1);
        try testing.expectError(error.BadGraph, g.persist());
    }
    const after = try tmp.dir.readFileAlloc(io, "graph.json", a, .limited(256));
    defer a.free(after);
    try testing.expectEqualStrings(damaged, after);
}

test "the server's open serves a damaged graph and refuses one another process holds" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try graphPath(&tmp);
    defer a.free(path);
    try tmp.dir.writeFile(io, .{ .sub_path = "graph.json", .data = damaged });
    var first = try slide_graph.Graph.open(a, io, path);
    try testing.expect(first.usage_invalid);
    const tries = slide_graph.Graph.busy_tries;
    defer slide_graph.Graph.busy_tries = tries;
    slide_graph.Graph.busy_tries = 2;
    try testing.expectError(error.Busy, slide_graph.Graph.open(a, io, path));
    first.deinit();
    var again = try slide_graph.Graph.open(a, io, path);
    defer again.deinit();
    try testing.expect(again.usage_invalid);
}

test "an unavailable sidecar lease never permits an unlocked graph write" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try graphPath(&tmp);
    defer a.free(path);
    const original = "{\"next\":1,\"facts\":[]}";
    try tmp.dir.writeFile(io, .{ .sub_path = "graph.json", .data = original });
    try tmp.dir.createDir(io, "graph.json.lock", .default_dir);
    var g = try slide_graph.Graph.open(a, io, path);
    defer g.deinit();
    try testing.expect(g.lease == null);
    _ = g.add("Must stay in memory.", "chat", 1);
    try testing.expectError(error.Unlockable, g.persist());
    const after = try tmp.dir.readFileAlloc(io, "graph.json", a, .limited(256));
    defer a.free(after);
    try testing.expectEqualStrings(original, after);
}

test "a stale unlocked sidecar from an exited writer does not block graph open" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try graphPath(&tmp);
    defer a.free(path);
    try tmp.dir.writeFile(io, .{ .sub_path = "graph.json.lock", .data = "" });
    var g = try slide_graph.Graph.open(a, io, path);
    defer g.deinit();
    try testing.expect(g.lease != null);
    try g.persist();
}
