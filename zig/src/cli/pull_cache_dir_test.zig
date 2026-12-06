//! A pull whose cache or token path runs through a plain file names that file and the setting, before any request.
const std = @import("std");
const Allocator = std.mem.Allocator;
const hub = @import("hub.zig");
const pull = @import("pull.zig");
const TestClient = @import("pull_test_client.zig").Client;

const Case = struct {
    a: Allocator,
    io: std.Io,
    root: []const u8,
    env: std.process.Environ.Map,

    fn init(a: Allocator, io: std.Io, tmp: *std.testing.TmpDir) !Case {
        var env: std.process.Environ.Map = .{ .array_hash_map = .empty, .allocator = a };
        const root = try tmp.dir.realPathFileAlloc(io, ".", a);
        try env.put("HF_ENDPOINT", "http://127.0.0.1:1");
        try env.put("HOME", root);
        return .{ .a = a, .io = io, .root = root, .env = env };
    }

    fn path(c: *const Case, rel: []const u8) ![]const u8 {
        return std.fs.path.join(c.a, &.{ c.root, rel });
    }

    /// Pull once and return its error text; the exit is 1 and nothing is printed as a bare error.
    fn refused(c: *Case) ![]const u8 {
        var out: std.Io.Writer.Allocating = .init(c.a);
        var err: std.Io.Writer.Allocating = .init(c.a);
        try std.testing.expectEqual(@as(u8, 1), try pull.run(c.a, c.io, &out.writer, &err.writer, &c.env, null, "Org/Flash"));
        return err.written();
    }
};

fn expectHas(text: []const u8, part: []const u8) !void {
    if (std.mem.indexOf(u8, text, part) == null) {
        std.debug.print("missing \"{s}\" in: {s}\n", .{ part, text });
        return error.TestExpectedEqual;
    }
}

test "pull names HOME's .cache when it is a plain file" {
    var client_io: TestClient = undefined;
    client_io.init();
    defer client_io.deinit();
    var arena = std.heap.ArenaAllocator.init(client_io.allocator());
    defer arena.deinit();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var c = try Case.init(arena.allocator(), client_io.io(), &tmp);
    try tmp.dir.writeFile(c.io, .{ .sub_path = ".cache", .data = "not a folder\n" });
    const text = try c.refused();
    try expectHas(text, try std.fmt.allocPrint(c.a, "{s} is a file, not a folder", .{try c.path(".cache")}));
    try expectHas(text, "HOME");
}

test "pull names the default hub folder when it is a plain file, and says HOME chose it" {
    var client_io: TestClient = undefined;
    client_io.init();
    defer client_io.deinit();
    var arena = std.heap.ArenaAllocator.init(client_io.allocator());
    defer arena.deinit();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var c = try Case.init(arena.allocator(), client_io.io(), &tmp);
    try tmp.dir.createDirPath(c.io, ".cache/huggingface");
    try tmp.dir.writeFile(c.io, .{ .sub_path = ".cache/huggingface/hub", .data = "" });
    // spelled as hub.cacheDir joins it: one separator throughout, as the diagnostic prints it on every system
    const hub_path = try std.fs.path.join(c.a, &.{ c.root, ".cache", "huggingface", "hub" });
    const text = try c.refused();
    try expectHas(text, try std.fmt.allocPrint(c.a, "the model cache folder {s} cannot be made: {s} is a file, not a folder", .{ hub_path, hub_path }));
    try expectHas(text, "the cache comes from HOME");
}

test "pull names a file inside HF_HUB_CACHE and says HF_HUB_CACHE chose it" {
    var client_io: TestClient = undefined;
    client_io.init();
    defer client_io.deinit();
    var arena = std.heap.ArenaAllocator.init(client_io.allocator());
    defer arena.deinit();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var c = try Case.init(arena.allocator(), client_io.io(), &tmp);
    try tmp.dir.writeFile(c.io, .{ .sub_path = "plain", .data = "" });
    try c.env.put("HF_HUB_CACHE", try c.path("plain/hub"));
    const text = try c.refused();
    try expectHas(text, try std.fmt.allocPrint(c.a, "{s} is a file, not a folder", .{try c.path("plain")}));
    try expectHas(text, "the cache comes from HF_HUB_CACHE");
}

test "pull names HF_HOME when it is a plain file, from the token path it reads first" {
    var client_io: TestClient = undefined;
    client_io.init();
    defer client_io.deinit();
    var arena = std.heap.ArenaAllocator.init(client_io.allocator());
    defer arena.deinit();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var c = try Case.init(arena.allocator(), client_io.io(), &tmp);
    try tmp.dir.writeFile(c.io, .{ .sub_path = "hf-home", .data = "" });
    try c.env.put("HF_HOME", try c.path("hf-home"));
    const text = try c.refused();
    try expectHas(text, try std.fmt.allocPrint(c.a, "{s} is a file, not a folder", .{try c.path("hf-home")}));
    // Windows opens a path through a file as not found, which the token read takes as no token: the cache refuses next
    const origin = if (@import("builtin").os.tag == .windows) "the cache comes from HF_HOME" else "the path comes from HF_HOME";
    try expectHas(text, origin);
}

test "blockedBy finds the first plain file on a path, and nothing on a clear or missing one" {
    var client_io: TestClient = undefined;
    client_io.init();
    defer client_io.deinit();
    var arena = std.heap.ArenaAllocator.init(client_io.allocator());
    defer arena.deinit();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const c = try Case.init(arena.allocator(), client_io.io(), &tmp);
    try tmp.dir.createDirPath(c.io, "a/b");
    try tmp.dir.writeFile(c.io, .{ .sub_path = "a/b/f", .data = "" });
    try std.testing.expectEqualStrings(try c.path("a/b/f"), (try hub.blockedBy(c.a, c.io, try c.path("a/b/f/g/h"))).?);
    try std.testing.expectEqual(@as(?[]const u8, null), try hub.blockedBy(c.a, c.io, try c.path("a/b")));
    try std.testing.expectEqual(@as(?[]const u8, null), try hub.blockedBy(c.a, c.io, try c.path("a/missing/x")));
}
