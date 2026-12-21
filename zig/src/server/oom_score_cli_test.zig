//! Exercise the serving parser and startup write through isolated files, without changing procfs.
const std = @import("std");
const cli = @import("cli.zig");
const oom_cli = @import("checkpoint_cli").oom_score;
const t = std.testing;

test "OOM score startup: env, separate flag and equals flag select the real write" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "score", .data = "sentinel" });
    const path = try tmp.dir.realPathFileAlloc(t.io, "score", t.allocator);
    defer t.allocator.free(path);
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cases = [_]struct { env: ?[]const u8, argv: []const []const u8, expected: []const u8 }{
        .{ .env = null, .argv = &.{"model"}, .expected = "sentinel" },
        .{ .env = "", .argv = &.{"model"}, .expected = "sentinel" },
        .{ .env = "500", .argv = &.{"model"}, .expected = "500" },
        .{ .env = "-1000", .argv = &.{ "model", "--oom-score-adj", "800" }, .expected = "800" },
        .{ .env = "800", .argv = &.{ "model", "--oom-score-adj=0" }, .expected = "0" },
        .{ .env = null, .argv = &.{ "model", "--oom-score-adj=-1000" }, .expected = "-1000" },
        .{ .env = "500", .argv = &.{ "model", "--oom-score-adj=1000" }, .expected = "1000" },
    };
    for (cases) |c| {
        try tmp.dir.writeFile(t.io, .{ .sub_path = "score", .data = "sentinel" });
        var usage: cli.Usage = .{};
        const startup = try oom_cli.fromText(t.io, c.env, .{ .path = path });
        _ = try cli.parseWithOom(a, c.argv, &usage, startup);
        var buf: [32]u8 = undefined;
        try t.expectEqualStrings(c.expected, try tmp.dir.readFile(t.io, "score", &buf));
    }
}

test "OOM score startup: invalid CLI and environment values refuse without a write" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "score", .data = "sentinel" });
    const path = try tmp.dir.realPathFileAlloc(t.io, "score", t.allocator);
    defer t.allocator.free(path);
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const startup = try oom_cli.fromText(t.io, "500", .{ .path = path });
    const bad = [_][]const u8{ "", "abc", "500 ", "+500", "1001", "-1001", "999999999999999999999999" };
    for (bad) |raw| {
        var usage: cli.Usage = .{};
        try t.expectError(error.Usage, cli.parseWithOom(a, &.{ "model", "--oom-score-adj", raw }, &usage, startup));
        try t.expect(std.mem.indexOf(u8, usage.message, "--oom-score-adj") != null);
        if (raw.len > 0) try t.expectError(error.InvalidEnvironment, oom_cli.fromText(t.io, raw, .{ .path = path }));
    }
    var usage: cli.Usage = .{};
    try t.expectError(error.Usage, cli.parseWithOom(a, &.{ "model", "--oom-score-adj" }, &usage, startup));
    try t.expectError(error.Usage, cli.parseWithOom(a, &.{ "--oom-score-adj", "500" }, &usage, startup));
    try t.expectError(error.InvalidEnvironment, oom_cli.fromText(t.io, " ", .{ .path = path }));
    var buf: [32]u8 = undefined;
    try t.expectEqualStrings("sentinel", try tmp.dir.readFile(t.io, "score", &buf));
}

test "OOM score startup: capabilities advertise the native flag and environment" {
    try t.expect(cli.find("--oom-score-adj").?.native);
    for (cli.env) |name| {
        if (std.mem.eql(u8, name, "TF_OOM_SCORE_ADJ")) break;
    } else return error.TestExpectedEqual;
    var out: std.Io.Writer.Allocating = .init(t.allocator);
    defer out.deinit();
    try cli.capabilities(&out.writer, .{ .version = "0.0.0" });
    try t.expect(std.mem.indexOf(u8, out.written(), "\"--oom-score-adj\"") != null);
    try t.expect(std.mem.indexOf(u8, out.written(), "\"TF_OOM_SCORE_ADJ\"") != null);
}
