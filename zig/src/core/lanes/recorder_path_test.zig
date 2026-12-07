//! A non-prefix tree keep's recording: the kept path rows, not their compacted prefix.
const std = @import("std");
const be = @import("backend.zig");
const rec = @import("recorder.zig");
const sm = @import("stream.zig");
const Allocator = std.mem.Allocator;

var rows_buf: [64]u8 = undefined;

const Target = struct {
    fn backend(_: *Target) be.Backend {
        return .{ .ptr = undefined, .vtable = &.{
            .prefill = noopPrefill,
            .first = noopFirst,
            .queue = noopQueue,
            .read = noopRead,
            .verify = noopVerify,
            .keep = noopKeep,
            .draft = noopDraft,
            .features = features,
            .release = noopRelease,
        } };
    }
    fn noopPrefill(_: *anyopaque, _: *sm.Stream) anyerror!void {}
    fn noopFirst(_: *anyopaque, _: *sm.Stream, _: u64) anyerror!u64 {
        return 0;
    }
    fn noopQueue(_: *anyopaque, _: *sm.Stream, _: be.Feed, _: u64) anyerror!u64 {
        return 0;
    }
    fn noopRead(_: *anyopaque, _: u64) anyerror!u32 {
        return 0;
    }
    fn noopVerify(_: *anyopaque, _: []const be.Window, _: []be.Verified) anyerror!void {}
    fn noopKeep(_: *anyopaque, _: []const be.Window, _: []const []const u32) anyerror!void {}
    fn noopDraft(_: *anyopaque, _: []const be.DraftRequest) anyerror!void {}
    fn noopRelease(_: *anyopaque, _: *sm.Stream) void {}
    fn features(_: *anyopaque, _: *sm.Stream, _: []const u32, start: u64, count: u32) anyerror!be.Features {
        for (0..count) |i| {
            const at: u32 = @intCast(start + i);
            @memcpy(rows_buf[i * 4 ..][0..4], std.mem.asBytes(&at));
        }
        return .{ .buffer = @intFromPtr(&rows_buf), .rows = count, .row_bytes = 4, .space = .host, .dtype = .u32 };
    }
};

/// One stream: a two-token prompt, then `keeps` paths whose committed tokens are `committed`.
fn run(a: Allocator, io: std.Io, keeps: []const []const u32, committed: []const u32, taps: []const u32, final: bool) !void {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);
    const dir = try std.fmt.allocPrintSentinel(a, "{s}", .{root}, 0);
    defer a.free(dir);
    var recorder = try rec.Recorder.init(a, io, dir, &.{1});
    recorder.floor = 0;
    defer recorder.deinit();
    var target: Target = .{};
    var s = try sm.Stream.init(a, .{ .id = "s", .prompt = &.{ 7, 8 }, .max_new = 8, .eos = &.{}, .drafts = false });
    defer s.deinit(a);
    try s.context.appendSlice(a, committed);
    s.cache_len = 2;
    recorder.prompt(target.backend(), &s);
    const w: be.Window = .{ .stream = &s, .pending = 0, .held = 0, .tokens = &.{}, .parents = null, .positions = &.{} };
    recorder.before(target.backend(), &.{w});
    for (keeps, 0..) |path, i| {
        s.cache_len += path.len;
        const paths = [_][]const u32{path};
        recorder.keptPath(&.{w}, &paths);
        const last = i + 1 == keeps.len;
        if (!last or !final) recorder.before(target.backend(), &.{w});
        if (last and final) recorder.finish(target.backend(), &s);
    }
    if (!final) recorder.finish(target.backend(), &s);
    const base = try std.fmt.allocPrint(a, "{s}/{s}/0", .{ root, recorder.name });
    defer a.free(base);
    const positions = try readAll(a, io, base, ".pos");
    defer a.free(positions);
    const tokens = try readAll(a, io, base, ".tok");
    defer a.free(tokens);
    const features = try readAll(a, io, base, ".st");
    defer a.free(features);
    const count = 2 + committed.len;
    const want_pos = try a.alloc(u32, count);
    defer a.free(want_pos);
    for (want_pos, 0..) |*p, i| p.* = @intCast(i);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want_pos), positions);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&[_]u32{ 7, 8 }), tokens[0..8]);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(committed), tokens[8..]);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(taps), features);
}

test "a tree keep records the kept path [0, 2, 3], not the compacted prefix [0, 1, 2]" {
    const a = std.testing.allocator;
    try run(a, std.testing.io, &.{&.{ 0, 2, 3 }}, &.{ 10, 12, 13 }, &.{ 0, 1, 2, 4, 5 }, false);
}

test "multi-step tree keeps record each round's committed tokens and path rows" {
    const a = std.testing.allocator;
    try run(a, std.testing.io, &.{ &.{ 0, 2, 3 }, &.{ 0, 3 } }, &.{ 10, 12, 13, 20, 21 }, &.{ 0, 1, 2, 4, 5, 5, 8 }, false);
}

test "a wide-branch keep may take a tap slot past the committed row count" {
    const a = std.testing.allocator;
    try run(a, std.testing.io, &.{&.{ 0, 5 }}, &.{ 10, 15 }, &.{ 0, 1, 2, 7 }, false);
}

test "final-round EOS keeps flush their path on finish" {
    const a = std.testing.allocator;
    try run(a, std.testing.io, &.{&.{0}}, &.{9}, &.{ 0, 1, 2 }, true);
}

fn readAll(a: Allocator, io: std.Io, base: []const u8, ext: []const u8) ![]u8 {
    const path = try std.fmt.allocPrint(a, "{s}{s}", .{ base, ext });
    defer a.free(path);
    return std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 20));
}
