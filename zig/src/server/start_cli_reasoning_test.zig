//! The start command's first-reply reasoning probe tests, split from start_cli_test.zig to keep it under the cap.
const std = @import("std");
const fake = @import("benchmark_fake.zig");
const base = @import("start_cli_test.zig");
const Allocator = std.mem.Allocator;
const Run = base.Run;
const events = base.events;
const world = base.world;

fn reasoningOnlyEvents(a: Allocator) ![]const []const fake.Write {
    const head = try fake.headOf(a, "200 OK", "text/event-stream");
    const thought = try fake.event(a, "{\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"still thinking\"},\"finish_reason\":\"length\"}]}");
    const writes = try a.dupe(fake.Write, &.{.{ .bytes = try std.mem.concat(a, u8, &.{ head, thought, try fake.event(a, "[DONE]") }) }});
    return a.dupe([]const fake.Write, &.{writes});
}

test "start CLI: first reply allows thinking before its answer" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var r = try Run.init(a, &tmp);
    try r.cache();
    const f = try world(&r, try events(a, "Ready."));
    defer f.stop();
    try r.standIn(f.port);
    try std.testing.expectEqual(@as(u8, 0), try r.command(&.{"--check"}));
    const request = f.request(f.count() - 1);
    try std.testing.expect(std.mem.indexOf(u8, request.body, "\"max_tokens\": 256") != null);
    try std.testing.expect(std.mem.indexOf(u8, r.out.written(), "first-reply check passed") != null);
    try std.testing.expect(r.childGone());
}

test "start CLI: reasoning that fills the probe budget names the failure" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var r = try Run.init(a, &tmp);
    try r.cache();
    const f = try world(&r, try reasoningOnlyEvents(a));
    defer f.stop();
    try r.standIn(f.port);
    try std.testing.expectEqual(@as(u8, 1), try r.command(&.{"--check"}));
    const request = f.request(f.count() - 1);
    try std.testing.expect(std.mem.indexOf(u8, request.body, "\"max_tokens\": 256") != null);
    try std.testing.expect(std.mem.indexOf(u8, r.err.written(), "only produced reasoning within 256 tokens") != null);
    try std.testing.expect(r.childGone());
}
