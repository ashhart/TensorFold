//! Managed start pinned-checkpoint resume and publication tests, split from start_cli_test.zig to stay under the cap.
const std = @import("std");
const base = @import("start_cli_test.zig");
const Run = base.Run;
const events = base.events;
const world = base.world;
const revision = base.revision;
const draft_revision = base.draft_revision;

test "start CLI: a drafter retry preserves an already published model at its pinned revision" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var r = try Run.init(a, &tmp);
    r.drafter_pull_code = 1;
    try std.testing.expectEqual(@as(u8, 1), try r.command(&.{ "--yes", "--check" }));
    try std.testing.expectEqual(@as(usize, 2), r.pulls.items.len);
    r.pulls.clearRetainingCapacity();
    r.drafter_pull_code = 0;

    const cwd = std.Io.Dir.cwd();
    const io = std.testing.io;
    const main_ref = try std.fs.path.join(a, &.{ r.root, "models--Org--Model/refs/main" });
    try cwd.writeFile(io, .{ .sub_path = main_ref, .data = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa" });
    try std.testing.expectEqual(@as(u8, 2), try r.command(&.{"--check"}));
    try std.testing.expectEqual(@as(usize, 0), r.pulls.items.len);
    try std.testing.expect(std.mem.indexOf(u8, r.out.written(), "Download Org/Draft@" ++ draft_revision) != null);
    try std.testing.expect(std.mem.indexOf(u8, r.out.written(), "Download Org/Model@") == null);

    const f = try world(&r, try events(a, "Ready."));
    defer f.stop();
    try r.standIn(f.port);
    try std.testing.expectEqual(@as(u8, 0), try r.command(&.{ "--yes", "--check", "--startup-timeout", "30" }));
    try std.testing.expectEqual(@as(usize, 1), r.pulls.items.len);
    try std.testing.expectEqualStrings("Org/Draft@" ++ draft_revision, r.pulls.items[0]);
    const args = try cwd.readFileAlloc(io, try r.path("args"), a, .limited(4096));
    try std.testing.expect(std.mem.indexOf(u8, args, "models--Org--Model/snapshots/" ++ revision) != null);
    try std.testing.expect(std.mem.indexOf(u8, args, "models--Org--Draft/snapshots/" ++ draft_revision) != null);
    const current_main = try cwd.readFileAlloc(io, main_ref, a, .limited(64));
    try std.testing.expectEqualStrings("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", current_main);
    try std.testing.expect(std.mem.indexOf(u8, r.out.written(), "First reply:\nReady.\n") != null);
    try std.testing.expect(r.childGone());
}

test "start CLI: a pull must publish the selected revision before serving" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var r = try Run.init(arena.allocator(), &tmp);
    try r.cacheOne(true);
    r.pull_publishes = false;
    try std.testing.expectEqual(@as(u8, 1), try r.command(&.{ "--yes", "--check" }));
    try std.testing.expectEqual(@as(usize, 1), r.pulls.items.len);
    try std.testing.expectEqualStrings("Org/Draft@" ++ draft_revision, r.pulls.items[0]);
    try std.testing.expect(std.mem.indexOf(u8, r.err.written(), "the selected snapshot Org/Draft@" ++ draft_revision ++ " is unavailable") != null);
    try std.testing.expect(std.mem.indexOf(u8, r.err.written(), "Loading") == null);
}
