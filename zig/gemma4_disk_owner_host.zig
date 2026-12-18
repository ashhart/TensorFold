//! Production native ownership with the real row store, workers and allocator; no Metal device.
const std = @import("std");
const owner = @import("src/native/gemma4_disk_owner.zig");
const pc = @import("src/core/prompt_cache.zig");
const rows = pc.rows;
const fixtures = @import("src/core/rows_async_fixture.zig");
const Fake = @import("src/core/rows_fake.zig").Fake;
const a = std.testing.allocator;
const Host = struct { gpa: std.mem.Allocator = a, disk_owner: ?*rows.Rows = null };

const Fixture = struct {
    h: Host = .{},
    f: Fake = .{ .gpa = a },
    s: pc.Store,
    root: []u8,

    fn open() !*Fixture {
        const x = try a.create(Fixture);
        errdefer a.destroy(x);
        const root = try std.fmt.allocPrint(a, "tf-gemma-owner-{d}", .{@import("sys").c.getpid()});
        errdefer a.free(root);
        x.* = .{ .s = undefined, .root = root };
        x.s = pc.Store.init(a, x.f.snapshots(), .{ .lookahead = 1, .min_prompt = 0 }, 1 << 30);
        errdefer x.s.deinit();
        _ = try owner.attach(rows, &x.h, &x.s, .{
            .root = root,
            .identity = 7,
            .cap = 1 << 30,
            .floor = 0,
            .daily = 1 << 30,
            .lookahead = 1,
            .spill = .off,
            .sync_writes = false,
        });
        return x;
    }

    fn release(x: *Fixture) void {
        @import("src/core/prompt_imprint_test.zig").rmTree(x.root);
        a.free(x.root);
        a.destroy(x);
    }

    fn keep(x: *Fixture, words: []const u32) !void {
        x.f.prompt = words;
        x.f.at = 600;
        try std.testing.expect(x.s.keep(words, 600, null, &.{}, &.{}));
    }
};

test "Gemma disk owner: clear then close releases the surviving real row owner" {
    const x = try Fixture.open();
    defer x.release();
    var closed = false;
    defer if (!closed) owner.close(&x.h, &x.s);
    const disk = x.h.disk_owner.?;
    try std.testing.expect(x.s.disk == disk);
    const words = fixtures.prompt(951);
    try x.keep(&words);
    x.s.clear();
    try std.testing.expect(x.s.disk == null);
    try std.testing.expect(x.h.disk_owner == disk);
    owner.close(&x.h, &x.s);
    closed = true;
    try std.testing.expect(x.h.disk_owner == null);
    try std.testing.expectEqual(@as(usize, 0), x.f.live);
}

test "Gemma disk owner: startup failure after real attachment unwinds through native cleanup" {
    const x = try Fixture.open();
    defer x.release();
    var closed = false;
    defer if (!closed) owner.close(&x.h, &x.s);
    const words = fixtures.prompt(952);
    try x.keep(&words);
    try std.testing.expect(x.h.disk_owner != null);
    const Startup = struct {
        fn fail(f: *Fixture) !void {
            errdefer owner.close(&f.h, &f.s);
            return error.InjectedStartup;
        }
    };
    try std.testing.expectError(error.InjectedStartup, Startup.fail(x));
    closed = true;
    try std.testing.expect(x.h.disk_owner == null);
    try std.testing.expectEqual(@as(usize, 0), x.f.live);
}
