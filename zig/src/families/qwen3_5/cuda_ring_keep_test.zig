//! The lanes' keep reaches the ring: checked before any cache keeps, counted after, and nothing without a ring.
const std = @import("std");
const be = @import("lanes").backend;
const native = @import("cuda_native.zig");
const ring = @import("cuda_ring.zig");

const Cache = struct {
    last: ?u8 = 1,
    keeps: usize = 0,
    pub fn keep(c: *Cache, _: void, _: []const u32) !void {
        c.keeps += 1;
        c.last = null;
    }
};
const Served = struct {
    calls: usize = 0,
    rows: u32 = 0,
    pub fn kept(s: *Served, _: *Cache, rows: u32) !void {
        s.calls += 1;
        s.rows += rows;
    }
};
const Ring = struct { served: Served = .{} };
const Lanes = struct {
    io: std.Io,
    e: void = {},
    ring: ?*Ring,
    cache: Cache = .{},
    pub fn cacheOf(l: *Lanes, _: @FieldType(be.Window, "stream")) !*Cache {
        return &l.cache;
    }
};

fn keepOne(l: *Lanes, path: []const u32) !void {
    var stream: std.meta.Child(@FieldType(be.Window, "stream")) = undefined; // never read: the fake keys one cache
    const w: be.Window = .{ .stream = &stream, .pending = 0, .held = 0, .tokens = &.{}, .parents = null, .positions = &.{} };
    try native.Lanes.keepOn(l, &.{w}, &.{path});
}

test "Qwen stage: the lanes' keep reports a ring's kept rows, refuses a branch before any keep, and is plain off" {
    if (!ring.on) return error.SkipZigTest;
    const io = std.testing.io;
    var r: Ring = .{};
    var l: Lanes = .{ .io = io, .ring = &r };
    try keepOne(&l, &.{ 0, 1, 2 });
    try std.testing.expectEqual(@as(usize, 1), l.cache.keeps);
    try std.testing.expectEqual(@as(usize, 1), r.served.calls);
    try std.testing.expectEqual(@as(u32, 3), r.served.rows);

    var branch: Lanes = .{ .io = io, .ring = &r };
    try std.testing.expectError(error.StageWindowShape, keepOne(&branch, &.{ 0, 2 }));
    try std.testing.expectEqual(@as(usize, 0), branch.cache.keeps);
    try std.testing.expectEqual(@as(usize, 1), r.served.calls);

    var off: Lanes = .{ .io = io, .ring = null };
    try keepOne(&off, &.{ 0, 2 });
    try std.testing.expectEqual(@as(usize, 1), off.cache.keeps);
}
