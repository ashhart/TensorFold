//! Multi-part residency set distribution and part-count saturation tests.
const std = @import("std");
const resident = @import("resident.zig");
const Held = resident.Held;
const Parts = resident.Parts;

const Fake = struct {
    adds: usize = 0,
    removes: usize = 0,
    commits: usize = 0,
    const Buffer = struct {
        id: *const u8,
        len: u64,
        pub fn length(b: Buffer) u64 {
            return b.len;
        }
    };
};

const FakeSet = struct {
    f: *Fake,
    pub fn add(s: FakeSet, _: Fake.Buffer) void {
        s.f.adds += 1;
    }
    pub fn remove(s: FakeSet, _: Fake.Buffer) void {
        s.f.removes += 1;
    }
    pub fn commit(s: FakeSet) void {
        s.f.commits += 1;
    }
};

test "parts: a held model spreads over the lightest parts, and each join, flush or leave commits only its own part" {
    const GiB: u64 = 1 << 30;
    var f: [3]Fake = .{ .{}, .{}, .{} };
    var parts: Held(FakeSet, Fake.Buffer).Split = .{ .n = 3 };
    for (parts.sets[0..3], &f) |*s, *x| s.* = .{ .f = x };
    const ids: [8]u8 = @splat(0);
    const weights = [_]Fake.Buffer{ .{ .id = &ids[0], .len = 30 * GiB }, .{ .id = &ids[1], .len = 30 * GiB }, .{ .id = &ids[2], .len = 20 * GiB } };
    const scratch: Fake.Buffer = .{ .id = &ids[3], .len = 64 };
    var h = (try Held(FakeSet, Fake.Buffer).init(std.testing.allocator, std.testing.io, parts, &weights, scratch, "test", 256 * GiB)).?;
    defer h.deinit();
    // one weight per part, the scratch beside the 20 GiB one
    try std.testing.expectEqual([3]Fake{ .{ .adds = 1, .commits = 1 }, .{ .adds = 1, .commits = 1 }, .{ .adds = 2, .commits = 1 } }, f);
    const state: Fake.Buffer = .{ .id = &ids[4], .len = 15 * GiB };
    try std.testing.expect(h.join(&.{state}));
    h.flush(); // into the third part, the lightest
    try std.testing.expectEqual([3]Fake{ .{ .adds = 1, .commits = 1 }, .{ .adds = 1, .commits = 1 }, .{ .adds = 3, .commits = 2 } }, f);
    h.leave(weights[0]); // out of the first part only
    try std.testing.expectEqual([3]Fake{ .{ .adds = 1, .removes = 1, .commits = 2 }, .{ .adds = 1, .commits = 1 }, .{ .adds = 3, .commits = 2 } }, f);
    const late: Fake.Buffer = .{ .id = &ids[5], .len = GiB };
    try std.testing.expect(h.join(&.{late}));
    h.flush(); // the emptied first part is now the lightest
    try std.testing.expectEqual(Fake{ .adds = 2, .removes = 1, .commits = 3 }, f[0]);
    h.leave(state); // from the part it joined at the flush
    try std.testing.expectEqual(Fake{ .adds = 3, .removes = 1, .commits = 3 }, f[2]);
    try std.testing.expectEqual([3]u64{ GiB, 30 * GiB, 20 * GiB + 64 }, h.parts.bytes[0..3].*);
}

test "parts: one part for a model under an eighth of RAM, up to six for the 70% limit" {
    const GiB: u64 = 1 << 30;
    const p = Parts(FakeSet, Fake.Buffer);
    const id: u8 = 0;
    try std.testing.expectEqual(@as(usize, 1), p.countFor(&.{.{ .id = &id, .len = 20 * GiB }}, 256 * GiB));
    try std.testing.expectEqual(@as(usize, 6), p.countFor(&.{ .{ .id = &id, .len = 155 * GiB }, .{ .id = &id, .len = 9 * GiB } }, 256 * GiB));
    try std.testing.expectEqual(@as(usize, 6), p.countFor(&.{.{ .id = &id, .len = 400 * GiB }}, 256 * GiB));
    try std.testing.expectEqual(@as(usize, 1), p.countFor(&.{.{ .id = &id, .len = 400 * GiB }}, null));
    const huge: Fake.Buffer = .{ .id = &id, .len = std.math.maxInt(u64) };
    try std.testing.expectEqual(@as(usize, 6), p.countFor(&.{ huge, huge }, 256 * GiB)); // saturates, never overflows
}
