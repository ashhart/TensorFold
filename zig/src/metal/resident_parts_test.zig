//! Multi-part residency distribution, part-count saturation, alias accounting and trace-count tests.
const std = @import("std");
const resident = @import("resident.zig");
const Held = resident.Held;
const Parts = resident.Parts;
const tracing = resident.trace;

fn zero() f64 {
    return 0;
}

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

test "residency allocation: aliased load buffers count once against the initial bound" {
    const gib: u64 = 1 << 30;
    const ids: [2]u8 = @splat(0);
    const weights: Fake.Buffer = .{ .id = &ids[0], .len = 100 * gib };
    const scratch: Fake.Buffer = .{ .id = &ids[1], .len = 64 };
    var f: Fake = .{};
    const opened = try Held(FakeSet, Fake.Buffer).init(std.testing.allocator, std.testing.io, .one(.{ .f = &f }), &.{ weights, weights }, scratch, "alias", 256 * gib);
    try std.testing.expect(opened != null);
    var h = opened.?;
    defer h.deinit();
    try std.testing.expectEqual(100 * gib + 64, h.bytes);
    try std.testing.expectEqual(@as(u32, 2), h.members.count());
    try std.testing.expectEqual(Fake{ .adds = 2, .commits = 1 }, f);
}

test "residency allocation: repeated later aliases consume room only once and release their own bytes" {
    const gib: u64 = 1 << 30;
    const ids: [3]u8 = @splat(0);
    const weights: Fake.Buffer = .{ .id = &ids[0], .len = 100 * gib };
    const scratch: Fake.Buffer = .{ .id = &ids[1], .len = 64 };
    const cache: Fake.Buffer = .{ .id = &ids[2], .len = 45 * gib };
    var f: Fake = .{};
    var h = (try Held(FakeSet, Fake.Buffer).init(std.testing.allocator, std.testing.io, .one(.{ .f = &f }), &.{weights}, scratch, "alias", 256 * gib)).?;
    defer h.deinit();
    try std.testing.expect(h.join(&.{ cache, cache, weights }));
    try std.testing.expectEqual(145 * gib + 64, h.bytes);
    h.flush();
    try std.testing.expectEqual(Fake{ .adds = 3, .commits = 2 }, f);
    h.leave(cache);
    try std.testing.expectEqual(100 * gib + 64, h.bytes);
    try std.testing.expect(h.join(&.{cache}));
    h.leave(cache);
    try std.testing.expectEqual(100 * gib + 64, h.bytes);
}

test "residency trace: actual set mutations exclude duplicate, pending and cancelled joins" {
    const a = std.testing.allocator;
    const t = try tracing.Trace.create(a, zero);
    defer t.release();
    const ids: [4]u8 = @splat(0);
    const scratch: Fake.Buffer = .{ .id = &ids[0], .len = 64 };
    const one: Fake.Buffer = .{ .id = &ids[1], .len = 64 };
    const cancelled: Fake.Buffer = .{ .id = &ids[2], .len = 64 };
    var f: Fake = .{};
    var h = (try Held(FakeSet, Fake.Buffer).init(a, std.testing.io, .one(.{ .f = &f }), &.{}, scratch, "test", 256 * (1 << 30))).?;
    defer h.deinit();
    h.trace = t;
    try std.testing.expect(h.join(&.{ one, one, cancelled }));
    h.leave(cancelled);
    try std.testing.expectEqual(tracing.Counts{}, t.counts);
    h.flush();
    h.flush();
    try std.testing.expect(h.join(&.{one}));
    try std.testing.expectEqual(tracing.Counts{ .joins = 1, .commits = 1 }, t.counts);
    h.leave(one);
    h.leave(one);
    try std.testing.expectEqual(tracing.Counts{ .joins = 1, .leaves = 1, .commits = 2 }, t.counts);
}

test "residency trace: a multipart flush counts one commit per changed part, matching the sets' own commits" {
    const GiB: u64 = 1 << 30;
    const a = std.testing.allocator;
    const t = try tracing.Trace.create(a, zero);
    defer t.release();
    var f: [3]Fake = .{ .{}, .{}, .{} };
    var parts: Held(FakeSet, Fake.Buffer).Split = .{ .n = 3 };
    for (parts.sets[0..3], &f) |*s, *x| s.* = .{ .f = x };
    const ids: [8]u8 = @splat(0);
    const weights = [_]Fake.Buffer{ .{ .id = &ids[0], .len = 30 * GiB }, .{ .id = &ids[1], .len = 20 * GiB }, .{ .id = &ids[2], .len = 10 * GiB } };
    const scratch: Fake.Buffer = .{ .id = &ids[3], .len = 64 };
    var h = (try Held(FakeSet, Fake.Buffer).init(a, std.testing.io, parts, &weights, scratch, "test", 256 * GiB)).?;
    defer h.deinit();
    h.trace = t;
    const before = f[0].commits + f[1].commits + f[2].commits;
    // Two late buffers land in two different light parts: two real commits, not one.
    const late = [_]Fake.Buffer{ .{ .id = &ids[4], .len = 15 * GiB }, .{ .id = &ids[5], .len = 15 * GiB } };
    try std.testing.expect(h.join(&late));
    h.flush();
    const flushed = f[0].commits + f[1].commits + f[2].commits - before;
    try std.testing.expectEqual(@as(usize, 2), flushed);
    try std.testing.expectEqual(tracing.Counts{ .joins = 2, .commits = 2 }, t.counts);
    // A leave commits only its own part.
    h.leave(late[0]);
    try std.testing.expectEqual(tracing.Counts{ .joins = 2, .leaves = 1, .commits = 3 }, t.counts);
    try std.testing.expectEqual(@as(usize, 3), f[0].commits + f[1].commits + f[2].commits - before);
    // A flush with nothing waiting commits and counts nothing.
    h.flush();
    try std.testing.expectEqual(tracing.Counts{ .joins = 2, .leaves = 1, .commits = 3 }, t.counts);
}
