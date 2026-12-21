//! Warm-pass keeps (#10947): an idle warm pass may not evict states newer than the conversation it warms.
const std = @import("std");
const t = std.testing;
const pc = @import("prompt_cache.zig");
const Fake = @import("prompt_cache_fake.zig").Fake;

// Fake.bytes(at) = 100 + at; a 216-byte budget holds exactly two states kept at 8.

test "warm keep: refuses rather than evict a newer foreign state" {
    const gpa = t.allocator;
    var f: Fake = .{ .gpa = gpa };
    var s = pc.Store.init(gpa, f.snapshots(), .{ .min_prompt = 0, .warm = .waits }, 216);
    defer s.deinit();

    const conv_a = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
    const conv_b = [_]u32{ 21, 22, 23, 24, 25, 26, 27, 28, 29, 30 };
    const warm_a = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };

    _ = f.pass(&s, conv_a[0..8], .{});
    try t.expect(s.keepBorn(&conv_a, 8, 8, null, &.{}, &.{}));
    _ = f.pass(&s, conv_b[0..8], .{});
    try t.expect(s.keepBorn(&conv_b, 8, 8, null, &.{}, &.{}));
    try t.expectEqual(@as(u64, 216), s.held);

    s.keep_warm = true;
    defer s.keep_warm = false;
    // Warming conversation A needs 112 bytes; only A's own state is floor-eligible, which frees 108.
    _ = f.pass(&s, &warm_a, .{});
    try t.expect(!s.keepBorn(&warm_a, 12, 12, null, &.{}, &.{}));
    try t.expectEqual(@as(u64, 0), s.counts.evicted);
    try t.expectEqual(@as(u64, 1), s.counts.refused);
    try t.expectEqual(@as(usize, 2), s.entries.items.len);
    try t.expect(s.find(&conv_a, &.{}, &.{}) != null);
    try t.expect(s.find(&conv_b, &.{}, &.{}) != null);
}

test "warm keep: lands over its own superseded state, the newer foreign state stays" {
    const gpa = t.allocator;
    var f: Fake = .{ .gpa = gpa };
    var s = pc.Store.init(gpa, f.snapshots(), .{ .min_prompt = 0, .warm = .waits }, 224);
    defer s.deinit();

    const conv_a = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
    const conv_b = [_]u32{ 21, 22, 23, 24, 25, 26, 27, 28, 29, 30 };
    const warm_a = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    const later_a = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13 };

    _ = f.pass(&s, conv_a[0..8], .{});
    try t.expect(s.keepBorn(&conv_a, 8, 8, null, &.{}, &.{}));
    _ = f.pass(&s, conv_b[0..8], .{});
    try t.expect(s.keepBorn(&conv_b, 8, 8, null, &.{}, &.{}));
    try t.expectEqual(@as(u64, 216), s.held);

    s.keep_warm = true;
    defer s.keep_warm = false;
    _ = f.pass(&s, &warm_a, .{});
    try t.expect(s.keepBorn(&warm_a, 12, 12, null, &.{}, &.{}));
    try t.expectEqual(@as(u64, 1), s.counts.evicted); // only A's own superseded state went
    try t.expectEqual(@as(usize, 2), s.entries.items.len);
    try t.expect(s.find(&conv_b, &.{}, &.{}) != null);
    try t.expect(s.find(&later_a, &.{}, &.{}) != null); // the warm state serves the next turn
}

test "warm keep: still frees stale foreign states older than its conversation" {
    const gpa = t.allocator;
    var f: Fake = .{ .gpa = gpa };
    var s = pc.Store.init(gpa, f.snapshots(), .{ .min_prompt = 0, .warm = .waits }, 216);
    defer s.deinit();

    const conv_b = [_]u32{ 21, 22, 23, 24, 25, 26, 27, 28, 29, 30 };
    const conv_a = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
    const warm_a = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    const later_a = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13 };

    _ = f.pass(&s, conv_b[0..8], .{}); // B idled first: its state is older than A's
    try t.expect(s.keepBorn(&conv_b, 8, 8, null, &.{}, &.{}));
    _ = f.pass(&s, conv_a[0..8], .{});
    try t.expect(s.keepBorn(&conv_a, 8, 8, null, &.{}, &.{}));
    try t.expectEqual(@as(u64, 216), s.held);

    s.keep_warm = true;
    defer s.keep_warm = false;
    _ = f.pass(&s, &warm_a, .{});
    try t.expect(s.keepBorn(&warm_a, 12, 12, null, &.{}, &.{}));
    try t.expectEqual(@as(u64, 2), s.counts.evicted); // A's superseded state and the older B state
    try t.expectEqual(@as(usize, 1), s.entries.items.len);
    try t.expect(s.find(&later_a, &.{}, &.{}) != null); // the warm state serves the next turn
}

test "foreground keep: unchanged, still evicts the newest-wins order" {
    const gpa = t.allocator;
    var f: Fake = .{ .gpa = gpa };
    var s = pc.Store.init(gpa, f.snapshots(), .{ .min_prompt = 0 }, 216);
    defer s.deinit();

    const conv_a = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
    const conv_b = [_]u32{ 21, 22, 23, 24, 25, 26, 27, 28, 29, 30 };
    const next_a = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    const later_a = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13 };

    _ = f.pass(&s, conv_a[0..8], .{});
    try t.expect(s.keepBorn(&conv_a, 8, 8, null, &.{}, &.{}));
    _ = f.pass(&s, conv_b[0..8], .{});
    try t.expect(s.keepBorn(&conv_b, 8, 8, null, &.{}, &.{}));

    // Without keep_warm the same keep evicts A's superseded state and then B's, and lands.
    _ = f.pass(&s, &next_a, .{});
    try t.expect(s.keepBorn(&next_a, 12, 12, null, &.{}, &.{}));
    try t.expectEqual(@as(u64, 2), s.counts.evicted);
    try t.expect(s.find(&later_a, &.{}, &.{}) != null); // the kept end serves the next turn
}

// Warm restores answer to the same floor as warm keeps; rows_fake's states run 8784 B at 500 tokens, 56434 B at 4000.
const rows = @import("rows_store.zig");
const rows_fake = @import("rows_fake.zig");

const disk_rules: pc.Rules = .{ .min_prompt = 0, .min_gap = 1, .lookahead = 1 };

fn diskOptions(root: []const u8) rows.Options {
    return .{ .sync_writes = true, .root = root, .identity = 322, .cap = 1 << 26, .floor = 0, .daily = 1 << 28, .lookahead = 1 };
}

fn seedDisk(root: []const u8, prompt: []const u32) !void {
    var f: rows_fake.Fake = .{ .gpa = t.allocator, .prompt = prompt };
    const r = try rows.Rows.open(t.allocator, f.snapshots(), diskOptions(root));
    defer r.deinit();
    var s = pc.Store.init(t.allocator, f.snapshots(), disk_rules, 1 << 30);
    defer s.deinit();
    s.disk = r;
    f.at = 4000;
    try t.expect(s.keep(prompt, 4000, null, &.{}, &.{}));
    while (rows.write.step(r)) {}
    try t.expectEqual(@as(usize, 1), r.states.items.len);
}

test "warm restore: no own prefix, a full cache: the disk state stays on disk and nothing is evicted" {
    const gpa = t.allocator;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", gpa);
    defer gpa.free(root);
    var prompt: [5000]u32 = undefined;
    for (&prompt, 0..) |*token, i| token.* = @intCast(1 + i % 97);
    try seedDisk(root, &prompt);
    var f: rows_fake.Fake = .{ .gpa = gpa, .prompt = &prompt };
    const r = try rows.Rows.open(gpa, f.snapshots(), diskOptions(root));
    defer r.deinit();
    var s = pc.Store.init(gpa, f.snapshots(), disk_rules, 60000);
    defer s.deinit();
    s.disk = r;

    var conv_b: [501]u32 = undefined;
    var conv_c: [501]u32 = undefined;
    for (&conv_b, 0..) |*token, i| token.* = @intCast(5000 + i);
    for (&conv_c, 0..) |*token, i| token.* = @intCast(6000 + i);
    f.at = 500;
    try t.expect(s.keep(&conv_b, 500, null, &.{}, &.{}));
    try t.expect(s.keep(&conv_c, 500, null, &.{}, &.{}));
    try t.expectEqual(@as(u64, 17568), s.held);

    s.keep_warm = true;
    defer s.keep_warm = false;
    const plan = try s.begin(gpa, &prompt, 4500, &.{}, &.{}, null, &.{});
    defer gpa.free(plan.marks);
    try t.expectEqual(@as(u32, 0), plan.from); // the restore would have displaced live states: refused
    try t.expectEqual(@as(u64, 0), s.counts.evicted);
    try t.expectEqual(@as(usize, 2), s.entries.items.len);
    try t.expectEqual(@as(u64, 0), r.counts.reads);
}

test "warm restore: frees the foreign state older than its conversation, not the newer one" {
    const gpa = t.allocator;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", gpa);
    defer gpa.free(root);
    var prompt: [5000]u32 = undefined;
    for (&prompt, 0..) |*token, i| token.* = @intCast(1 + i % 97);
    try seedDisk(root, &prompt);
    var f: rows_fake.Fake = .{ .gpa = gpa, .prompt = &prompt };
    const r = try rows.Rows.open(gpa, f.snapshots(), diskOptions(root));
    defer r.deinit();
    var s = pc.Store.init(gpa, f.snapshots(), disk_rules, 75000);
    defer s.deinit();
    s.disk = r;

    var conv_b: [501]u32 = undefined;
    var conv_c: [501]u32 = undefined;
    for (&conv_b, 0..) |*token, i| token.* = @intCast(5000 + i);
    for (&conv_c, 0..) |*token, i| token.* = @intCast(6000 + i);
    f.at = 500;
    try t.expect(s.keep(&conv_b, 500, null, &.{}, &.{})); // B: oldest
    f.at = 500;
    try t.expect(s.keep(&prompt, 500, null, &.{}, &.{})); // A's own earlier state
    f.at = 500;
    try t.expect(s.keep(&conv_c, 500, null, &.{}, &.{})); // C: newest
    try t.expectEqual(@as(u64, 26352), s.held);

    s.keep_warm = true;
    defer s.keep_warm = false;
    const plan = try s.begin(gpa, &prompt, 4500, &.{}, &.{}, null, &.{});
    defer gpa.free(plan.marks);
    try t.expectEqual(@as(u32, 4000), plan.from);
    // B went for the restore; the endpoint promise spent A's own states too. C, newer, survived.
    try t.expectEqual(@as(u64, 3), s.counts.evicted);
    try t.expectEqual(@as(usize, 1), s.entries.items.len);
    try t.expect(s.find(&conv_c, &.{}, &.{}) != null);
}
