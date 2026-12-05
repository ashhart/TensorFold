//! Opt-in row tiers against the real queue, files and family restore fixture.
const std = @import("std");
const rows = @import("rows_store.zig");
const fixture = @import("rows_async_fixture.zig");
const t = std.testing;

var free_bytes: u64 = 1 << 20;
fn available() ?u64 {
    return free_bytes;
}

test "rows tier: only the second sight queues and writes the same page key" {
    const x = try fixture.Fixture.open("second-sight", .finish, false, 1 << 20);
    defer x.close();
    x.r.second_sight.configured = true;
    x.r.second_sight.enabled = true;
    const p = fixture.prompt(71);
    try x.keep(&p, 900);
    try t.expectEqual(@as(usize, 0), x.r.queue.items.len);
    try t.expectEqual(@as(usize, 0), x.r.states.items.len);
    try t.expectEqual(@as(usize, 0), fixture.files(x.r.dir, ".st"));
    try x.keep(&p, 900);
    try x.keep(&p, 900);
    try x.idle(1);
    try x.settle();
    try t.expectEqual(@as(u64, 1), x.r.counts.writes);
    try t.expectEqual(@as(usize, 1), x.r.states.items.len);
    try t.expectEqual(@as(usize, 1), fixture.files(x.r.dir, ".st"));
    const saved = try rows.read.read(x.r, 0);
    defer x.f.snapshots().vtable.drop(&x.f, saved);
    try x.f.snapshots().vtable.restore(&x.f, null, saved);
    try t.expectEqual(true, x.f.restored_ok);
}

test "rows tier: RAM restore is byte-identical and performs no second SSD read" {
    const x = try fixture.Fixture.open("ram-read-cache", .finish, true, 1 << 20);
    defer x.close();
    x.r.read_cache.configured = true;
    x.r.read_cache.floor_bytes = 64;
    x.r.read_cache.test_gauge = available;
    const p = fixture.prompt(72);
    try x.keep(&p, 900);
    try x.idle(1);
    const first = try rows.read.read(x.r, 0);
    try x.f.snapshots().vtable.restore(&x.f, null, first);
    try t.expect(x.f.restored_ok);
    x.f.snapshots().vtable.drop(&x.f, first);
    try t.expect(x.r.counts.read > 0);
    try t.expect(x.r.read_cache.entries.count() > 0);
    const disk_bytes = x.r.counts.read;
    const second = try rows.read.read(x.r, 0);
    defer x.f.snapshots().vtable.drop(&x.f, second);
    try x.f.snapshots().vtable.restore(&x.f, null, second);
    try t.expect(x.f.restored_ok);
    try t.expectEqual(disk_bytes, x.r.counts.read);
}

test "rows tier: the free-memory floor drops cached real page payloads" {
    const x = try fixture.Fixture.open("ram-read-floor", .finish, true, 1 << 20);
    defer x.close();
    x.r.read_cache.configured = true;
    x.r.read_cache.floor_bytes = 64;
    x.r.read_cache.test_gauge = available;
    const p = fixture.prompt(73);
    try x.keep(&p, 900);
    try x.idle(1);
    const first = try rows.read.read(x.r, 0);
    x.f.snapshots().vtable.drop(&x.f, first);
    try t.expect(x.r.read_cache.entries.count() > 0);
    free_bytes = 63;
    x.r.read_cache.enforce(x.r.gpa);
    try t.expectEqual(@as(usize, 0), x.r.read_cache.entries.count());
    const second = try rows.read.read(x.r, 0);
    defer x.f.snapshots().vtable.drop(&x.f, second);
    try x.f.snapshots().vtable.restore(&x.f, null, second);
    try t.expect(x.f.restored_ok);
}

test "rows tier: second sight never queues a repeatedly touched remote state" {
    const x = try fixture.Fixture.open("remote-second-sight", .evicted, false, 1 << 20);
    defer x.close();
    x.r.second_sight.configured = true;
    x.r.second_sight.enabled = true;
    const remote = fixture.prompt(81);
    x.s.keep_remote = true;
    for (0..3) |_| try x.keep(&remote, 900);
    try t.expectEqual(@as(usize, 0), x.r.queue.items.len);
    try t.expectEqual(@as(usize, 0), x.r.states.items.len);
    const native = fixture.prompt(82);
    x.s.keep_remote = false;
    for (0..3) |_| try x.keep(&native, 900);
    try t.expect(x.r.queue.items.len > 0);
}
