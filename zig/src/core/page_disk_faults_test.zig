//! Gated cancellation and codec rollback on the real page tier, tree and worker.
const std = @import("std");
const fixture = @import("prompt_page_disk_test.zig");
const radix = @import("prompt_radix.zig");
const work = @import("page_disk_worker.zig");
const clock = @import("rows_io.zig");
const t = std.testing;
fn wait(flag: *std.atomic.Value(bool)) !void {
    const until = clock.nowNs() + 5 * std.time.ns_per_s;
    while (!flag.load(.acquire)) {
        if (clock.nowNs() > until) return error.DiskTimeout;
        clock.nap();
    }
}
fn unnamed(_: *anyopaque, _: [32]u8) bool {
    return false;
}
fn named(_: *anyopaque, _: [32]u8) bool {
    return true;
}
test "page disk: gated cancellation retries an identical request before its first read completes" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(root);
    var gate: work.ReadGate = .{};
    const r = try fixture.Rig.open(root, fixture.identity_base);
    defer r.close();
    defer gate.proceed.store(true, .release);
    const q = radix.Query.of(&fixture.prompt_a);
    try r.keep(q, 16);
    try r.flush();
    try r.evict(q);
    r.tier.worker.read_gate = &gate;
    r.tier.prefetch(q);
    try wait(&gate.entered);
    const first = r.tier.worker.readJob(r.tier.requestName(q)).?;
    var owner: u8 = 0;
    r.tier.sweep(&owner, unnamed);
    r.tier.prefetch(q);
    const retry = r.tier.worker.readJob(r.tier.requestName(q)) orelse return error.NoRetry;
    try t.expect(retry != first);
    try t.expect(!first.done.load(.acquire));
    try t.expect(!retry.done.load(.acquire));
    try t.expectEqual(@as(usize, 0), r.f.imports);
    gate.proceed.store(true, .release);
    try wait(&first.done);
    try wait(&retry.done);
    try t.expect(first.bundle == null);
    try t.expectEqual(@as(u64, 0), first.charge);
    r.tier.sweep(&owner, named);
    var remaining: usize = 0;
    for (r.tier.worker.slots) |slot| if (slot != null) {
        remaining += 1;
    };
    try t.expectEqual(@as(usize, 1), remaining);
    try t.expect(r.tier.worker.readJob(r.tier.requestName(q)) == retry);
    const expected = r.f.live;
    r.f.live = .{};
    try t.expectEqual(@as(u32, 16), try r.begin(q));
    try t.expectEqualDeep(expected, r.f.live);
    try r.evict(q);
    r.tier.sweep(&owner, unnamed);
    try t.expectEqual(@as(u64, 0), r.tier.worker.read_used);
    try t.expectEqual(@as(usize, 64), r.f.pool.available());
    for (r.tier.worker.slots) |slot| try t.expect(slot == null);
}
test "page disk: a completed read without a bundle is a clean miss" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(root);
    var gate: work.ReadGate = .{};
    const r = try fixture.Rig.open(root, fixture.identity_base);
    defer r.close();
    defer gate.proceed.store(true, .release);
    r.tier.worker.read_gate = &gate;
    const q = radix.Query.of(&fixture.prompt_a);
    const job = try work.fs.a.create(work.Job);
    job.* = .{ .tag = .read, .name = r.tier.requestName(q), .done = .init(true), .taken = true };
    const name = job.name;
    try t.expect(r.tier.worker.submit(job));
    const probe = try work.fs.a.create(work.Job);
    probe.* = .{ .tag = .read, .name = name };
    probe.name[0] ^= 1;
    try t.expect(r.tier.worker.submit(probe));
    try wait(&gate.entered);
    while (!r.tier.worker.mutex.tryLock()) std.Thread.yield() catch {};
    const probe_claimed = probe.taken;
    // Drain a wrongly claimed fixture before reporting ownership, so regressions never free live worker memory.
    if (!probe_claimed) job.done.store(false, .release);
    r.tier.worker.mutex.unlock();
    gate.proceed.store(true, .release);
    if (!probe_claimed) try wait(&job.done);
    try wait(&probe.done);
    r.tier.worker.remove(probe);
    try t.expectEqual(@as(u32, 0), try r.begin(q));
    try t.expect(r.tier.worker.readJob(name) == null);
    try t.expectEqual(@as(u64, 1), r.tier.counts.no_page);
    try t.expectEqual(@as(u64, 0), r.tier.worker.read_used);
    try t.expectEqual(@as(usize, 64), r.f.pool.available());
    try t.expect(probe_claimed);
}
test "page disk: codec faults after one page or a blank snapshot release holds without tree publication" {
    for ([_]bool{ false, true }) |state_fault| {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        const root = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
        defer t.allocator.free(root);
        const r = try fixture.Rig.open(root, fixture.identity_base);
        defer r.close();
        const q = radix.Query.of(&fixture.prompt_a);
        try r.keep(q, 16);
        try r.flush();
        try r.evict(q);
        const drops = r.f.drops;
        if (state_fault) r.f.fail_state = true else r.f.fail_page = 1;
        try t.expectEqual(@as(u32, 0), try r.begin(q));
        try t.expectEqual(@as(usize, if (state_fault) 4 else 1), r.f.imports);
        try t.expectEqual(@as(usize, @intFromBool(state_fault)), r.f.blanks);
        try t.expectEqual(drops + @intFromBool(state_fault), r.f.drops);
        try t.expectEqual(@as(usize, 64), r.f.pool.available());
        try t.expectEqual(@as(usize, 0), r.s.tree.snaps);
        try t.expect(r.s.find(q) == null);
        try t.expectEqual(@as(u64, 0), r.tier.counts.restored);
        try t.expectEqual(@as(u64, 1), r.tier.counts.io);
        try t.expectEqual(@as(u64, 0), r.tier.worker.read_used);
        for (r.tier.worker.slots) |slot| try t.expect(slot == null);
    }
}
