//! Production VMM calls recorded at the HIP ABI: permissions, publication, zeroing and retirement.
const std = @import("std");
const pages = @import("kv_pages.zig");
const mock = @import("kv_pages_fault_test.zig");
const calls = &mock.calls;
const expect = std.testing.expect;
const equal = std.testing.expectEqual;

fn tag(at: usize, kind: u8) !void {
    try expect(at < calls.used);
    try equal(kind, calls.trace[at].kind);
}

fn tags(at: usize, want: []const u8) !void {
    for (want, at..) |kind, i| try tag(i, kind);
}

fn mappedBatch(start: usize) !usize {
    try tag(start, 'S');
    var i: usize = start + 1;
    while (i < calls.used and calls.trace[i].kind == 'M') : (i += 2) {
        try tag(i + 1, 'A');
        try equal(calls.trace[i].at, calls.trace[i + 1].at);
        try equal(@as(usize, 64), calls.trace[i].bytes);
        try equal(@as(usize, 64), calls.trace[i + 1].bytes);
    }
    const n = (i - start - 1) / 2;
    try expect(n > 0);
    // The existing post-map wait is followed by the free's device waits, then the first zeroing write.
    try tags(i, "SSFS");
    i += 4;
    for (0..n) |p| {
        try tag(i + p, 'C');
        try equal(calls.trace[start + 1 + p * 2].at, calls.trace[i + p].at);
        try equal(@as(usize, 64), calls.trace[i + p].bytes);
    }
    try tag(i + n, 'S');
    try equal(i + n + 1, calls.used);
    return n;
}

fn retiredBatch(n: usize) !void {
    try tag(0, 'S');
    for (1..n + 1) |i| {
        try tag(i, 'U');
        try equal(@as(usize, 64), calls.trace[i].bytes);
    }
    try tags(n + 1, "SFS");
    try equal(n + 4, calls.used);
}

test "HIP KV retirement: fixed pages, multi-run growth and same-address remap publish before zeroing" {
    mock.start();
    defer mock.finish();
    calls.device = 3;
    var runtime = mock.Calls.runtime();
    const shared = try pages.Shared.initDevice(std.testing.allocator, &runtime, mock.Calls.virtual(), 128);
    defer shared.deinit();
    calls.used = 0;
    const slot = try pages.Slot.init(shared, mock.layout());
    defer slot.deinit();
    _ = try mappedBatch(0);
    for ([_]usize{ 16, 100 }) |len| {
        calls.used = 0;
        try slot.admit(100, len);
        try expect(try mappedBatch(0) > 1);
        var separate_runs = false;
        var i: usize = 3;
        while (i < calls.used and calls.trace[i].kind == 'M') : (i += 2)
            separate_runs = separate_runs or calls.trace[i].at != calls.trace[i - 2].at + 64;
        try expect(separate_runs);
    }
    calls.used = 0;
    try slot.cover(100);
    try equal(@as(usize, 0), calls.used);
    const grown = slot.grown.items.len;
    calls.used = 0;
    slot.release();
    try retiredBatch(grown);
    calls.used = 0;
    try slot.admit(100, 100);
    try equal(grown, try mappedBatch(0));
    try expect(!shared.pending);
}

test "HIP KV retirement: device waits drain both streams before physical pages move between slots" {
    mock.start();
    defer mock.finish();
    var runtime = mock.Calls.runtime();
    const layout = mock.layout();
    const fixed = pages.pagesFor(layout, 0, 64);
    const grown = pages.pagesFor(layout, 100, 64) - fixed;
    const shared = try pages.Shared.initDevice(std.testing.allocator, &runtime, mock.Calls.virtual(), 2 * fixed + grown);
    defer shared.deinit();
    const first = try pages.Slot.init(shared, layout);
    defer first.deinit();
    const second = try pages.Slot.init(shared, layout);
    defer second.deinit();
    try first.admit(100, 100);
    try equal(@as(usize, 0), shared.pool.available());
    var previous: [128]u32 = undefined;
    for (first.grown.items, 0..) |p, i| previous[i] = first.ids[p];
    // Non-null streams remain busy across the spare buffer's null-stream wait; only device sync drains both.
    calls.active_streams = 3;
    calls.used = 0;
    first.release();
    try retiredBatch(grown);
    try equal(@as(u8, 0), calls.active_streams);
    try equal(grown, shared.pool.available());
    calls.active_streams = 2;
    calls.used = 0;
    try second.admit(100, 100);
    try equal(grown, try mappedBatch(0));
    try equal(@as(u8, 0), calls.active_streams);
    for (second.grown.items) |p| try expect(std.mem.indexOfScalar(u32, previous[0..grown], second.ids[p]) != null);
    try expect(second.base != first.base);
}

test "HIP KV retirement: publication failures retain mappings and leases without issuing a zeroing write" {
    for (0..4) |fault| {
        mock.start();
        defer mock.finish();
        var runtime = mock.Calls.runtime();
        const shared = try pages.Shared.initDevice(std.testing.allocator, &runtime, mock.Calls.virtual(), 128);
        defer shared.deinit();
        const slot = try pages.Slot.init(shared, mock.layout());
        defer {
            mock.resetFaults();
            slot.deinit();
        }
        try slot.admit(100, 16);
        const covered = slot.covered;
        const available = shared.pool.available();
        const leased = slot.grow.ids.items.len;
        const mapped = calls.mapped.count();
        switch (fault) {
            0 => calls.free_fails = true,
            1 => calls.fail_after_free = true,
            2 => calls.fail_replenish = true,
            3 => calls.fail_spare_sync = true,
            else => unreachable,
        }
        calls.used = 0;
        try std.testing.expectError(error.KvFlush, slot.cover(100));
        try expect(shared.failed and shared.pending);
        try equal(covered, slot.covered);
        try expect(calls.mapped.count() > mapped and slot.grow.ids.items.len > leased);
        try equal(available, shared.pool.available());
        for (calls.trace[0..calls.used]) |ev| try expect(ev.kind != 'C' and ev.kind != 'U');
        for (slot.ids, 0..) |id, p| if (id != std.math.maxInt(u32)) {
            try equal(@as(?usize, @intFromPtr(shared.handles[id])), calls.mapped.get(slot.base + p * 64));
        };
        try std.testing.expectError(error.KvRetirement, slot.cover(100));
        mock.resetFaults();
        calls.used = 0;
        slot.release();
        // Completion of an earlier free cannot cover subsequent unmaps: retirement needs a fresh free afterwards.
        var last_unmap: usize = 0;
        var last_flush: usize = 0;
        for (calls.trace[0..calls.used], 0..) |ev, i| {
            if (ev.kind == 'U') last_unmap = i;
            if (ev.kind == 'F') last_flush = i;
        }
        try expect(last_unmap > 0 and last_flush > last_unmap);
        try expect(!shared.pending);
        try equal(shared.pool.total() - pages.pagesFor(mock.layout(), 0, 64), shared.pool.available());
    }
}

test "HIP KV retirement: failed access rolls back before retry flushes and republishes every run" {
    mock.start();
    defer mock.finish();
    var runtime = mock.Calls.runtime();
    const shared = try pages.Shared.initDevice(std.testing.allocator, &runtime, mock.Calls.virtual(), 128);
    defer shared.deinit();
    const slot = try pages.Slot.init(shared, mock.layout());
    defer slot.deinit();
    try slot.admit(100, 16);
    const mapped = calls.mapped.count();
    calls.access_fails = true;
    calls.used = 0;
    try std.testing.expectError(error.HipFailed, slot.cover(100));
    try equal(mapped, calls.mapped.count());
    try expect(shared.pending and !shared.failed);
    try tags(0, "SMAU");
    try equal(@as(usize, 4), calls.used);
    mock.resetFaults();
    calls.used = 0;
    try slot.cover(100);
    // The prior rollback is invalidated before reuse; the new mappings are separately invalidated before zeroing.
    try tags(0, "SSFS");
    try tag(4, 'M');
    _ = try mappedBatch(3);
}
