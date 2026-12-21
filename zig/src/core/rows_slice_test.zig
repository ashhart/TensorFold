//! Sliced gather: per-file staging cap, slice bounds, verify-before-free and mid-job abandons (#3370 PR 1).
const std = @import("std");
const platform = @import("sys");
const pc = @import("prompt_cache.zig");
const rows = @import("rows_store.zig");
const Peak = @import("rows_peak_allocator.zig").Peak;
const fx = @import("rows_async_fixture.zig");
const waits = @import("rows_test_wait.zig");
const Fixture = fx.Fixture;
const Hold = fx.Gate;
const t = std.testing;

fn keepQueued(x: *Fixture, tokens: []const u32, at: u32) !void {
    x.f.prompt = tokens;
    x.f.at = at;
    try t.expect(x.s.keep(tokens, at, null, x.f.starts, x.f.spans));
}

fn waitUntil(check: anytype) !void {
    const end = waits.deadline();
    while (!check.done()) {
        if (rows.write.nowNs() >= end) return error.WaitTimedOut;
        rows.write.io.nap();
    }
}

/// A family whose kept rows a borrow holds live (Metal GLM's borrowed keeps).
fn borrowable(_: *anyopaque, _: pc.Saved) bool {
    return true;
}

/// The entry kept at `at`; the fixture keeps one state per position.
fn entryAt(x: *Fixture, at: u32) usize {
    for (x.s.entries.items, 0..) |e, i| if (e.at == at) return i;
    unreachable;
}

test "rows slice: a cold save larger than the per-file permit hashes equal to bounded eviction staging and restores" {
    for ([_]bool{ false, true }) |planned| for ([_]bool{ false, true }) |verify| {
        const whole = try Fixture.open("slice-whole", .evicted, false, 9 << 20);
        defer whole.close();
        const sliced = try Fixture.open("slice-cap", .off, false, 6000);
        defer sliced.close();
        var peak: Peak = .{ .child = std.heap.page_allocator };
        sliced.r.sliced.payload_allocator = peak.allocator();
        sliced.r.verify = verify;
        const tokens = fx.prompt(201);
        for ([_]*Fixture{ whole, sliced }) |x| {
            x.f.spans = &.{.{ 400, 450 }};
            x.f.planned = planned;
            x.f.starts = if (planned) &.{ 0, 256, 512, 768, 1000 } else &.{};
            x.s.rules.planned = planned;
            x.r.keying.planned = planned;
            try x.keep(&tokens, 1000);
        }
        whole.s.remove(0);
        try whole.settle();
        try t.expectEqual(@as(u64, 0), sliced.r.counts.skipped);
        try sliced.idle(1);
        try t.expectEqual(@as(u64, 0), sliced.r.counts.skipped);
        try t.expectEqual(@as(usize, 1), sliced.r.states.items.len);
        try t.expectEqual(@as(usize, 0), peak.snapshot().live);
        try t.expect(peak.snapshot().peak <= sliced.r.staging_bytes);
        if (verify) {
            try t.expectEqual(@as(u64, 1), sliced.r.counts.verified);
            try t.expectEqual(@as(u64, 0), sliced.r.counts.differed);
        }
        const d = platform.c.opendir(whole.r.dir) orelse return error.OpenFailed;
        defer _ = platform.c.closedir(d);
        var checked: usize = 0;
        while (platform.c.readdir(d)) |ent| {
            const name = std.mem.sliceTo(&ent.name, 0);
            if (!std.mem.endsWith(u8, name, ".st") and !std.mem.endsWith(u8, name, ".blk")) continue;
            try t.expectEqual(try fx.digest(whole.r.dir, name), try fx.digest(sliced.r.dir, name));
            checked += 1;
        }
        try t.expect(checked > 3);
        try t.expectEqual(@as(usize, 0), fx.files(sliced.r.dir, ".part"));
        const saved = try rows.read.read(sliced.r, 0);
        defer sliced.f.snapshots().vtable.drop(&sliced.f, saved);
        try sliced.f.snapshots().vtable.restore(&sliced.f, null, saved);
        try t.expect(sliced.f.restored_ok);
    };
}

test "rows slice: one step gathers one slice and peak staged payload stays under the cap while the worker is held" {
    const x = try Fixture.open("slice-peak", .off, false, 6000);
    defer x.close();
    var peak: Peak = .{ .child = std.heap.page_allocator };
    x.r.sliced.payload_allocator = peak.allocator();
    var hold: Hold = .{};
    defer hold.release.store(true, .release);
    x.r.file_io = hold.io();
    const tokens = fx.prompt(202);
    try keepQueued(x, &tokens, 1000);
    try t.expect(rows.write.stepBudget(x.r, 0));
    try t.expectEqual(@as(usize, 1), x.f.gathered);
    try t.expect(x.r.sliced.active != null);
    try Hold.wait(&hold.entered);
    // Keep stepping while the worker is blocked on file 0: the cap must stop gathering at or under 6000 bytes.
    var steps: usize = 0;
    while (rows.write.stepBudget(x.r, 0)) : (steps += 1) try t.expect(steps < 16);
    try t.expect(x.r.sliced.active != null);
    try t.expect(peak.snapshot().peak <= x.r.staging_bytes);
    try t.expect(x.r.worker.?.slicedUsed() <= x.r.staging_bytes);
    try t.expect(!rows.write.ready(x.r));
    hold.release.store(true, .release);
    try x.idle(1);
    try t.expect(x.r.sliced.active == null);
    try t.expectEqual(@as(usize, 0), peak.snapshot().live);
    try t.expect(peak.snapshot().peak <= x.r.staging_bytes);
    try t.expectEqual(@as(u64, 0), x.r.worker.?.bytes());
    try t.expectEqual(@as(usize, 1), x.r.states.items.len);
}

test "rows slice: a single file larger than the whole permit goes alone once earlier payloads free" {
    const x = try Fixture.open("slice-alone", .off, false, 1024);
    defer x.close();
    var peak: Peak = .{ .child = std.heap.page_allocator };
    x.r.sliced.payload_allocator = peak.allocator();
    const tokens = fx.prompt(203);
    try x.keep(&tokens, 1000);
    try x.idle(1);
    try t.expectEqual(@as(u64, 0), x.r.counts.skipped);
    try t.expectEqual(@as(usize, 1), x.r.states.items.len);
    try t.expectEqual(@as(usize, 0), peak.snapshot().live);
    try t.expect(peak.snapshot().peak > x.r.staging_bytes);
    try t.expect(peak.snapshot().peak < x.s.entries.items[0].bytes);
    const saved = try rows.read.read(x.r, 0);
    defer x.f.snapshots().vtable.drop(&x.f, saved);
    try x.f.snapshots().vtable.restore(&x.f, null, saved);
    try t.expect(x.f.restored_ok);
}

test "rows slice: an entry leaving RAM mid-job abandons cleanly with no files, no .part and no dangling entry" {
    for ([_]rows.Spill{ .off, .finish }) |spill| {
        const x = try Fixture.open("slice-drop", spill, false, 1 << 20);
        defer x.close();
        var peak: Peak = .{ .child = std.heap.page_allocator };
        x.r.sliced.payload_allocator = peak.allocator();
        var hold: Hold = .{};
        defer hold.release.store(true, .release);
        x.r.file_io = hold.io();
        const tokens = fx.prompt(204);
        try keepQueued(x, &tokens, 1000);
        try t.expect(rows.write.stepBudget(x.r, 0));
        try t.expect(x.r.sliced.active != null);
        try Hold.wait(&hold.entered);
        x.s.remove(0);
        try t.expect(x.r.sliced.active == null);
        try t.expectEqual(@as(usize, 0), x.f.live);
        try t.expectEqual(@as(u64, 1), x.r.sliced.abandoned);
        hold.release.store(true, .release);
        try x.settle();
        try t.expectEqual(@as(usize, 0), x.r.states.items.len);
        try t.expectEqual(@as(usize, 0), fx.files(x.r.dir, ".st"));
        try t.expectEqual(@as(usize, 0), fx.files(x.r.dir, ".blk"));
        try t.expectEqual(@as(usize, 0), fx.files(x.r.dir, ".part"));
        try t.expectEqual(@as(u64, 0), x.r.admission.reserved);
        try t.expectEqual(@as(u64, 0), x.r.worker.?.bytes());
        try t.expectEqual(@as(usize, 0), peak.snapshot().live);
        try t.expectEqual(@as(u64, 1), x.r.counts.failed);
        try t.expectEqual(error.EntryDropped, x.r.failures.records[0].?.err);
    }
}

test "rows slice: a gather OOM abandons with no publication and leaves the disk-floor brake and daily bytes alone" {
    const x = try Fixture.open("slice-oom", .off, false, 1 << 20);
    defer x.close();
    var failing: std.testing.FailingAllocator = .init(std.heap.page_allocator, .{ .fail_index = 0 });
    x.r.sliced.payload_allocator = failing.allocator();
    const tokens = fx.prompt(215);
    try keepQueued(x, &tokens, 1000);
    try t.expect(rows.write.stepBudget(x.r, 0));
    try t.expect(x.r.sliced.active == null);
    try t.expectEqual(@as(u64, 1), x.r.sliced.abandoned);
    try x.settle();
    try t.expectEqual(@as(u64, 1), x.r.counts.failed);
    try t.expectEqual(error.OutOfMemory, x.r.failures.records[0].?.err);
    try t.expectEqual(@as(u64, 0), x.r.counts.written);
    try t.expectEqual(@as(usize, 0), x.r.states.items.len);
    try t.expectEqual(@as(usize, 0), fx.files(x.r.dir, ".st"));
    try t.expectEqual(@as(usize, 0), fx.files(x.r.dir, ".blk"));
    try t.expectEqual(@as(usize, 0), fx.files(x.r.dir, ".part"));
    try t.expectEqual(@as(u64, 0), x.r.admission.reserved);
    // Nothing was published, so a host OOM is not a full disk: no free-disk brake, no daily bytes.
    try t.expectEqual(@as(u8, 0), x.r.admission.failures);
    try t.expectEqual(@as(u64, 0), x.r.admission.retry_at);
}

test "rows slice: an image losing its pages mid-job abandons with no files, no .part and nothing to find" {
    const Whole = struct {
        var ok: bool = true;
        fn check(_: *anyopaque, _: pc.Saved) bool {
            return ok;
        }
    };
    Whole.ok = true;
    const x = try Fixture.open("slice-not-whole", .off, false, 1 << 20);
    defer x.close();
    var peak: Peak = .{ .child = std.heap.page_allocator };
    x.r.sliced.payload_allocator = peak.allocator();
    var img = x.r.img.*;
    img.whole = Whole.check;
    x.r.img = &img;
    const tokens = fx.prompt(205);
    try keepQueued(x, &tokens, 1000);
    try t.expect(rows.write.stepBudget(x.r, 0));
    try t.expect(x.r.sliced.active != null);
    // Let the worker seal file 0 to a .part file and free its payload before the image loses its pages.
    try waitUntil(struct {
        r: *rows.Rows,
        fn done(self: @This()) bool {
            return self.r.worker.?.slicedUsed() == 0;
        }
    }{ .r = x.r });
    try t.expectEqual(@as(usize, 1), fx.files(x.r.dir, ".part"));
    try t.expectEqual(@as(usize, 0), peak.snapshot().live);
    Whole.ok = false;
    try t.expect(rows.write.stepBudget(x.r, 0));
    try t.expect(x.r.sliced.active == null);
    try t.expectEqual(@as(u64, 1), x.r.sliced.abandoned);
    try x.settle();
    try t.expectEqual(@as(usize, 0), x.r.states.items.len);
    try t.expectEqual(@as(usize, 0), fx.files(x.r.dir, ".st"));
    try t.expectEqual(@as(usize, 0), fx.files(x.r.dir, ".blk"));
    try t.expectEqual(@as(usize, 0), fx.files(x.r.dir, ".part"));
    try t.expectEqual(@as(u64, 0), x.r.admission.reserved);
    try t.expectEqual(@as(usize, 0), peak.snapshot().live);
    try t.expectEqual(error.NotWhole, x.r.failures.records[0].?.err);
    const reopened = try rows.Rows.open(fx.a, x.f.snapshots(), .{ .root = x.root, .identity = 7, .cap = 1 << 30, .daily = 1 << 30, .floor = 0, .lookahead = 1 });
    defer reopened.deinit();
    try t.expectEqual(@as(usize, 0), reopened.states.items.len);
    try t.expectEqual(@as(usize, 0), reopened.blocks.count());
}

test "rows slice: clear, forgetAll and deinit under a running sliced job leave no file, no .part and nothing to find" {
    const Mode = enum { clear, forget, deinit };
    for ([_]Mode{ .clear, .forget, .deinit }) |mode| {
        const x = try Fixture.open("slice-close", .off, false, 1 << 20);
        var closed = false;
        defer if (!closed) x.close();
        const dir_copy = try fx.a.dupeSentinel(u8, x.r.dir, 0);
        defer fx.a.free(dir_copy);
        const root_copy = try fx.a.dupe(u8, x.root);
        defer fx.a.free(root_copy);
        var peak: Peak = .{ .child = std.heap.page_allocator };
        x.r.sliced.payload_allocator = peak.allocator();
        const tokens = fx.prompt(206);
        try keepQueued(x, &tokens, 1000);
        try t.expect(rows.write.stepBudget(x.r, 0));
        try t.expect(x.r.sliced.active != null);
        try waitUntil(struct {
            r: *rows.Rows,
            fn done(self: @This()) bool {
                return self.r.worker.?.slicedUsed() == 0;
            }
        }{ .r = x.r });
        try t.expectEqual(@as(usize, 1), fx.files(dir_copy, ".part"));
        try t.expectEqual(@as(usize, 0), peak.snapshot().live);
        switch (mode) {
            .clear => {
                x.s.clear();
                try t.expect(x.r.sliced.active == null);
                try t.expectEqual(@as(usize, 0), x.r.states.items.len);
                try t.expectEqual(@as(usize, 0), fx.files(dir_copy, ".st"));
                try t.expectEqual(@as(usize, 0), fx.files(dir_copy, ".blk"));
                try t.expectEqual(@as(usize, 0), fx.files(dir_copy, ".part"));
                try t.expectEqual(@as(usize, 0), peak.snapshot().live);
            },
            .forget => {
                _ = x.r.forgetAll();
                try t.expect(x.r.sliced.active == null);
                try x.settle();
                try t.expectEqual(@as(usize, 0), x.r.states.items.len);
                try t.expectEqual(@as(usize, 0), fx.files(dir_copy, ".st"));
                try t.expectEqual(@as(usize, 0), fx.files(dir_copy, ".blk"));
                try t.expectEqual(@as(usize, 0), fx.files(dir_copy, ".part"));
                try t.expectEqual(@as(usize, 0), peak.snapshot().live);
            },
            .deinit => {
                x.s.deinit();
                x.r.deinit();
                closed = true;
                defer {
                    @import("prompt_imprint_test.zig").rmTree(x.root);
                    fx.a.free(x.root);
                    fx.a.destroy(x);
                }
                try t.expectEqual(@as(usize, 0), fx.files(dir_copy, ".st"));
                try t.expectEqual(@as(usize, 0), fx.files(dir_copy, ".blk"));
                try t.expectEqual(@as(usize, 0), fx.files(dir_copy, ".part"));
                try t.expectEqual(@as(usize, 0), peak.snapshot().live);
                const reopened = try rows.Rows.open(fx.a, x.f.snapshots(), .{ .root = root_copy, .identity = 7, .cap = 1 << 30, .daily = 1 << 30, .floor = 0, .lookahead = 1 });
                defer reopened.deinit();
                try t.expectEqual(@as(usize, 0), reopened.states.items.len);
                try t.expectEqual(@as(usize, 0), reopened.blocks.count());
            },
        }
    }
}

test "rows slice: an eviction beside an active sliced job uses its separate allowance without deadlocking" {
    const x = try Fixture.sized("slice-evict-beside", .finish, false, 6000, 1100);
    defer x.close();
    const first = fx.prompt(207);
    const second = fx.prompt(208);
    try keepQueued(x, &first, 1000);
    try keepQueued(x, &second, 1000);
    // Start slicing `second` (newest) for one file, then evict `first` (still queued) into the eviction allowance.
    try t.expect(rows.write.stepBudget(x.r, 0));
    try t.expect(x.r.sliced.active != null);
    x.s.remove(0); // evicts `first`, which was kept first at index 0
    try t.expectEqual(@as(usize, 2), x.r.worker.?.pending());
    try x.idle(2);
    try t.expectEqual(@as(u64, 0), x.r.counts.skipped);
    try t.expectEqual(@as(usize, 2), x.r.states.items.len);
}

test "rows slice: an eviction sharing an abandoned sliced job's blocks still publishes with no MissingBlock" {
    const x = try Fixture.sized("slice-evict-abandoned", .finish, false, 6000, 1100);
    defer x.close();
    // One shared 512-token block and the own-state file fit the bounded two-slot handoff while I/O is held.
    x.r.keying.block = 512;
    var hold: Hold = .{};
    defer hold.release.store(true, .release);
    x.r.file_io = hold.io();
    const first = fx.prompt(211);
    var second = fx.prompt(212);
    @memcpy(second[0..513], first[0..513]); // their first two blocks are the same files
    try keepQueued(x, &first, 900);
    try t.expect(rows.write.stepBudget(x.r, 0)); // the sliced save starts and gathers one file
    try t.expect(x.r.sliced.active != null);
    try Hold.wait(&hold.entered);
    // Evicting the sibling stages its whole image while the sliced save still owes the shared blocks.
    try keepQueued(x, &second, 1000);
    x.s.remove(entryAt(x, 1000));
    // Evicting the sliced save's own entry abandons its gather, so its promise of those blocks is void.
    x.s.remove(entryAt(x, 900));
    try t.expect(x.r.sliced.active == null);
    try t.expectEqual(@as(u64, 1), x.r.sliced.abandoned);
    hold.release.store(true, .release);
    try x.settle();
    for (x.r.failures.records) |rec| if (rec) |f| try t.expect(f.err != error.MissingBlock);
    try t.expectEqual(@as(u64, 1), x.r.counts.failed); // the abandoned gather alone
    try t.expectEqual(error.EntryDropped, x.r.failures.records[0].?.err);
    try t.expectEqual(@as(u64, 1), x.r.counts.writes);
    try t.expectEqual(@as(usize, 1), x.r.states.items.len);
    try t.expectEqual(x.r.blocks.count(), fx.files(x.r.dir, ".blk"));
    try t.expectEqual(@as(usize, 0), fx.files(x.r.dir, ".part"));
    const saved = try rows.read.read(x.r, 0);
    defer x.f.snapshots().vtable.drop(&x.f, saved);
}

test "rows slice: an eviction that gathers a live sliced job's blocks too publishes each block once" {
    const x = try Fixture.sized("slice-evict-shared", .finish, false, 6000, 1100);
    defer x.close();
    // One shared 512-token block and the own-state file fit the bounded two-slot handoff while I/O is held.
    x.r.keying.block = 512;
    var hold: Hold = .{};
    defer hold.release.store(true, .release);
    x.r.file_io = hold.io();
    const first = fx.prompt(213);
    var second = fx.prompt(214);
    @memcpy(second[0..513], first[0..513]);
    try keepQueued(x, &first, 900);
    try t.expect(rows.write.stepBudget(x.r, 0));
    try t.expect(x.r.sliced.active != null);
    try Hold.wait(&hold.entered);
    // The sibling's eviction stages the shared blocks it cannot trust the live gather for; both keep going.
    try keepQueued(x, &second, 1000);
    x.s.remove(entryAt(x, 1000));
    hold.release.store(true, .release);
    try x.idle(2);
    try x.settle();
    try t.expectEqual(@as(u64, 0), x.r.counts.failed);
    try t.expectEqual(@as(usize, 2), x.r.states.items.len);
    try t.expectEqual(x.r.blocks.count(), fx.files(x.r.dir, ".blk"));
    try t.expectEqual(@as(usize, 0), fx.files(x.r.dir, ".part"));
    // The blocks both jobs gathered are written once: the bytes charged match the unique files on disk.
    var on_disk: u64 = 0;
    var it = x.r.blocks.iterator();
    while (it.next()) |kv| on_disk += kv.value_ptr.bytes;
    for (x.r.states.items) |s| on_disk += s.own;
    try t.expectEqual(on_disk, x.r.counts.written);
}

test "rows slice: hostBytes and startup plan name the sliced cap plus every whole-image allowance" {
    const off = try Fixture.sized("slice-plan-off", .off, false, 1 << 20, 1100);
    defer off.close();
    const on = try Fixture.sized("slice-plan-on", .finish, false, 1 << 20, 1100);
    defer on.close();
    const borrowed = try Fixture.sized("slice-plan-borrowed", .off, false, 1 << 20, 1100);
    defer borrowed.close();
    var image = borrowed.r.img.*;
    image.transient = borrowable;
    borrowed.r.img = &image;
    try t.expectEqual(off.r.staging_bytes, rows.write.hostBytes(off.r));
    try t.expectEqual(on.r.staging_bytes + rows.write.slice.evictionAllowance(on.r), rows.write.hostBytes(on.r));
    try t.expectEqual(borrowed.r.staging_bytes + rows.write.slice.evictionAllowance(borrowed.r), rows.write.hostBytes(borrowed.r));
    var b1: [rows.write.slice.plan_len]u8 = undefined;
    var b2: [rows.write.slice.plan_len]u8 = undefined;
    var b3: [rows.write.slice.plan_len]u8 = undefined;
    const s1 = rows.write.formatHostPlan(off.r, &b1);
    const s2 = rows.write.formatHostPlan(on.r, &b2);
    const s3 = rows.write.formatHostPlan(borrowed.r, &b3);
    // Both branches qualify the sliced cap's own oversized-file rule; the whole-image pool is separate.
    try t.expectEqualStrings("staging permits up to 1 MiB host RAM, shared by every save, one gathering at a time; one file over the sliced cap may go alone in its pool, and retained restore scratch is extra", s1);
    try t.expect(std.mem.indexOf(u8, s1, "eviction") == null);
    try t.expectEqualStrings("staging permits up to 10 MiB host RAM, shared by every save, one gathering at a time (1 MiB sliced + 9 MiB eviction; one file over the sliced cap may go alone in its pool, and retained restore scratch is extra)", s2);
    try t.expectEqualStrings("staging permits up to 10 MiB host RAM, shared by every save, one gathering at a time (1 MiB sliced + 9 MiB borrowed whole images; one file over the sliced cap may go alone in its pool, and retained restore scratch is extra)", s3);
    // A MiB ceiling rounds up: a one-byte permit is never named as zero.
    const tiny = try Fixture.sized("slice-plan-tiny", .off, false, 1, 0);
    defer tiny.close();
    var b4: [rows.write.slice.plan_len]u8 = undefined;
    try t.expectEqualStrings("staging permits up to 1 MiB host RAM, shared by every save, one gathering at a time; one file over the sliced cap may go alone in its pool, and retained restore scratch is extra", rows.write.formatHostPlan(tiny.r, &b4));
    // The sum saturates and the worst-case numbers still fit the plan buffer.
    const max = try Fixture.sized("slice-plan-max", .finish, false, std.math.maxInt(u64), 1100);
    defer max.close();
    var b5: [rows.write.slice.plan_len]u8 = undefined;
    const s5 = rows.write.formatHostPlan(max.r, &b5);
    try t.expectEqual(std.math.maxInt(u64), rows.write.hostBytes(max.r));
    try t.expect(std.mem.indexOf(u8, s5, "staging permits up to 17592186044416 MiB host RAM") != null);
    try t.expect(std.mem.indexOf(u8, s5, "17592186044416 MiB eviction") != null);
}

/// A monotonic admission clock and a free-space answer, so a brake is visible as one fixed tick.
const ReviewDisk = struct {
    fn tick() ?u64 {
        return 100;
    }
    fn free(_: [:0]const u8) ?u64 {
        return 1 << 30;
    }
    fn use(x: *Fixture) void {
        x.r.admission.clock = tick;
        x.r.admission.free = free;
    }
};

test "rows slice: a worker write failure brakes even when the entry is dropped before reap" {
    for ([_]bool{ false, true }) |drop| {
        var hold: Hold = .{ .mode = .full };
        const x = try Fixture.open("slice-io-abandon", .off, false, 1 << 20);
        defer x.close();
        defer hold.release.store(true, .release);
        ReviewDisk.use(x);
        x.r.file_io = hold.io();
        const tokens = fx.prompt(216);
        try keepQueued(x, &tokens, 1000);
        try t.expect(rows.write.stepBudget(x.r, 0));
        try Hold.wait(&hold.entered);
        try t.expect(x.r.sliced.active != null);
        hold.release.store(true, .release);
        try Hold.wait(&x.r.sliced.active.?.job.done);
        if (drop) {
            x.s.remove(0);
            try t.expectEqual(@as(u64, 1), x.r.sliced.abandoned);
        }
        try x.settle();
        try t.expectEqual(error.NoSpaceLeft, x.r.failures.records[0].?.err);
        try t.expectEqual(@as(u64, 0), x.r.admission.reserved);
        try t.expectEqual(@as(u64, 0), x.r.worker.?.bytes());
        try t.expectEqual(@as(u64, 0), x.r.counts.written);
        try t.expectEqual(@as(usize, 0), fx.files(x.r.dir, ".part"));
        try t.expectEqual(@as(u8, 1), x.r.admission.failures);
        try t.expectEqual(@as(u64, 101), x.r.admission.retry_at);
    }
}

test "rows slice: a write failure that follows a cancel still brakes" {
    var hold: Hold = .{ .mode = .full };
    const x = try Fixture.open("slice-fail-after-cancel", .off, false, 1 << 20);
    defer x.close();
    defer hold.release.store(true, .release);
    ReviewDisk.use(x);
    x.r.file_io = hold.io();
    const tokens = fx.prompt(221);
    try keepQueued(x, &tokens, 1000);
    try t.expect(rows.write.stepBudget(x.r, 0));
    try Hold.wait(&hold.entered);
    x.s.remove(0); // cancels the gather while the append in progress cannot see the flag
    try t.expectEqual(@as(u64, 1), x.r.sliced.abandoned);
    hold.release.store(true, .release); // the append that was in progress fails with NoSpaceLeft
    try x.settle();
    try t.expectEqual(error.NoSpaceLeft, x.r.failures.records[0].?.err);
    try t.expectEqual(@as(u8, 1), x.r.admission.failures);
    try t.expectEqual(@as(u64, 101), x.r.admission.retry_at);
    try t.expectEqual(@as(u64, 0), x.r.admission.reserved);
    try t.expectEqual(@as(usize, 0), fx.files(x.r.dir, ".part"));
}

test "rows slice: genuine final rename failure charges all physically written bytes" {
    const x = try Fixture.open("slice-rename", .off, false, 1 << 20);
    defer x.close();
    ReviewDisk.use(x);
    const tokens = fx.prompt(218);
    try keepQueued(x, &tokens, 1000);
    try t.expect(rows.write.stepBudget(x.r, 0));
    const job = x.r.sliced.active.?.job;
    while (x.r.sliced.active != null) try t.expect(rows.write.stepBudget(x.r, 0));
    try Hold.wait(&job.done);
    try t.expectEqual(@as(?anyerror, null), job.failure);
    var block_bytes: u64 = 0;
    for (job.blocks()) |b| block_bytes += b.bytes;
    try t.expect(block_bytes > 0);
    const total_written = job.physical_written;
    try t.expect(total_written > block_bytes);
    const chain = @import("rows_chain.zig");
    var buf: [1200]u8 = undefined;
    const dest = try std.fmt.bufPrintSentinel(&buf, "{s}/{s}.st", .{ x.r.dir, &chain.hex(job.name) }, 0);
    try t.expectEqual(@as(c_int, 0), platform.c.mkdir(dest, 0o700));
    try x.settle();
    try t.expectEqual(error.RowsWrite, x.r.failures.records[0].?.err);
    try t.expectEqual(@as(usize, 0), x.r.states.items.len);
    try t.expectEqual(total_written, x.r.counts.written);
    try t.expectEqual(total_written, x.r.written().bytes);
    try t.expectEqual(@as(usize, 0), fx.files(x.r.dir, ".blk"));
    try t.expectEqual(@as(usize, 0), fx.files(x.r.dir, ".part"));
    try t.expectEqual(@as(u64, 0), x.r.admission.reserved);
    try t.expectEqual(@as(u64, 101), x.r.admission.retry_at);
}

test "rows slice: a dependent MissingBlock leaves the earlier write brake armed" {
    var hold: Hold = .{ .mode = .first_fails };
    const x = try Fixture.open("slice-missing", .off, false, 1 << 20);
    defer x.close();
    defer hold.release.store(true, .release);
    ReviewDisk.use(x);
    x.r.file_io = hold.io();
    const tokens = fx.prompt(219);
    try keepQueued(x, &tokens, 1000);
    try t.expect(rows.write.stepBudget(x.r, 0));
    try Hold.wait(&hold.entered);
    while (x.r.sliced.active != null) try t.expect(rows.write.stepBudget(x.r, 0));
    try keepQueued(x, &tokens, 900);
    try t.expect(rows.write.stepBudget(x.r, 0));
    while (x.r.sliced.active != null) try t.expect(rows.write.stepBudget(x.r, 0));
    try t.expectEqual(@as(usize, 2), x.r.worker.?.pending());
    hold.release.store(true, .release);
    try x.settle();
    try t.expectEqual(error.NoSpaceLeft, x.r.failures.records[0].?.err);
    try t.expectEqual(error.MissingBlock, x.r.failures.records[1].?.err);
    try t.expectEqual(@as(u64, 0), x.r.admission.reserved);
    try t.expect(x.r.counts.written > 0);
    try t.expectEqual(x.r.written().bytes, x.r.counts.written);
    try t.expectEqual(@as(u64, 101), x.r.admission.retry_at);
}

test {
    _ = @import("rows_slice_floor_test.zig");
}
