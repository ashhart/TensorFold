//! Cadence floor, default-off byte-identity, spill modes, env validation, and owned-starts leak tests.
const std = @import("std");
const platform = @import("sys");
const pc = @import("prompt_cache.zig");
const rows = @import("rows_store.zig");
const waits = @import("rows_test_wait.zig");
const fx = @import("rows_async_fixture.zig");
const Fake = @import("rows_fake.zig").Fake;
const rmTree = @import("prompt_imprint_test.zig").rmTree;
const t = std.testing;
const gpa = t.allocator;

const Harness = struct {
    root: []u8,
    f: Fake,
    s: pc.Store,
    r: *rows.Rows,

    fn open(tag: []const u8, spill: rows.Spill, sync: bool, planned: bool, policy: ?rows.cadence.Policy) !*Harness {
        const h = try gpa.create(Harness);
        errdefer gpa.destroy(h);
        const tmp = if (platform.c.getenv("TMPDIR")) |p| std.mem.span(p) else "/tmp";
        const root = try std.fmt.allocPrint(gpa, "{s}/tf-cad-floor-{s}-{d}", .{ tmp, tag, platform.c.getpid() });
        errdefer gpa.free(root);
        h.* = .{ .root = root, .f = .{ .gpa = gpa, .planned = planned }, .s = undefined, .r = undefined };
        h.s = pc.Store.init(gpa, h.f.snapshots(), .{ .lookahead = 1, .min_prompt = 0, .min_gap = 1, .planned = planned }, 1 << 30);
        errdefer h.s.deinit();
        h.r = try rows.attach(gpa, &h.s, .{
            .root = root,
            .identity = 19,
            .cap = 1 << 30,
            .floor = 0,
            .daily = 1 << 30,
            .lookahead = 1,
            .planned = planned,
            .spill = spill,
            .sync_writes = sync,
            .staging_bytes = 2 << 20,
            .cadence = policy,
        });
        return h;
    }

    fn close(h: *Harness) void {
        h.s.deinit();
        h.r.deinit();
        rmTree(h.root);
        gpa.free(h.root);
        gpa.destroy(h);
    }

    fn keepAt(h: *Harness, tokens: []const u32, born: u32, at: u32, starts: []const u32) !void {
        h.f.prompt = tokens;
        h.f.at = at;
        h.f.starts = starts;
        try t.expect(h.s.keepBorn(tokens, born, at, null, starts, h.f.spans));
    }

    fn drainSync(h: *Harness) void {
        while (rows.write.step(h.r)) {}
    }
};

fn makeSeq(seed: u32, comptime len: usize) [len]u32 {
    var out: [len]u32 = undefined;
    for (&out, 0..) |*x, i| x.* = seed *% 10007 +% @as(u32, @intCast(i));
    return out;
}

fn dirFilesSorted(dir: [:0]const u8) !std.ArrayList([]u8) {
    var out: std.ArrayList([]u8) = .empty;
    errdefer {
        for (out.items) |name| gpa.free(name);
        out.deinit(gpa);
    }
    const d = platform.c.opendir(dir) orelse return error.OpenFailed;
    defer _ = platform.c.closedir(d);
    while (platform.c.readdir(d)) |ent| {
        const name = std.mem.sliceTo(&ent.name, 0);
        if (!std.mem.endsWith(u8, name, ".st") and !std.mem.endsWith(u8, name, ".blk")) continue;
        try out.append(gpa, try gpa.dupe(u8, name));
    }
    std.mem.sort([]u8, out.items, {}, struct {
        fn lt(_: void, a: []u8, b: []u8) bool {
            return std.mem.lessThan(u8, a, b);
        }
    }.lt);
    return out;
}

test "rows cadence: default-off produces byte-identical files, counts, queue, and spill behavior" {
    const off = try Harness.open("default-off", .finish, true, true, .{});
    defer off.close();
    const unset = try Harness.open("default-unset", .finish, true, true, null);
    defer unset.close();
    const p1 = makeSeq(1, 1000);
    const p2 = makeSeq(2, 1000);
    const starts = [_]u32{ 0, 256, 512, 600, 768, 900 };
    for ([_]*Harness{ off, unset }) |h| {
        try h.keepAt(&p1, 1000, 600, &starts);
        try t.expectEqual(@as(usize, 1), h.r.queue.items.len);
        try t.expectEqual(@as(usize, 0), h.r.cadence.deferred.items.len);
        h.drainSync();
        try h.keepAt(&p1, 1000, 900, &starts);
        try h.keepAt(&p2, 1000, 600, &starts);
        h.s.remove(0);
        _ = rows.write.drain(h.r, waits.deadline());
    }
    try t.expectEqual(off.r.counts, unset.r.counts);
    try t.expectEqual(@as(u64, 3), off.r.counts.writes);
    try t.expectEqual(@as(u64, 0), off.r.counts.skipped);
    try t.expectEqual(@as(u64, 0), off.r.counts.failed);
    try t.expectEqual(@as(usize, 3), off.r.states.items.len);
    try t.expectEqual(off.r.states.items.len, unset.r.states.items.len);
    var saw_900 = false;
    var count_600: usize = 0;
    for (off.r.states.items) |st| {
        if (st.at == 900) saw_900 = true;
        if (st.at == 600) count_600 += 1;
    }
    try t.expect(saw_900);
    try t.expectEqual(@as(usize, 2), count_600);
    var a_files = try dirFilesSorted(off.r.dir);
    defer {
        for (a_files.items) |n| gpa.free(n);
        a_files.deinit(gpa);
    }
    var b_files = try dirFilesSorted(unset.r.dir);
    defer {
        for (b_files.items) |n| gpa.free(n);
        b_files.deinit(gpa);
    }
    try t.expectEqual(a_files.items.len, b_files.items.len);
    for (a_files.items, b_files.items) |an, bn| {
        try t.expectEqualStrings(an, bn);
        try t.expectEqual(try fx.digest(off.r.dir, an), try fx.digest(unset.r.dir, bn));
    }
}

test "rows cadence: min_tokens floor uses Entry.at strictly, never born or lookahead tokens.len" {
    const policy: rows.cadence.Policy = .{ .min_tokens = 600 };
    const h = try Harness.open("floor-at", .finish, true, false, policy);
    defer h.close();
    const p = makeSeq(10, 900);
    // at=599 has born=900 and tokens.len=600 (at + lookahead=1), yet stays strictly below min_tokens=600.
    try h.keepAt(&p, 900, 599, &.{});
    try t.expectEqual(@as(usize, 1), h.s.entries.items.len);
    try t.expectEqual(@as(u32, 599), h.s.entries.items[0].at);
    try t.expectEqual(@as(usize, 600), h.s.entries.items[0].tokens.len);
    try t.expectEqual(@as(u32, 900), h.s.entries.items[0].born);
    try t.expectEqual(@as(usize, 0), h.r.queue.items.len);
    try t.expectEqual(@as(usize, 0), h.r.cadence.deferred.items.len);
    try t.expectEqual(@as(u64, 0), h.r.counts.skipped);
    try t.expectEqual(@as(u64, 0), h.r.counts.writes);
    // Neither eviction (spill) nor clean drain writes a sub-floor entry.
    h.s.remove(0);
    try t.expectEqual(@as(u64, 0), h.r.counts.writes);
    try t.expectEqual(@as(u64, 0), h.r.counts.skipped);
    try h.keepAt(&p, 900, 599, &.{});
    try t.expectEqual(@as(usize, 0), rows.write.drain(h.r, waits.deadline()));
    try t.expectEqual(@as(u64, 0), h.r.counts.writes);
    try t.expectEqual(@as(u64, 0), h.r.counts.skipped);
    // Exactly at=600 meets the floor and seeds immediately.
    try h.keepAt(&p, 900, 600, &.{});
    try t.expectEqual(@as(usize, 1), h.r.queue.items.len);
    h.drainSync();
    try t.expectEqual(@as(u64, 1), h.r.counts.writes);
    try t.expectEqual(@as(u32, 600), h.r.states.items[0].at);
}

test "rows cadence: Spill.off, Spill.evicted, and Spill.finish handle below-floor and deferred entries" {
    const policy: rows.cadence.Policy = .{ .min_tokens = 500, .min_new_tokens = 400 };
    const p = makeSeq(20, 1000);
    // Spill.off drops deferred entry on eviction without writing it.
    {
        const h = try Harness.open("spill-off", .off, true, false, policy);
        defer h.close();
        try h.keepAt(&p, 1000, 400, &.{});
        try h.keepAt(&p, 1000, 500, &.{});
        h.drainSync();
        try h.keepAt(&p, 1000, 650, &.{});
        try t.expectEqual(@as(usize, 1), h.r.cadence.deferred.items.len);
        h.s.remove(2);
        try t.expectEqual(@as(usize, 0), h.r.cadence.deferred.items.len);
        try t.expectEqual(@as(u64, 1), h.r.counts.writes);
    }
    // Spill.evicted keeps cold seed queued until eviction/drain and spills deferred entry on eviction.
    {
        const h = try Harness.open("spill-evicted", .evicted, true, false, policy);
        defer h.close();
        try h.keepAt(&p, 1000, 400, &.{});
        try h.keepAt(&p, 1000, 500, &.{});
        try t.expect(!rows.write.pending(h.r) and !rows.write.step(h.r));
        try h.keepAt(&p, 1000, 650, &.{});
        try t.expectEqual(@as(usize, 1), h.r.cadence.deferred.items.len);
        // Sub-floor eviction writes nothing.
        h.s.remove(0);
        try t.expectEqual(@as(u64, 0), h.r.counts.writes);
        // Deferred entry eviction promotes and spills it.
        h.s.remove(1);
        try t.expectEqual(@as(usize, 0), h.r.cadence.deferred.items.len);
        try t.expectEqual(@as(u64, 1), h.r.counts.writes);
        try t.expectEqual(@as(u32, 650), h.r.states.items[0].at);
    }
    // Spill.finish writes cold seed on idle and spills deferred entry on eviction.
    {
        const h = try Harness.open("spill-finish", .finish, true, false, policy);
        defer h.close();
        try h.keepAt(&p, 1000, 500, &.{});
        try t.expect(rows.write.pending(h.r));
        h.drainSync();
        try t.expectEqual(@as(u64, 1), h.r.counts.writes);
        try h.keepAt(&p, 1000, 650, &.{});
        try t.expect(!rows.write.pending(h.r));
        h.s.remove(1);
        try t.expectEqual(@as(u64, 2), h.r.counts.writes);
        try t.expectEqual(@as(u32, 650), h.r.states.items[1].at);
    }
}

test "rows cadence leak: deferred planned starts are released on spill, failed write, drop, clear, forgetAll, deinit" {
    const policy: rows.cadence.Policy = .{ .min_tokens = 512, .min_new_tokens = 512 };
    const p = makeSeq(30, 1200);
    const starts = [_]u32{ 0, 256, 512, 640, 768, 896, 1024 };
    // 1. Spill promotion succeeds (sync and async): cloned starts must not leak.
    for ([_]bool{ true, false }) |sync| {
        const h = try Harness.open(if (sync) "leak-spill-sync" else "leak-spill-async", .finish, sync, true, policy);
        defer h.close();
        try h.keepAt(&p, 1200, 512, &starts);
        if (sync) h.drainSync() else {
            _ = rows.write.step(h.r);
            while (h.r.worker) |w| {
                rows.write.reap(h.r);
                if (w.pending() == 0) break;
                rows.write.io.nap();
            }
        }
        try h.keepAt(&p, 1200, 768, &starts);
        try t.expectEqual(@as(usize, 1), h.r.cadence.deferred.items.len);
        try t.expect(h.r.cadence.deferred.items[0].starts.len > 0);
        h.s.remove(1);
        if (!sync) while (h.r.worker) |w| {
            rows.write.reap(h.r);
            if (w.pending() == 0) break;
            rows.write.io.nap();
        };
        try t.expectEqual(@as(usize, 0), h.r.cadence.deferred.items.len);
        try t.expectEqual(@as(u64, 2), h.r.counts.writes);
    }
    // 2. Spill promotion hits failed write (sync GatherFailed and async I/O failure): cloned starts must not leak.
    for ([_]bool{ true, false }) |sync| {
        const h = try Harness.open(if (sync) "leak-fail-sync" else "leak-fail-async", .finish, sync, true, policy);
        defer h.close();
        try h.keepAt(&p, 1200, 512, &starts);
        if (sync) h.drainSync() else {
            _ = rows.write.step(h.r);
            while (h.r.worker) |w| {
                rows.write.reap(h.r);
                if (w.pending() == 0) break;
                rows.write.io.nap();
            }
        }
        try h.keepAt(&p, 1200, 768, &starts);
        try t.expectEqual(@as(usize, 1), h.r.cadence.deferred.items.len);
        try t.expect(h.r.cadence.deferred.items[0].starts.len > 0);
        h.f.gathers = 0;
        h.s.remove(1);
        try t.expectEqual(@as(usize, 0), h.r.cadence.deferred.items.len);
        try t.expect(h.r.counts.failed > 0 or h.r.counts.skipped > 0);
    }
    // 3. Failed async worker I/O after staging a promoted deferred entry on drain: zero leak.
    {
        const h = try Harness.open("leak-drain-iofail", .off, false, true, policy);
        defer h.close();
        try h.keepAt(&p, 1200, 512, &starts);
        _ = rows.write.step(h.r);
        while (h.r.worker) |w| {
            rows.write.reap(h.r);
            if (w.pending() == 0) break;
            rows.write.io.nap();
        }
        var gate: fx.Gate = .{ .mode = .full };
        gate.release.store(true, .release);
        h.r.file_io = gate.io();
        if (h.r.worker) |w| w.io = gate.io();
        try h.keepAt(&p, 1200, 768, &starts);
        try t.expectEqual(@as(usize, 1), h.r.cadence.deferred.items.len);
        try t.expect(h.r.cadence.deferred.items[0].starts.len > 0);
        _ = rows.write.drain(h.r, waits.deadline());
        try t.expectEqual(@as(usize, 0), h.r.cadence.deferred.items.len);
        try t.expectEqual(@as(u64, 1), h.r.counts.failed);
    }
    // 4. Drop (Spill.off eviction), Store.clear() (including borrowed entry), forgetAll(), and deinit(): zero leak.
    {
        const h = try Harness.open("leak-drop-clear", .off, true, true, policy);
        defer h.close();
        try h.keepAt(&p, 1200, 512, &starts);
        h.drainSync();
        try h.keepAt(&p, 1200, 640, &starts);
        try h.keepAt(&p, 1200, 768, &starts);
        try t.expectEqual(@as(usize, 2), h.r.cadence.deferred.items.len);
        h.s.remove(1);
        try t.expectEqual(@as(usize, 1), h.r.cadence.deferred.items.len);
        _ = h.r.forgetAll();
        try t.expectEqual(@as(usize, 0), h.r.cadence.deferred.items.len);
        try h.keepAt(&p, 1200, 512, &starts);
        h.drainSync();
        try h.keepAt(&p, 1200, 640, &starts);
        const borrowed = h.s.entries.items[h.s.entries.items.len - 1];
        borrowed.borrowers += 1;
        h.s.clear();
        try t.expectEqual(@as(usize, 0), h.r.cadence.deferred.items.len);
        h.s.release(borrowed);
    }
    // 5. deinit() with pending deferred entries (r.deinit before s.deinit and vice versa): zero leak.
    {
        const h = try Harness.open("leak-deinit", .off, true, true, policy);
        try h.keepAt(&p, 1200, 512, &starts);
        h.drainSync();
        try h.keepAt(&p, 1200, 768, &starts);
        try t.expectEqual(@as(usize, 1), h.r.cadence.deferred.items.len);
        h.s.disk = null;
        h.r.deinit();
        h.s.deinit();
        rmTree(h.root);
        gpa.free(h.root);
        gpa.destroy(h);
    }
}

test "rows cadence env: strict u32 validation fails fast before creating dir with error.InvalidEnvironment" {
    const names = [_][:0]const u8{ "TF_IMPRINT_MIN_TOKENS", "TF_IMPRINT_MIN_NEW_TOKENS", "TF_IMPRINT_MIN_TURNS" };
    var saved: [names.len]?[:0]u8 = @splat(null);
    for (names, 0..) |name, i| if (platform.c.getenv(name)) |v| {
        saved[i] = try gpa.dupeSentinel(u8, std.mem.span(v), 0);
    };
    defer for (names, saved) |name, prev| {
        if (prev) |v| {
            _ = platform.env.setenv(name, v.ptr, 1);
            gpa.free(v);
        } else _ = platform.env.unsetenv(name);
    };
    for (names) |name| _ = platform.env.unsetenv(name);
    // Valid env values parse strictly into Policy via Rows.open.
    try t.expectEqual(@as(c_int, 0), platform.env.setenv("TF_IMPRINT_MIN_TOKENS", "4096", 1));
    try t.expectEqual(@as(c_int, 0), platform.env.setenv("TF_IMPRINT_MIN_NEW_TOKENS", "2048", 1));
    try t.expectEqual(@as(c_int, 0), platform.env.setenv("TF_IMPRINT_MIN_TURNS", "4", 1));
    {
        const h = try Harness.open("env-valid", .off, true, false, null);
        defer h.close();
        try t.expectEqual(@as(u32, 4096), h.r.cadence.policy.min_tokens);
        try t.expectEqual(@as(u32, 2048), h.r.cadence.policy.min_new_tokens);
        try t.expectEqual(@as(u32, 4), h.r.cadence.policy.min_turns);
    }
    for (names) |name| _ = platform.env.unsetenv(name);
    // Every malformed spelling fails fast before creating the rows directory.
    const bad = [_][:0]const u8{ "abc", "-1", "+1", "4294967296", "1.5", " 10", "10 ", "10x" };
    var f: Fake = .{ .gpa = gpa };
    const tmp = if (platform.c.getenv("TMPDIR")) |p| std.mem.span(p) else "/tmp";
    const dir = try std.fmt.allocPrintSentinel(gpa, "{s}/tf-cad-badenv-{d}", .{ tmp, platform.c.getpid() }, 0);
    defer {
        rmTree(dir);
        gpa.free(dir);
    }
    for (names) |name| {
        for (bad) |raw| {
            try t.expectEqual(@as(c_int, 0), platform.env.setenv(name, raw, 1));
            try t.expectError(error.InvalidEnvironment, rows.Rows.open(gpa, f.snapshots(), .{
                .root = dir,
                .identity = 77,
                .cap = 1 << 24,
                .floor = 0,
                .daily = 1 << 24,
            }));
            try t.expect(platform.c.opendir(dir) == null);
        }
        _ = platform.env.unsetenv(name);
    }
}

test "rows cadence: default-off transient keep still flushes prior sync job when second sight refuses" {
    const h = try Harness.open("default-off-transient", .off, true, false, .{});
    defer h.close();
    var img = h.r.img.*;
    img.transient = struct {
        fn is(_: *anyopaque, _: pc.Saved) bool {
            return true;
        }
    }.is;
    h.r.img = &img;
    const p1 = makeSeq(50, 700);
    const p2 = makeSeq(51, 700);
    // Keep p1 without transient yet so p1 starts a sync job without immediately finishing it.
    img.transient = null;
    try h.keepAt(&p1, 700, 600, &.{});
    try t.expect(rows.write.step(h.r));
    try t.expect(h.r.job != null);
    // Enable transient and second sight; first sighting of p2 is refused, yet default-off preserves p1's job.
    img.transient = struct {
        fn is(_: *anyopaque, _: pc.Saved) bool {
            return true;
        }
    }.is;
    h.r.second_sight = .{ .configured = true, .enabled = true };
    try h.keepAt(&p2, 700, 600, &.{});
    try t.expect(h.r.job == null);
    try t.expectEqual(@as(u64, 1), h.r.counts.writes);
}

test "rows cadence: second sight and cadence compose cleanly without leaking planned starts" {
    const policy: rows.cadence.Policy = .{ .min_tokens = 512, .min_new_tokens = 512 };
    const h = try Harness.open("second-sight", .off, true, true, policy);
    defer h.close();
    h.r.second_sight = .{ .configured = true, .enabled = true };
    const p = makeSeq(90, 1100);
    const starts = [_]u32{ 0, 256, 512, 768 };
    // First sight at 512 is refused by second sight (0 writes); second sight cold-seeds.
    try h.keepAt(&p, 1100, 512, &starts);
    try t.expectEqual(@as(usize, 0), h.r.queue.items.len);
    try h.keepAt(&p, 1100, 512, &starts);
    try t.expectEqual(@as(usize, 1), h.r.queue.items.len);
    h.drainSync();
    try t.expectEqual(@as(u64, 1), h.r.counts.writes);
    // First sight at 768 is refused by second sight; second sight enters cadence deferred list and flushes on drain.
    try h.keepAt(&p, 1100, 768, &starts);
    try t.expectEqual(@as(usize, 0), h.r.cadence.deferred.items.len);
    try h.keepAt(&p, 1100, 768, &starts);
    try t.expectEqual(@as(usize, 1), h.r.cadence.deferred.items.len);
    try t.expectEqual(@as(usize, 0), rows.write.drain(h.r, waits.deadline()));
    try t.expectEqual(@as(u64, 2), h.r.counts.writes);
}

test "rows cadence: FailingAllocator OOM sweep frees owned starts without leaks" {
    const p1 = makeSeq(110, 1200);
    const p2 = makeSeq(111, 1200);
    const starts = [_]u32{ 0, 256, 512, 600, 640, 680, 720, 768 };
    const spills = [_]rows.Spill{ .off, .evicted, .finish };
    const tmp = if (platform.c.getenv("TMPDIR")) |p| std.mem.span(p) else "/tmp";
    var seq: usize = 0;
    for ([_]bool{ false, true }) |planned| {
        for (spills) |spill| {
            var fail_idx: usize = 0;
            while (fail_idx < 120) : (fail_idx += 1) {
                seq += 1;
                var dir_buf: [256]u8 = undefined;
                const root = try std.fmt.bufPrint(&dir_buf, "{s}/tf-cad-oom-{d}-{d}", .{ tmp, platform.c.getpid(), seq });
                defer rmTree(root);
                var f: Fake = .{ .gpa = gpa, .planned = planned };
                var s = pc.Store.init(gpa, f.snapshots(), .{ .lookahead = 1, .min_prompt = 0, .min_gap = 1, .planned = planned }, 1 << 30);
                var failing = t.FailingAllocator.init(gpa, .{ .fail_index = fail_idx });
                const r = rows.attach(failing.allocator(), &s, .{
                    .root = root,
                    .identity = 31,
                    .cap = 1 << 30,
                    .floor = 0,
                    .daily = 1 << 30,
                    .lookahead = 1,
                    .planned = planned,
                    .spill = spill,
                    .sync_writes = true,
                    .cadence = .{ .min_tokens = 500, .min_new_tokens = 400, .min_turns = 5 },
                }) catch |err| {
                    s.deinit();
                    if (err == error.OutOfMemory) continue;
                    return err;
                };
                defer r.deinit();
                defer s.deinit();
                s.request_gen = 1;
                f.prompt = &p1;
                f.at = 512;
                f.starts = &starts;
                _ = s.keepBorn(&p1, 1200, 512, null, &starts, f.spans);
                while (rows.write.step(r)) {}
                for ([_]u32{ 600, 640, 680 }, 2..) |at, g| {
                    s.request_gen = g;
                    f.at = at;
                    _ = s.keepBorn(&p1, 1200, at, null, &starts, f.spans);
                }
                s.request_gen = 5;
                f.prompt = &p2;
                f.at = 600;
                _ = s.keepBorn(&p2, 1200, 600, null, &starts, f.spans);
                if (s.entries.items.len > 1) s.remove(1);
                _ = rows.write.drain(r, waits.deadline());
                if (!failing.has_induced_failure) break;
            }
        }
    }
}

test "rows cadence: non-cadence refusal still preserves prior sync job; below-floor skips second sight ledger" {
    const h = try Harness.open("refusal-and-ss", .off, true, false, .{ .min_tokens = 512, .min_turns = 100 });
    defer h.close();
    var img = h.r.img.*;
    h.r.img = &img;
    const p1 = makeSeq(210, 700);
    const p2 = makeSeq(211, 700);
    // Start a sync job for p1 without finishing it yet.
    try h.keepAt(&p1, 700, 600, &.{});
    try t.expect(rows.write.step(h.r));
    try t.expect(h.r.job != null);
    // Transient p2 refused by second sight (not cadence) still falls through to preserve prior sync job.
    img.transient = struct {
        fn is(_: *anyopaque, _: pc.Saved) bool {
            return true;
        }
    }.is;
    h.r.second_sight = .{ .configured = true, .enabled = true };
    try h.keepAt(&p2, 700, 600, &.{});
    try t.expect(h.r.job == null);
    try t.expectEqual(@as(u64, 1), h.r.counts.writes);
    // 300 below-floor keeps must not evict p2's first sighting from second sight's 256-slot ledger.
    img.transient = null;
    for (0..300) |i| {
        const small = makeSeq(@intCast(500 + i), 300);
        try h.keepAt(&small, 300, 200, &.{});
    }
    try h.keepAt(&p2, 700, 600, &.{});
    h.drainSync();
    try t.expectEqual(@as(u64, 2), h.r.counts.writes);
}
