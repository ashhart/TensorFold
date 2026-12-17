//! Copy-on-write fork, lineage-guarded rollback, pinned snapshots, zero-on-reclaim and allocation-failure tests.

const std = @import("std");
const cp = @import("root.zig");
const fx = @import("cow_prefix_test.zig");

const Allocator = std.mem.Allocator;
const PageId = cp.PageId;
const Token = cp.radix.Token;
const Rig = fx.Rig;
const seqId = fx.seqId;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const expectError = std.testing.expectError;

const tokens = [_]Token{ 11, 12, 13, 14, 21, 22, 23, 24, 31, 32, 33, 34, 41, 42 };

/// Prefills `tokens` for `seq` and opens a branch over the result, holding one reference per block.
fn agent(r: *Rig, seq: u32, model: u64, prompt: []const Token) !cp.cow_fork.Handle {
    var a = try r.tree.attach(r.gpa, seqId(seq), model, prompt);
    defer a.deinit(r.gpa);
    {
        errdefer fx.releaseHeld(r, &a);
        var woken = try r.prefill(&a, prompt, seqId(seq));
        woken.deinit(r.gpa);
    }
    return r.open(&a);
}

fn bytesOf(r: *Rig, pages: []const PageId, out: [][fx.page_bytes]u8) void {
    for (pages, out) |p, *o| o.* = r.store.page(p)[0..fx.page_bytes].*;
}

test "token position overflow preserves the branch, lineage, snapshots and page ownership" {
    var r: Rig = undefined;
    try r.init(std.testing.allocator, 4, 4);
    defer r.deinit();
    const page = try r.pool.acquire();
    @memset(r.store.page(page), 0xa5);
    const limit = std.math.maxInt(u64);
    const h = try r.table.open(r.gpa, &.{page}, limit - 1);
    const snap = try r.table.snapshot(r.gpa, h);
    const before = r.table.branches.items[h.index];
    const gens = try r.gpa.dupe(@TypeOf(r.table.gens.items[0]), r.table.gens.items);
    defer r.gpa.free(gens);
    const snapshot = r.table.snapshots.items[snap.index];
    const meta = r.pool.meta[@backingInt(page)];

    try expectError(error.PositionOverflow, r.table.advance(h, 2));
    try std.testing.expectEqualDeep(before, r.table.branches.items[h.index]);
    try std.testing.expectEqualDeep(gens, r.table.gens.items);
    try std.testing.expectEqualDeep(snapshot, r.table.snapshots.items[snap.index]);
    try std.testing.expectEqualDeep(meta, r.pool.meta[@backingInt(page)]);
    try std.testing.expectEqualSlices(PageId, &.{page}, try r.table.pages(h));
    try expect(std.mem.allEqual(u8, r.store.page(page), 0xa5));
    try expect(try r.table.sameLineage(h, snap));

    try r.table.advance(h, 1);
    try expectEqual(limit, try r.table.tokenLen(h));
    try r.table.advance(h, 0);
    try expectEqual(limit, try r.table.tokenLen(h));
    try expectError(error.PositionOverflow, r.table.advance(h, 1));
    try expectEqual(limit, try r.table.tokenLen(h));
    try expectEqual(before.gen, try r.table.lineageGen(h));
    try std.testing.expectEqualDeep(gens, r.table.gens.items);
    try std.testing.expectEqualDeep(meta, r.pool.meta[@backingInt(page)]);
    try r.table.rollback(r.gpa, h, snap);
    try expectEqual(limit - 1, try r.table.tokenLen(h));
    try r.table.close(r.gpa, h);
    try expectError(error.StaleHandle, r.table.advance(h, limit));
}

test "a fork shares every page; a write copies only the diverged page and the prefix stays bit-identical" {
    var r: Rig = undefined;
    try r.init(std.testing.allocator, 16, 4);
    defer r.deinit();
    const ha = try agent(&r, 1, 5, &tokens);
    const tail = try r.table.appendPage(r.gpa, ha);
    @memset(r.store.page(tail), 0x11);
    try r.table.advance(ha, 2);
    var before: [3][fx.page_bytes]u8 = undefined;
    bytesOf(&r, (try r.table.pages(ha))[0..3], &before);

    const hb = try r.table.forkBranch(r.gpa, ha);
    try expectEqual(@as(u32, 4), r.pool.usedPages());
    try expectEqual(@as(u64, 0), r.store.copies);
    try expectEqual(@as(u64, 14), try r.table.tokenLen(hb));
    for ((try r.table.pages(hb))[0..3]) |p| try expectEqual(@as(u32, 3), r.pool.refcount(p));
    try expectEqual(@as(u32, 2), r.pool.refcount(tail));

    const wb = try r.table.prepareWrite(hb, 3);
    try expectEqual(@as(?PageId, tail), wb.copied_from);
    try expect(wb.page != tail);
    try std.testing.expectEqualSlices(u8, r.store.page(tail), r.store.page(wb.page));
    r.store.page(wb.page)[0] = 0x22;
    try expect(std.mem.allEqual(u8, r.store.page(tail), 0x11));
    const wa = try r.table.prepareWrite(ha, 3);
    try expectEqual(@as(?PageId, null), wa.copied_from);
    try expectEqual(tail, wa.page);
    try expectEqual(@as(u32, 5), r.pool.usedPages());
    try expectEqual(@as(u64, 1), r.store.copies);

    const pa = try r.table.pages(ha);
    const pb = try r.table.pages(hb);
    try std.testing.expectEqualSlices(PageId, pa[0..3], pb[0..3]);
    var after: [3][fx.page_bytes]u8 = undefined;
    bytesOf(&r, pa[0..3], &after);
    try expect(std.mem.eql(u8, std.mem.sliceAsBytes(&before), std.mem.sliceAsBytes(&after)));

    const cached = pb[1];
    const wp = try r.table.prepareWrite(hb, 1);
    try expectEqual(@as(?PageId, cached), wp.copied_from);
    @memset(r.store.page(wp.page), 0x33);
    try std.testing.expectEqualSlices(u8, &before[1], r.store.page(cached));
    var c = try r.tree.attach(r.gpa, seqId(9), 5, &tokens);
    defer c.deinit(r.gpa);
    try expectEqual(cached, c.blocks()[1].page);
    try expectEqual(@as(usize, 3), c.count(.shared));
    fx.releaseHeld(&r, &c);
    try expectError(error.PageIndexOutOfRange, r.table.prepareWrite(ha, 4));
}

test "a snapshot pin forces a copy even for the sole holder" {
    var r: Rig = undefined;
    try r.init(std.testing.allocator, 8, 4);
    defer r.deinit();
    const h = try agent(&r, 1, 5, tokens[0..4]);
    const tail = try r.table.appendPage(r.gpa, h);
    @memset(r.store.page(tail), 0x44);
    const s = try r.table.snapshot(r.gpa, h);
    const w = try r.table.prepareWrite(h, 1);
    try expectEqual(@as(?PageId, tail), w.copied_from);
    @memset(r.store.page(w.page), 0x55);
    try r.table.rollback(r.gpa, h, s);
    try expectEqual(tail, (try r.table.pages(h))[1]);
    try expect(std.mem.allEqual(u8, r.store.page(tail), 0x44));
    try r.table.dropSnapshot(r.gpa, s);
    try expectError(error.StaleSnapshot, r.table.dropSnapshot(r.gpa, s));
}

fn equalLengthForkScenario(gpa: Allocator) !void {
    var r: Rig = undefined;
    try r.init(gpa, 8, 4);
    defer r.deinit();
    const parent = try agent(&r, 1, 5, tokens[0..8]);
    const pre = try r.table.snapshot(gpa, parent);
    const common = try r.table.lineageGen(parent);
    const child = try r.table.forkBranch(gpa, parent);
    const child_gen = try r.table.lineageGen(child);
    var inherited: [2]PageId = undefined;
    @memcpy(&inherited, try r.table.pages(child));
    var original: [2][fx.page_bytes]u8 = undefined;
    bytesOf(&r, &inherited, &original);

    const write = try r.table.prepareWrite(parent, 0);
    @memset(r.store.page(write.page), 0xa5);
    const parent_post = try r.table.snapshot(gpa, parent);
    try expectEqual(@as(u64, 8), try r.table.tokenLen(parent));
    try expect(try r.table.sameLineage(parent, pre));
    try expect(try r.table.sameLineage(child, pre));
    try expect(!try r.table.sameLineage(child, parent_post));
    try expectError(error.LineageMismatch, r.table.rollback(gpa, child, parent_post));
    try expectEqual(child_gen, try r.table.lineageGen(child));
    try expectEqual(@as(u64, 8), try r.table.tokenLen(child));
    try std.testing.expectEqualSlices(PageId, &inherited, try r.table.pages(child));
    var untouched: [2][fx.page_bytes]u8 = undefined;
    bytesOf(&r, try r.table.pages(child), &untouched);
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&original), std.mem.asBytes(&untouched));
    try expect(try r.table.lineageGen(parent) != common);
    try expect(child_gen != common);
    try expect(child_gen != try r.table.lineageGen(parent));

    const child_write = try r.table.prepareWrite(child, 1);
    @memset(r.store.page(child_write.page), 0x5a);
    const child_post = try r.table.snapshot(gpa, child);
    try expect(!try r.table.sameLineage(parent, child_post));
    const parent_gen = try r.table.lineageGen(parent);
    try expectError(error.LineageMismatch, r.table.rollback(gpa, parent, child_post));
    try expectEqual(parent_gen, try r.table.lineageGen(parent));
    try expectEqual(write.page, (try r.table.pages(parent))[0]);
    try expect(std.mem.allEqual(u8, r.store.page(write.page), 0xa5));
    try r.table.rollback(gpa, child, pre);
    try r.table.rollback(gpa, parent, pre);
    for ([_]cp.cow_fork.Handle{ parent, child }) |h| {
        try expectEqual(@as(u64, 8), try r.table.tokenLen(h));
        try std.testing.expectEqualSlices(PageId, &inherited, try r.table.pages(h));
        bytesOf(&r, try r.table.pages(h), &untouched);
        try std.testing.expectEqualSlices(u8, std.mem.asBytes(&original), std.mem.asBytes(&untouched));
    }
}

test "pre-fork snapshots survive while equal-length divergent continuations reject each other's snapshots" {
    try equalLengthForkScenario(std.testing.allocator);
}

test "lineage generations refuse a sibling's or a superseded snapshot at equal token length" {
    var r: Rig = undefined;
    try r.init(std.testing.allocator, 16, 4);
    defer r.deinit();
    const p = try agent(&r, 1, 5, tokens[0..8]);
    const at_fork = try r.table.snapshot(r.gpa, p);
    const a = try r.table.forkBranch(r.gpa, p);
    const b = try r.table.forkBranch(r.gpa, p);
    try expect(try r.table.lineageGen(a) != try r.table.lineageGen(b));

    _ = try r.table.appendPage(r.gpa, a);
    try r.table.advance(a, 3);
    const sa = try r.table.snapshot(r.gpa, a);
    _ = try r.table.appendPage(r.gpa, b);
    try r.table.advance(b, 3);
    try r.table.advance(p, 3);
    const sp = try r.table.snapshot(r.gpa, p);
    try expectEqual(try r.table.tokenLen(a), try r.table.tokenLen(b));

    const b_pages = try r.gpa.dupe(PageId, try r.table.pages(b));
    defer r.gpa.free(b_pages);
    try expectError(error.LineageMismatch, r.table.rollback(r.gpa, b, sa));
    try expectError(error.LineageMismatch, r.table.rollback(r.gpa, b, sp));
    try expectError(error.LineageMismatch, r.table.rollback(r.gpa, p, sa));
    try std.testing.expectEqualSlices(PageId, b_pages, try r.table.pages(b));
    try r.table.rollback(r.gpa, a, sa);
    try r.table.rollback(r.gpa, b, at_fork);
    try expectEqual(@as(u64, 8), try r.table.tokenLen(b));
    try std.testing.expectEqualSlices(PageId, (try r.table.pages(p))[0..2], try r.table.pages(b));

    _ = try r.table.appendPage(r.gpa, a);
    try r.table.advance(a, 4);
    const later = try r.table.snapshot(r.gpa, a);
    try r.table.rollback(r.gpa, a, sa);
    _ = try r.table.appendPage(r.gpa, a);
    try r.table.advance(a, 4);
    try expectEqual(@as(u64, 15), try r.table.tokenLen(a));
    try expectError(error.LineageMismatch, r.table.rollback(r.gpa, a, later));
    try r.table.rollback(r.gpa, a, sa);

    try r.table.close(r.gpa, b);
    try expectError(error.StaleHandle, r.table.rollback(r.gpa, b, at_fork));
    try expectError(error.StaleHandle, r.table.close(r.gpa, b));
}

test "a pinned snapshot blocks eviction and every reclaim zeroes the page before it is reused" {
    var r: Rig = undefined;
    try r.init(std.testing.allocator, 4, 4);
    defer r.deinit();
    const h = try agent(&r, 1, 5, tokens[0..12]);
    const pages = try r.gpa.dupe(PageId, try r.table.pages(h));
    defer r.gpa.free(pages);
    const s = try r.table.snapshot(r.gpa, h);
    try r.table.close(r.gpa, h);
    for (pages) |p| try expect(!r.store.isZero(p));

    try expectEqual(@as(usize, 0), r.tree.evict(r.gpa, 8));
    try expectEqual(@as(usize, 3), r.tree.liveNodes());
    try r.table.dropSnapshot(r.gpa, s);
    const zeroes = r.store.zeroes;
    try expectEqual(@as(usize, 1), r.tree.evict(r.gpa, 1));
    try expectEqual(zeroes + 1, r.store.zeroes);
    try expect(r.store.isZero(pages[2]));
    try expectEqual(@as(usize, 2), r.tree.liveNodes());

    var orphan = try r.tree.attach(r.gpa, seqId(7), 5, tokens[0..12]);
    defer orphan.deinit(r.gpa);
    fx.releaseHeld(&r, &orphan);
    try expectEqual(@as(usize, 0), r.tree.evict(r.gpa, 8));
    var wake = try r.tree.abort(r.gpa, orphan.blocks()[2].node, seqId(7));
    wake.deinit(r.gpa);
    try expectEqual(@as(usize, 2), r.tree.liveNodes());

    const holder = try agent(&r, 3, 5, tokens[0..4]);
    try expectEqual(@as(usize, 1), r.tree.evict(r.gpa, 8));
    try expectEqual(@as(usize, 1), r.tree.liveNodes());
    try r.table.close(r.gpa, holder);
    try expectEqual(@as(usize, 1), r.tree.evict(r.gpa, 8));
    try expectEqual(@as(u32, 0), r.pool.usedPages());
    for (pages) |p| try expect(r.store.isZero(p));

    var sweep: [4]PageId = undefined;
    for (&sweep) |*p| {
        p.* = try r.pool.acquire();
        try expect(r.store.isZero(p.*));
        @memset(r.store.page(p.*), 0xa5);
    }
    try expectError(error.PoolExhausted, r.pool.acquire());
    for (sweep) |p| r.pool.release(p);
    for (sweep) |p| try expect(r.store.isZero(p));
    try expectEqual(@as(u64, 0), r.store.zeroed_while_held);
}

/// Every operation with an allocation in it, run end to end.
fn scenario(gpa: Allocator) !void {
    var r: Rig = undefined;
    try r.init(gpa, 24, 4);
    defer r.deinit();

    var a = try r.tree.attach(gpa, seqId(1), 3, tokens[0..10]);
    defer a.deinit(gpa);
    {
        errdefer fx.releaseHeld(&r, &a);
        var w = try r.tree.attach(gpa, seqId(2), 3, tokens[0..10]);
        w.deinit(gpa);
        var woken = try r.prefill(&a, tokens[0..10], seqId(1));
        defer woken.deinit(gpa);
        try std.testing.expectEqualSlices(cp.SeqId, &.{seqId(2)}, woken.items);
    }
    const ha = try r.open(&a);

    var x = try r.tree.attach(gpa, seqId(3), 3, &tokens);
    defer x.deinit(gpa);
    {
        defer fx.releaseHeld(&r, &x);
        var w = try r.tree.attach(gpa, seqId(4), 3, &tokens);
        w.deinit(gpa);
        var wake = try r.tree.abort(gpa, x.blocks()[2].node, seqId(3));
        defer wake.deinit(gpa);
        try std.testing.expectEqualSlices(cp.SeqId, &.{seqId(4)}, wake.seqs.items);
    }
    const hx = try agent(&r, 4, 3, &tokens);

    const hb = try r.table.forkBranch(gpa, ha);
    _ = try r.table.appendPage(gpa, hb);
    _ = try r.table.prepareWrite(hb, 0);
    const s = try r.table.snapshot(gpa, hb);
    try r.table.advance(hb, 4);
    try r.table.rollback(gpa, hb, s);
    try r.table.dropSnapshot(gpa, s);
    try r.table.close(gpa, hx);
    try r.table.close(gpa, hb);
    _ = r.tree.evict(gpa, 2);
}

const AtomicOp = enum { fork_first_gen, fork_second_gen, snapshot, rollback };

fn atomicAllocationFailures(op: AtomicOp, reuse_slot: bool) !void {
    const gpa = std.testing.allocator;
    var fail_index: usize = 0;
    while (true) : (fail_index += 1) {
        var r: Rig = undefined;
        try r.init(gpa, 8, 4);
        defer r.deinit();
        const parent = try agent(&r, 1, 5, tokens[0..8]);
        const pre = try r.table.snapshot(gpa, parent);
        const is_fork = op == .fork_first_gen or op == .fork_second_gen;
        if (reuse_slot) {
            if (is_fork) {
                const dead = try r.table.forkBranch(gpa, parent);
                try r.table.close(gpa, dead);
            } else {
                const dead = try r.table.snapshot(gpa, parent);
                try r.table.dropSnapshot(gpa, dead);
            }
        }
        try r.table.gens.shrinkAndFreePrecise(gpa, r.table.gens.items.len);
        if (op == .fork_second_gen) {
            try r.table.gens.ensureTotalCapacityPrecise(gpa, r.table.gens.items.len + 1);
        }
        try r.table.branches.shrinkAndFreePrecise(gpa, r.table.branches.items.len);
        try r.table.snapshots.shrinkAndFreePrecise(gpa, r.table.snapshots.items.len);
        const gen = try r.table.lineageGen(parent);
        const gens = try gpa.dupe(@TypeOf(r.table.gens.items[0]), r.table.gens.items);
        defer gpa.free(gens);
        const branch_count = r.table.branches.items.len;
        const snapshot_count = r.table.snapshots.items.len;
        var pages: [2]PageId = undefined;
        @memcpy(&pages, try r.table.pages(parent));
        var meta: [8]cp.page_pool.Meta = undefined;
        @memcpy(&meta, r.pool.meta);
        var bytes: [8 * fx.page_bytes]u8 = undefined;
        @memcpy(&bytes, r.store.bytes);
        const stats = r.pool.stats;
        const free_len = r.pool.freePages();
        var failing = std.testing.FailingAllocator.init(gpa, .{
            .fail_index = fail_index,
            .resize_fail_index = 0,
        });
        const result: anyerror!void = switch (op) {
            .fork_first_gen, .fork_second_gen => blk: {
                const child = r.table.forkBranch(failing.allocator(), parent) catch |err| break :blk err;
                try expect(try r.table.lineageGen(parent) != gen);
                try expect(try r.table.lineageGen(child) != try r.table.lineageGen(parent));
                try expectEqual(gens.len + 2, r.table.gens.items.len);
                break :blk {};
            },
            .snapshot => blk: {
                _ = r.table.snapshot(failing.allocator(), parent) catch |err| break :blk err;
                break :blk {};
            },
            .rollback => r.table.rollback(failing.allocator(), parent, pre),
        };
        if (result) |_| {
            try expect(!failing.has_induced_failure);
            break;
        } else |err| {
            try expectEqual(error.OutOfMemory, err);
            try expect(failing.has_induced_failure);
            try expectEqual(gen, try r.table.lineageGen(parent));
            try expectEqual(@as(u64, 8), try r.table.tokenLen(parent));
            try std.testing.expectEqualSlices(PageId, &pages, try r.table.pages(parent));
            try std.testing.expectEqualDeep(gens, r.table.gens.items);
            try expectEqual(branch_count, r.table.branches.items.len);
            try expectEqual(snapshot_count, r.table.snapshots.items.len);
            try std.testing.expectEqualDeep(&meta, r.pool.meta);
            try std.testing.expectEqualSlices(u8, &bytes, r.store.bytes);
            try std.testing.expectEqualDeep(stats, r.pool.stats);
            try expectEqual(free_len, r.pool.freePages());
            try expect(try r.table.sameLineage(parent, pre));
        }
    }
    const expected: usize = switch (op) {
        .rollback => 2,
        .snapshot => if (reuse_slot) 1 else 2,
        .fork_first_gen, .fork_second_gen => if (reuse_slot) 2 else 3,
    };
    try expectEqual(expected, fail_index);
}

test "fork, snapshot and rollback are atomic at every allocation boundary, including either generation" {
    try atomicAllocationFailures(.fork_first_gen, false);
    try atomicAllocationFailures(.fork_second_gen, false);
    try atomicAllocationFailures(.fork_first_gen, true);
    try atomicAllocationFailures(.fork_second_gen, true);
    try atomicAllocationFailures(.snapshot, false);
    try atomicAllocationFailures(.snapshot, true);
    try atomicAllocationFailures(.rollback, false);
}

test "prepareWrite leaves both branches untouched when the physical pool is exhausted" {
    var r: Rig = undefined;
    try r.init(std.testing.allocator, 2, 4);
    defer r.deinit();
    const parent = try agent(&r, 1, 5, tokens[0..8]);
    const pre = try r.table.snapshot(r.gpa, parent);
    const child = try r.table.forkBranch(r.gpa, parent);
    var pages: [2]PageId = undefined;
    @memcpy(&pages, try r.table.pages(parent));
    var bytes: [2][fx.page_bytes]u8 = undefined;
    bytesOf(&r, &pages, &bytes);
    for ([_]cp.cow_fork.Handle{ parent, child }) |h| {
        const gen = try r.table.lineageGen(h);
        try expectError(error.PoolExhausted, r.table.prepareWrite(h, 0));
        try expectEqual(gen, try r.table.lineageGen(h));
        try expectEqual(@as(u64, 8), try r.table.tokenLen(h));
        try std.testing.expectEqualSlices(PageId, &pages, try r.table.pages(h));
        var after: [2][fx.page_bytes]u8 = undefined;
        bytesOf(&r, try r.table.pages(h), &after);
        try std.testing.expectEqualSlices(u8, std.mem.asBytes(&bytes), std.mem.asBytes(&after));
        try expect(try r.table.sameLineage(h, pre));
    }
    for (pages) |p| {
        try expectEqual(@as(u32, 3), r.pool.refcount(p));
        try expectEqual(@as(u32, 1), r.pool.pinnedSnapshots(p));
    }
    try expectEqual(@as(u64, 0), r.store.copies);
}

fn exhaustAllocations(comptime run: fn (Allocator) anyerror!void) !usize {
    var fail_index: usize = 0;
    while (true) : (fail_index += 1) {
        var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{
            .fail_index = fail_index,
            .resize_fail_index = 0,
        });
        if (run(failing.allocator())) |_| {
            try expect(!failing.has_induced_failure);
            break;
        } else |err| try expectEqual(error.OutOfMemory, err);
    }
    return fail_index;
}

test "every allocation failure is clean: no leak and no lost page reference" {
    try expect(try exhaustAllocations(scenario) > 20);
}

test "equal-length divergent fork regression survives every allocation failure" {
    try expect(try exhaustAllocations(equalLengthForkScenario) > 20);
}
