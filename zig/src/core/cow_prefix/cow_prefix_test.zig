const std = @import("std");
const cp = @import("root.zig");
const expect = std.testing.expect;
const equal = std.testing.expectEqual;
const allocator = std.testing.allocator;
const revision: cp.Key = @splat(7);

const Backend = struct {
    words: []u64,
    width: usize,

    fn init(capacity: usize, width: usize) !Backend {
        const words = try allocator.alloc(u64, capacity * width);
        @memset(words, 0xffffffffffffffff);
        return .{ .words = words, .width = width };
    }

    fn deinit(self: Backend) void {
        allocator.free(self.words);
    }

    fn row(self: Backend, id: cp.PageId) []u64 {
        return self.words[@as(usize, id.index) * self.width ..][0..self.width];
    }

    fn initialize(self: Backend, pool: *cp.Pool, id: cp.PageId) !void {
        @memset(self.row(id), 0);
        try pool.confirmInitialized(id);
    }

    fn fill(self: Backend, pool: *cp.Pool, id: cp.PageId) !void {
        try self.initialize(pool, id);
        for (try pool.tokens(id), 0..) |token, i| self.row(id)[i] = bits(token);
    }

    fn copy(self: Backend, pool: *cp.Pool, op: cp.CopyOp) !void {
        try self.initialize(pool, op.dst_page);
        @memcpy(self.row(op.dst_page)[0..op.copy_tokens], self.row(op.src_page)[0..op.copy_tokens]);
        try pool.completeCopy(op);
    }
};

fn bits(token: u32) u64 {
    return 0x7ff8000000000000 | (@as(u64, token) << 12) | 0x5ab;
}

fn full(tree: *cp.Tree, backend: Backend, session: *cp.Session, tokens: []const u32) !cp.PageId {
    const attached = try tree.appendPage(session, tokens);
    if (attached.needs_zero) try backend.fill(&tree.pool, attached.page);
    return attached.page;
}

test "16 live agents share 500 pages and own four private pages each" {
    var tree = try cp.Tree.init(allocator, 564, 16);
    defer tree.deinit();
    const backend = try Backend.init(564, 16);
    defer backend.deinit();
    var sessions: [16]cp.Session = undefined;
    sessions[0] = tree.newSession(revision);
    var count: usize = 1;
    defer for (sessions[0..count]) |*session| tree.releaseSession(session);
    var tokens: [16]u32 = undefined;
    for (0..500) |page| {
        for (&tokens, 0..) |*token, i| token.* = @intCast(page * 16 + i);
        _ = try full(&tree, backend, &sessions[0], &tokens);
    }
    for (1..16) |i| {
        sessions[i] = try tree.forkSession(&sessions[0]);
        count += 1;
    }
    for (&sessions, 0..) |*session, agent| {
        for (0..4) |tail| {
            @memset(&tokens, @intCast(100000 + agent * 4 + tail));
            const id = try full(&tree, backend, session, &tokens);
            try equal(@as(u32, 1), (try tree.pool.info(id)).active_refs);
        }
    }
    const stats = tree.memoryStats();
    try equal(@as(usize, 8064), stats.logical_pages);
    try equal(@as(usize, 564), stats.physical_pages);
    try equal(@as(usize, 0), stats.evictions);
    try std.testing.expectApproxEqAbs(@as(f64, 8064.0 / 564.0), tree.dedupRatio(), 0.000001);
    for (sessions[0].pages.items[0..500], 0..) |id, page| {
        try equal(@as(u32, 16), (try tree.pool.info(id)).active_refs);
        for (sessions) |session| try expect(std.meta.eql(id, session.pages.items[page]));
        for (backend.row(id), 0..) |word, i| try equal(bits(@intCast(page * 16 + i)), word);
    }
    try std.testing.expectError(error.OutOfPages, tree.appendPage(&sessions[0], &tokens));
    try equal(@as(usize, 504), sessions[0].pages.items.len);
    for (&sessions) |*session| tree.releaseSession(session);
    try equal(@as(usize, 0), tree.memoryStats().logical_pages);
    try equal(@as(usize, 564), tree.memoryStats().cached_pages);
}

test "CoW copies only the divergence prefix and leaves all sibling bits unchanged" {
    for ([_]usize{ 16, 32, 64 }) |width| {
        var tree = try cp.Tree.init(allocator, 3, width);
        defer tree.deinit();
        const backend = try Backend.init(3, width);
        defer backend.deinit();
        var source = tree.newSession(revision);
        defer tree.releaseSession(&source);
        const original = try tree.appendTail(&source, &.{ 10, 20, 30, 40, 50, 60 });
        try backend.fill(&tree.pool, original);
        var sibling = try tree.forkSession(&source);
        defer tree.releaseSession(&sibling);
        var snapshot: [64]u64 = undefined;
        @memcpy(snapshot[0..width], backend.row(original));
        const write = try tree.forkForWrite(&source, 3);
        const op = write.copy.?;
        try equal(@as(usize, 3), op.copy_tokens);
        try expect(std.meta.eql(original, op.src_page));
        try expect(!std.meta.eql(original, op.dst_page));
        try equal(@as(u32, 1), (try tree.pool.info(original)).active_refs);
        try equal(@as(u32, 1), (try tree.pool.info(original)).copy_refs);
        try std.testing.expectError(error.NeedsZero, tree.extendTail(&source, &.{99}));
        try std.testing.expectError(error.NeedsZero, tree.pool.completeCopy(op));
        try backend.initialize(&tree.pool, op.dst_page);
        try std.testing.expectError(error.CopyPending, tree.extendTail(&source, &.{99}));
        var wrong = op;
        wrong.copy_tokens += 1;
        try std.testing.expectError(error.InvalidState, tree.pool.completeCopy(wrong));
        @memcpy(backend.row(op.dst_page)[0..3], backend.row(original)[0..3]);
        try tree.pool.completeCopy(op);
        try tree.extendTail(&source, &.{ 99, 100 });
        backend.row(op.dst_page)[3] = bits(99);
        backend.row(op.dst_page)[4] = bits(100);
        try std.testing.expectEqualSlices(u32, &.{ 10, 20, 30, 99, 100 }, try tree.pool.tokens(op.dst_page));
        try std.testing.expectEqualSlices(u64, snapshot[0..width], backend.row(original));
        try std.testing.expectEqualSlices(u64, snapshot[0..3], backend.row(op.dst_page)[0..3]);
        for (backend.row(op.dst_page)[5..]) |word| try equal(@as(u64, 0), word);
        try equal(@as(u32, 0), (try tree.pool.info(original)).copy_refs);
        try std.testing.expectError(error.InvalidState, tree.pool.completeCopy(op));
        const private = try tree.forkForWrite(&source, 2);
        try expect(private.copy == null);
        try expect(std.meta.eql(private.page, op.dst_page));
    }
}

test "CoW pool exhaustion and invalid offsets leave ownership and sibling bytes intact" {
    var tree = try cp.Tree.init(allocator, 1, 8);
    defer tree.deinit();
    const backend = try Backend.init(1, 8);
    defer backend.deinit();
    var a = tree.newSession(revision);
    defer tree.releaseSession(&a);
    const id = try tree.appendTail(&a, &.{ 1, 2, 3 });
    try backend.fill(&tree.pool, id);
    var b = try tree.forkSession(&a);
    defer tree.releaseSession(&b);
    const before = try tree.pool.info(id);
    try std.testing.expectError(error.OutOfPages, tree.forkForWrite(&a, 2));
    try std.testing.expectError(error.InvalidOffset, tree.forkForWrite(&a, 4));
    try expect(std.meta.eql(before, try tree.pool.info(id)));
    try expect(std.meta.eql(a.pages.items[0], b.pages.items[0]));
    try std.testing.expectEqualSlices(u32, &.{ 1, 2, 3 }, try tree.pool.tokens(id));
    try equal(bits(3), backend.row(id)[2]);
    tree.releaseSession(&b);
    const write = try tree.forkForWrite(&a, 0);
    try expect(write.copy == null);
    try equal(@as(usize, 0), (try tree.pool.tokens(id)).len);
}

test "pending copy pins survive sibling release and cancelling a plan releases both pages" {
    var tree = try cp.Tree.init(allocator, 2, 8);
    defer tree.deinit();
    const backend = try Backend.init(2, 8);
    defer backend.deinit();
    var a = tree.newSession(revision);
    defer tree.releaseSession(&a);
    const id = try tree.appendTail(&a, &.{ 11, 22, 33 });
    try backend.fill(&tree.pool, id);
    var b = try tree.forkSession(&a);
    defer tree.releaseSession(&b);
    const op = (try tree.forkForWrite(&a, 2)).copy.?;
    tree.releaseSession(&b);
    try equal(@as(u32, 0), (try tree.pool.info(id)).active_refs);
    try equal(@as(usize, 1), tree.memoryStats().copy_pins);
    try std.testing.expectError(error.OutOfPages, tree.pool.allocate(&.{44}, null));
    try backend.copy(&tree.pool, op);
    try std.testing.expectEqualSlices(u64, &.{ bits(11), bits(22) }, backend.row(op.dst_page)[0..2]);
    try std.testing.expectError(error.InvalidPage, tree.pool.info(id));
    var c = try tree.forkSession(&a);
    defer tree.releaseSession(&c);
    _ = try tree.forkForWrite(&a, 1);
    tree.releaseSession(&c);
    tree.releaseSession(&a);
    try equal(@as(usize, 0), tree.memoryStats().copy_pins);
    try equal(@as(usize, 0), tree.memoryStats().physical_pages);
}

test "pinned pages never evict and cached pages evict in strict last-release LRU order" {
    var tree = try cp.Tree.init(allocator, 3, 2);
    defer tree.deinit();
    const backend = try Backend.init(3, 2);
    defer backend.deinit();
    var pinned = tree.newSession(revision);
    defer tree.releaseSession(&pinned);
    const pin = try full(&tree, backend, &pinned, &.{ 1, 1 });
    var a = tree.newSession(revision);
    defer tree.releaseSession(&a);
    var b = tree.newSession(revision);
    defer tree.releaseSession(&b);
    const first = try full(&tree, backend, &a, &.{ 2, 2 });
    const second = try full(&tree, backend, &b, &.{ 3, 3 });
    try std.testing.expectError(error.OutOfPages, tree.appendPage(&pinned, &.{ 4, 4 }));
    tree.releaseSession(&a);
    tree.releaseSession(&b);
    var touch = tree.newSession(revision);
    const hit = try tree.appendPage(&touch, &.{ 2, 2 });
    try expect(hit.reused and !hit.needs_zero);
    try expect(std.meta.eql(first, hit.page));
    tree.releaseSession(&touch);
    var c = tree.newSession(revision);
    defer tree.releaseSession(&c);
    const replacement = try tree.appendPage(&c, &.{ 4, 4 });
    try equal(second.index, replacement.page.index);
    try expect(replacement.page.generation != second.generation);
    try expect((try tree.pool.info(replacement.page)).needs_zero);
    try std.testing.expectError(error.NeedsZero, tree.pool.tokens(replacement.page));
    try std.testing.expectError(error.NeedsZero, tree.pool.retain(replacement.page));
    try std.testing.expectError(error.InvalidPage, tree.pool.confirmInitialized(second));
    try backend.fill(&tree.pool, replacement.page);
    var d = tree.newSession(revision);
    defer tree.releaseSession(&d);
    const next = try tree.appendPage(&d, &.{ 5, 5 });
    try equal(first.index, next.page.index);
    try backend.fill(&tree.pool, next.page);
    try equal(@as(u32, 1), (try tree.pool.info(pin)).active_refs);
    try std.testing.expectEqualSlices(u64, &.{ bits(1), bits(1) }, backend.row(pin));
    try equal(@as(usize, 2), tree.memoryStats().evictions);
}

test "exact keys distinguish revisions, parents, Unicode boundaries and token IDs" {
    var tree = try cp.Tree.init(allocator, 12, 2);
    defer tree.deinit();
    const backend = try Backend.init(12, 2);
    defer backend.deinit();
    var a = tree.newSession(revision);
    defer tree.releaseSession(&a);
    const composed = try full(&tree, backend, &a, &.{ 0x00e9, 0x1f600 });
    const child = try full(&tree, backend, &a, &.{ 42, 43 });
    var b = tree.newSession(@splat(8));
    defer tree.releaseSession(&b);
    const changed = try full(&tree, backend, &b, &.{ 0x00e9, 0x1f600 });
    try expect(!std.meta.eql(composed, changed));
    var c = tree.newSession(revision);
    defer tree.releaseSession(&c);
    const decomposed = try full(&tree, backend, &c, &.{ 0x0065, 0x0301 });
    try expect(!std.meta.eql(composed, decomposed));
    const other_child = try full(&tree, backend, &c, &.{ 42, 43 });
    try expect(!std.meta.eql(child, other_child));
    var d = tree.newSession(revision);
    defer tree.releaseSession(&d);
    const split = try full(&tree, backend, &d, &.{ 0x0000c3, 0x0000a9 });
    try expect(!std.meta.eql(split, composed));
    tree.releaseSession(&a);
    var hit = tree.newSession(revision);
    defer tree.releaseSession(&hit);
    const cached = try tree.appendPage(&hit, &.{ 0x00e9, 0x1f600 });
    try expect(cached.reused);
    try expect(std.meta.eql(composed, cached.page));
    const zero: cp.Key = @splat(0);
    var bytes: [72]u8 = @splat(0);
    @memcpy(bytes[32..64], &revision);
    bytes[64..68].* = .{ 0x78, 0x56, 0x34, 0x12 };
    bytes[68..72].* = .{ 0xef, 0xcd, 0xab, 0x90 };
    var expected: cp.Key = undefined;
    std.crypto.hash.sha2.Sha256.hash(&bytes, &expected, .{});
    try std.testing.expectEqualSlices(u8, &expected, &cp.chainKey(zero, revision, &.{ 0x12345678, 0x90abcdef }));
    try expect(!std.mem.eql(u8, &cp.chainKey(zero, revision, &.{0x00010002}), &cp.chainKey(zero, revision, &.{ 0x0001, 0x0002 })));
}

test "unfinished pages cannot be shared and bad session or geometry operations are atomic" {
    try std.testing.expectError(error.InvalidGeometry, cp.Pool.init(allocator, 0, 4));
    try std.testing.expectError(error.InvalidGeometry, cp.Pool.init(allocator, 1, 0));
    try std.testing.expectError(error.InvalidGeometry, cp.Pool.init(allocator, 2, std.math.maxInt(usize)));
    var tree = try cp.Tree.init(allocator, 3, 4);
    defer tree.deinit();
    var other = try cp.Tree.init(allocator, 1, 4);
    defer other.deinit();
    var a = tree.newSession(revision);
    defer tree.releaseSession(&a);
    var b = tree.newSession(revision);
    defer tree.releaseSession(&b);
    const first = try tree.appendPage(&a, &.{ 1, 2, 3, 4 });
    try std.testing.expectError(error.NeedsZero, tree.forkSession(&a));
    try std.testing.expectError(error.NeedsZero, tree.appendPage(&a, &.{ 1, 2, 3, 4 }));
    const second = try tree.appendPage(&b, &.{ 1, 2, 3, 4 });
    try expect(!second.reused);
    try expect(!std.meta.eql(first.page, second.page));
    try tree.pool.confirmInitialized(first.page);
    try std.testing.expectError(error.InvalidState, tree.forkForWrite(&a, 2));
    try std.testing.expectError(error.InvalidSession, other.forkSession(&a));
    try std.testing.expectError(error.InvalidGeometry, tree.appendTail(&a, &.{}));
    try std.testing.expectError(error.InvalidGeometry, tree.appendPage(&a, &.{1}));
    const tail = try tree.appendTail(&a, &.{ 5, 6 });
    try tree.pool.confirmInitialized(tail);
    try std.testing.expectError(error.PartialTail, tree.appendPage(&a, &.{ 1, 2, 3, 4 }));
    var fork = try tree.forkSession(&a);
    defer tree.releaseSession(&fork);
    try std.testing.expectError(error.InvalidState, tree.extendTail(&a, &.{7}));
    tree.releaseSession(&fork);
    try std.testing.expectError(error.InvalidGeometry, tree.extendTail(&a, &.{ 7, 8, 9 }));
    tree.releaseSession(&a);
    try std.testing.expectError(error.InvalidSession, tree.forkSession(&a));
    try std.testing.expectError(error.InvalidPage, tree.pool.info(tail));
}

fn allocationFailures(alloc: std.mem.Allocator) !void {
    var tree = try cp.Tree.init(alloc, 4, 4);
    defer tree.deinit();
    var a = tree.newSession(revision);
    defer tree.releaseSession(&a);
    const page = try tree.appendPage(&a, &.{ 1, 2, 3, 4 });
    try tree.pool.confirmInitialized(page.page);
    var b = try tree.forkSession(&a);
    defer tree.releaseSession(&b);
    _ = try tree.appendTail(&b, &.{5});
}

test "all allocator failure points release session lists, storage and refs" {
    try std.testing.checkAllAllocationFailures(allocator, allocationFailures, .{});
}

test "filled tails seal immutably and deduplicate against an exact existing page" {
    var tree = try cp.Tree.init(allocator, 4, 4);
    defer tree.deinit();
    const backend = try Backend.init(4, 4);
    defer backend.deinit();
    var a = tree.newSession(revision);
    defer tree.releaseSession(&a);
    const existing = try full(&tree, backend, &a, &.{ 1, 2, 3, 4 });
    var b = tree.newSession(revision);
    defer tree.releaseSession(&b);
    const tail = try tree.appendTail(&b, &.{ 1, 2 });
    try backend.fill(&tree.pool, tail);
    try std.testing.expectError(error.InvalidGeometry, tree.sealTail(&b));
    try tree.extendTail(&b, &.{ 3, 4 });
    backend.row(tail)[2] = bits(3);
    backend.row(tail)[3] = bits(4);
    const sealed = try tree.sealTail(&b);
    try expect(sealed.reused and std.meta.eql(existing, sealed.page));
    try equal(@as(u32, 2), (try tree.pool.info(existing)).active_refs);
    try std.testing.expectError(error.InvalidPage, tree.pool.info(tail));
    try std.testing.expectError(error.InvalidState, tree.extendTail(&b, &.{5}));
    const fresh_tail = try tree.appendTail(&b, &.{5});
    try backend.fill(&tree.pool, fresh_tail);
    try tree.extendTail(&b, &.{ 6, 7, 8 });
    const fresh = try tree.sealTail(&b);
    try expect(!fresh.reused);
    try expect((try tree.pool.info(fresh.page)).key != null);
    _ = try full(&tree, backend, &b, &.{ 9, 10, 11, 12 });
}

test "every partial-tail divergence boundary keeps exactly the requested prefix" {
    for (0..7) |offset| {
        var tree = try cp.Tree.init(allocator, 2, 8);
        defer tree.deinit();
        const backend = try Backend.init(2, 8);
        defer backend.deinit();
        var a = tree.newSession(revision);
        defer tree.releaseSession(&a);
        const id = try tree.appendTail(&a, &.{ 1, 2, 3, 4, 5, 6 });
        try backend.fill(&tree.pool, id);
        var b = try tree.forkSession(&a);
        defer tree.releaseSession(&b);
        const op = (try tree.forkForWrite(&a, offset)).copy.?;
        try equal(offset, op.copy_tokens);
        try backend.copy(&tree.pool, op);
        try std.testing.expectEqualSlices(u32, (try tree.pool.tokens(id))[0..offset], try tree.pool.tokens(op.dst_page));
        try std.testing.expectEqualSlices(u64, backend.row(id)[0..offset], backend.row(op.dst_page)[0..offset]);
        for (backend.row(op.dst_page)[offset..]) |word| try equal(@as(u64, 0), word);
    }
}

test "cached revision mismatches cannot reuse a page and refcount overflow rolls back forks" {
    var tree = try cp.Tree.init(allocator, 4, 2);
    defer tree.deinit();
    const backend = try Backend.init(4, 2);
    defer backend.deinit();
    var a = tree.newSession(revision);
    defer tree.releaseSession(&a);
    const old = try full(&tree, backend, &a, &.{ 1, 2 });
    tree.releaseSession(&a);
    var changed = tree.newSession(@splat(9));
    defer tree.releaseSession(&changed);
    const miss = try tree.appendPage(&changed, &.{ 1, 2 });
    try expect(!miss.reused and !std.meta.eql(old, miss.page));
    try backend.fill(&tree.pool, miss.page);
    const second = try full(&tree, backend, &changed, &.{ 3, 4 });
    tree.pool.pages[second.index].active_refs = std.math.maxInt(u32);
    try std.testing.expectError(error.RefcountOverflow, tree.forkSession(&changed));
    try equal(@as(u32, 1), (try tree.pool.info(miss.page)).active_refs);
    try equal(std.math.maxInt(u32), (try tree.pool.info(second)).active_refs);
    tree.pool.pages[second.index].active_refs = 1;
    var probe = tree.newSession(@splat(9));
    defer tree.releaseSession(&probe);
    tree.pool.pages[miss.page.index].active_refs = std.math.maxInt(u32);
    try std.testing.expectError(error.RefcountOverflow, tree.appendPage(&probe, &.{ 1, 2 }));
    try equal(@as(usize, 0), probe.pages.items.len);
    tree.pool.pages[miss.page.index].active_refs = 1;
}
