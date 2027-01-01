//! The device-page owner is tested with immediate copies over owned host memory.
const std = @import("std");
pub const cfg = @import("config.zig");
pub const layout_mod = @import("kv_pages.zig");
const state_layout_mod = @import("state_layout.zig");
pub const Pages = @import("paged_pages.zig").Pages;

pub const a = std.testing.allocator;
fn debugCensus(pages: *const Pages(Backend), label: []const u8, free: usize, kept: usize) void {
    const census = pages.pool.census();
    // `kept` and `leased` overlap for a page held by both a prefix and a lane.
    if (census.free != free or census.kept != kept or census.free > census.total or census.kept > census.total or census.leased > census.total or census.promised != 0 or census.pending != 0)
        std.debug.print("{s}: total={d} free={d} promised={d} kept={d} leased={d} pending={d}\n", .{
            label, census.total, census.free, census.promised, census.kept, census.leased, census.pending,
        });
}

fn debugNotIdle(pages: *const Pages(Backend), label: []const u8) void {
    if (pages.idle()) return;
    const census = pages.pool.census();
    std.debug.print("{s}: idle=false total={d} free={d} promised={d} kept={d} leased={d} pending={d}; lanes:", .{
        label, census.total, census.free, census.promised, census.kept, census.leased, census.pending,
    });
    for (pages.leases) |lease| std.debug.print(" ids={d}/promised={d}", .{ lease.ids.items.len, lease.promised });
    std.debug.print("\n", .{});
}
pub const Backend = struct {
    pub const Buffer = []align(16) u8;
    const Pending = union(enum) {
        copy: struct { to: Buffer, to_offset: usize, from: Buffer, from_offset: usize, len: usize },
        write: struct { to: Buffer, offset: usize, bytes: []u8 },
    };
    live: usize = 0,
    fail_copy: bool = false,
    fail_writes: usize = 0,
    fail_drain: bool = false,
    drains_before_failure: ?usize = null,
    quarantine_after_write: ?*@import("core").kv_pool.Pool = null,
    drains: usize = 0,
    defer_ops: bool = false,
    pending: std.ArrayList(Pending) = .empty,

    pub fn allocationBytes(n: usize) !u64 {
        return n;
    }
    pub fn allocate(b: *Backend, n: usize) !Buffer {
        const out = try a.alignedAlloc(u8, .@"16", n);
        @memset(out, 0);
        b.live += n;
        return out;
    }
    pub fn release(b: *Backend, buffer: Buffer) void {
        b.live -= buffer.len;
        a.free(buffer);
    }
    pub fn deinit(b: *Backend) void {
        for (b.pending.items) |op| switch (op) {
            .copy => {},
            .write => |w| a.free(w.bytes),
        };
        b.pending.deinit(a);
    }
    pub fn zero(_: *Backend, buffer: Buffer, offset: usize, n: usize) !void {
        @memset(buffer[offset..][0..n], 0);
    }
    pub fn copy(b: *Backend, to: Buffer, to_offset: usize, from: Buffer, from_offset: usize, n: usize) !void {
        if (b.defer_ops) {
            try b.pending.append(a, .{ .copy = .{ .to = to, .to_offset = to_offset, .from = from, .from_offset = from_offset, .len = n } });
            if (b.fail_copy) {
                b.fail_copy = false;
                return error.PlantedCopy;
            }
            return;
        }
        @memcpy(to[to_offset..][0..n], from[from_offset..][0..n]);
        if (b.fail_copy) {
            b.fail_copy = false;
            return error.PlantedCopy;
        }
    }
    pub fn write(b: *Backend, to: Buffer, offset: usize, bytes: []const u8) !void {
        if (b.defer_ops) {
            const saved = try a.dupe(u8, bytes);
            var published = false;
            errdefer if (!published) a.free(saved);
            try b.pending.append(a, .{ .write = .{ .to = to, .offset = offset, .bytes = saved } });
            published = true;
            if (b.fail_writes > 0) {
                b.fail_writes -= 1;
                return error.PlantedWrite;
            }
            return;
        }
        @memcpy(to[offset..][0..bytes.len], bytes);
        if (b.quarantine_after_write) |pool| {
            b.quarantine_after_write = null;
            pool.quarantine();
        }
        if (b.fail_writes > 0) {
            b.fail_writes -= 1;
            return error.PlantedWrite;
        }
    }
    pub fn drain(b: *Backend) !void {
        if (b.fail_drain) return error.PlantedDrain;
        if (b.drains_before_failure) |*left| {
            if (left.* == 0) {
                b.drains_before_failure = null;
                return error.PlantedDrain;
            }
            left.* -= 1;
        }
        for (b.pending.items) |op| switch (op) {
            .copy => |c| @memcpy(c.to[c.to_offset..][0..c.len], c.from[c.from_offset..][0..c.len]),
            .write => |w| {
                @memcpy(w.to[w.offset..][0..w.bytes.len], w.bytes);
                a.free(w.bytes);
            },
        };
        b.pending.clearRetainingCapacity();
        b.drains += 1;
    }
};

pub const Layouts = struct { state: state_layout_mod.Layout, pool: @import("core").kv_pool.Layout };
pub fn testLayouts(c: *const cfg.Config, layout: layout_mod.Page, capacity: usize, frames: usize) !Layouts {
    const state = try state_layout_mod.Layout.of(c, capacity);
    const run_bytes = try std.math.mul(usize, state.state_bytes, frames);
    return .{ .state = state, .pool = layout.poolLayout(0, 0, run_bytes) };
}

test "Qwen4 page tables cover boundaries and copy shared pages before mutation" {
    var problem: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-paged.json"), &problem);
    defer c.deinit();
    const layout = try layout_mod.Page.layout(&c, 16);
    const layouts = try testLayouts(&c, layout, 32, 2);
    const state_pages = layouts.pool.runPages();
    const pool_layout = layouts.pool;
    const page_bytes: usize = @intCast(pool_layout.pageBytes());
    const table_bytes: usize = 2 * 2 * @sizeOf(u32);
    const page_count = 5 + 2 * state_pages;
    const budget: u64 = @intCast(page_count * page_bytes + table_bytes);
    var backend: Backend = .{};

    try std.testing.expectError(
        error.Qwen4PagedBudget,
        Pages(Backend).init(a, &backend, layout, pool_layout, layouts.state, 2, 2, 32, page_count, budget - 1),
    );
    try std.testing.expectEqual(@as(usize, 0), backend.live);

    const pages = try Pages(Backend).init(a, &backend, layout, pool_layout, layouts.state, 2, 2, 32, page_count, budget);
    var pages_open = true;
    defer if (pages_open) pages.deinit();
    try pages.admit(0, 1, 0);
    try pages.cover(0, 16);
    const layer = for (c.kinds[0..c.layers], 0..) |kind, i| {
        if (kind == .indexed_attention) break i;
    } else return error.TestNoIndexedAttention;
    try std.testing.expectError(error.Qwen4PagedUncovered, pages.address(0, layer, .key, 16));
    const invalid_id: u32 = @intCast(pages.pool.total());
    const invalid_table = pages.table(0);
    try std.testing.expectError(error.Qwen4PagedPageId, invalid_table.write(invalid_table.ctx, &.{invalid_id}, 0));
    const original = try pages.address(0, layer, .key, 0);
    pages.leases[0].ids.items[0] = invalid_id;
    try std.testing.expectError(error.Qwen4PagedPageId, pages.address(0, layer, .key, 0));
    pages.leases[0].ids.items[0] = original.page_id;
    pages.arena[original.offset] = 0x4a;

    // Transfer an extra store hold to the second lane, then force a private write copy.
    pages.pool.retain(original.page_id);
    debugCensus(pages, "retain", 4, 1);
    try std.testing.expectEqual(@as(usize, 1), pages.pool.census().kept);
    try pages.adopt(1, &.{original.page_id});
    debugCensus(pages, "adopt", 4, 0);
    try std.testing.expectEqual(@as(usize, 0), pages.pool.census().kept);
    try pages.admit(1, 1, 0);
    try pages.prepareWrite(1, 0, 1);
    const copied = try pages.address(1, layer, .key, 0);
    try std.testing.expect(copied.page_id != original.page_id);
    try std.testing.expectEqual(@as(u8, 0x4a), pages.arena[copied.offset]);
    pages.arena[copied.offset] = 0x21;
    try std.testing.expectEqual(@as(u8, 0x4a), pages.arena[original.offset]);

    // This write crosses a token boundary. The two logical pages need not be adjacent IDs.
    try pages.admit(0, 2, 15);
    try pages.prepareWrite(0, 15, 2);
    try std.testing.expectEqual(@as(usize, 2), pages.ids(0).len);
    const last_row = try pages.address(0, layer, .key, 15);
    const next_row = try pages.address(0, layer, .key, 16);
    try std.testing.expectEqual(pages.ids(0)[0], last_row.page_id);
    try std.testing.expectEqual(pages.ids(0)[1], next_row.page_id);
    try std.testing.expect(pages.ids(0)[1] != pages.ids(0)[0] + 1);

    const lane0 = pages.tableView(0);
    const lane1 = pages.tableView(1);
    var table: [4]u32 = undefined;
    @memcpy(std.mem.asBytes(&table), pages.tables[lane0.offset..][0..@sizeOf([4]u32)]);
    try std.testing.expectEqualSlices(u32, pages.ids(0), table[0..2]);
    var lane1_id: u32 = undefined;
    @memcpy(std.mem.asBytes(&lane1_id), pages.tables[lane1.offset..][0..@sizeOf(u32)]);
    try std.testing.expectEqual(pages.ids(1)[0], lane1_id);

    pages.finish(0);
    pages.finish(1);
    debugNotIdle(pages, "shared-page admission idle");
    try std.testing.expect(pages.idle());
    pages.deinit();
    pages_open = false;
    try std.testing.expectEqual(@as(usize, 0), backend.live);
}

test "Qwen4 paged admission reserves a shared-page copy before mutation" {
    var problem: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-paged.json"), &problem);
    defer c.deinit();
    const layout = try layout_mod.Page.layout(&c, 16);
    const layouts = try testLayouts(&c, layout, 16, 2);
    const state_pages = layouts.pool.runPages();
    const pool_layout = layouts.pool;
    const page_bytes: usize = @intCast(pool_layout.pageBytes());
    var backend: Backend = .{};
    const page_count = 1 + 2 * state_pages;
    const pages = try Pages(Backend).init(a, &backend, layout, pool_layout, layouts.state, 2, 2, 16, page_count, page_count * page_bytes + 2 * @sizeOf(u32));
    defer pages.deinit();

    try pages.admit(0, 1, 0);
    try pages.cover(0, 16);
    const shared = pages.ids(0)[0];
    pages.pool.retain(shared);
    try pages.adopt(1, &.{shared});
    try std.testing.expectError(error.LaneMemory, pages.admit(1, 1, 0));
    try std.testing.expectEqual(@as(usize, 0), pages.pool.census().promised);
    pages.finish(0);
    pages.finish(1);
    debugNotIdle(pages, "reservation idle");
    try std.testing.expect(pages.idle());
}

test "Qwen4 paged write refuses an unreserved extension before changing the pool" {
    var problem: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-paged.json"), &problem);
    defer c.deinit();
    const layout = try layout_mod.Page.layout(&c, 16);
    const layouts = try testLayouts(&c, layout, 16, 2);
    const state_pages = layouts.pool.runPages();
    const page_bytes: usize = @intCast(layouts.pool.pageBytes());
    const page_count = state_pages + 1;
    var backend: Backend = .{};
    const pages = try Pages(Backend).init(a, &backend, layout, layouts.pool, layouts.state, 2, 1, 16, page_count, page_count * page_bytes + @sizeOf(u32));
    defer pages.deinit();

    try std.testing.expectError(error.Qwen4PageAdmissionUnderestimated, pages.prepareWrite(0, 0, 1));
    try std.testing.expectEqual(@as(usize, 0), pages.ids(0).len);
    try std.testing.expectEqual(@as(usize, 0), pages.pool.census().promised);
    try std.testing.expectEqual(@as(usize, 1), pages.pool.census().free);

    try pages.admit(0, 1, 0);
    try std.testing.expectEqual(@as(usize, 1), pages.pool.census().promised);
    try pages.prepareWrite(0, 0, 1);
    try std.testing.expectEqual(@as(usize, 0), pages.pool.census().promised);
    try std.testing.expectEqual(@as(usize, 1), pages.ids(0).len);
    pages.finish(0);
    try std.testing.expect(pages.idle());
}

test "Qwen4 paged init releases the first lane when a later state allocation fails" {
    var problem: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-paged.json"), &problem);
    defer c.deinit();
    const layout = try layout_mod.Page.layout(&c, 16);
    const layouts = try testLayouts(&c, layout, 16, 2);
    const state_pages = layouts.pool.runPages();
    const page_bytes: usize = @intCast(layouts.pool.pageBytes());
    const page_count = 1 + 2 * state_pages;
    const budget = page_count * page_bytes + 2 * @sizeOf(u32);

    var measured_allocator = std.testing.FailingAllocator.init(a, .{});
    var measured_backend: Backend = .{};
    const measured = try Pages(Backend).init(measured_allocator.allocator(), &measured_backend, layout, layouts.pool, layouts.state, 2, 2, 16, page_count, budget);
    const allocation_count = measured_allocator.alloc_index;
    measured.deinit();
    try std.testing.expect(allocation_count >= 2);
    try std.testing.expectEqual(measured_allocator.allocated_bytes, measured_allocator.freed_bytes);
    try std.testing.expectEqual(@as(usize, 0), measured_backend.live);

    // Fail lane two's state allocation to prove lane one already acquired its pages.
    var failing_allocator = std.testing.FailingAllocator.init(a, .{ .fail_index = allocation_count - 1 });
    var failing_backend: Backend = .{};
    try std.testing.expectError(
        error.OutOfMemory,
        Pages(Backend).init(failing_allocator.allocator(), &failing_backend, layout, layouts.pool, layouts.state, 2, 2, 16, page_count, budget),
    );
    try std.testing.expect(failing_allocator.has_induced_failure);
    try std.testing.expectEqual(failing_allocator.allocated_bytes, failing_allocator.freed_bytes);
    try std.testing.expectEqual(@as(usize, 0), failing_backend.live);
}

test "Qwen4 scheduler admission waits for room, wakes after release, and can evict idle prefixes" {
    var problem: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-paged.json"), &problem);
    defer c.deinit();
    const layout = try layout_mod.Page.layout(&c, 16);
    const layouts = try testLayouts(&c, layout, 32, 2);
    const state_pages = layouts.pool.runPages();
    const pool_layout = layouts.pool;
    const page_bytes: usize = @intCast(pool_layout.pageBytes());
    var backend: Backend = .{};
    const page_count = 2 + 2 * state_pages;
    const pages = try Pages(Backend).init(a, &backend, layout, pool_layout, layouts.state, 2, 2, 32, page_count, page_count * page_bytes + 4 * @sizeOf(u32));
    defer pages.deinit();

    try std.testing.expect(pages.canSchedule(1, 16));
    try pages.admit(0, 1, 0);
    try pages.cover(0, 16);
    try std.testing.expect(!pages.canSchedule(1, 16));
    try std.testing.expect(pages.canSchedule(65, 0));
    const kept = pages.ids(0)[0];
    pages.pool.retain(kept);
    pages.clearLane(0);
    const Reclaim = struct {
        pool: *@import("core").kv_pool.Pool,
        id: u32,
        dropped: bool = false,
        fn reclaim(ctx: *anyopaque, _: usize) bool {
            const r: *@This() = @ptrCast(@alignCast(ctx));
            if (r.dropped) return false;
            r.pool.release(r.id);
            r.dropped = true;
            return true;
        }
    };
    var reclaim: Reclaim = .{ .pool = &pages.pool, .id = kept };
    try pages.pool.joinReclaim(.{ .ctx = &reclaim, .call = Reclaim.reclaim });
    defer pages.pool.leaveReclaim(&reclaim);
    try std.testing.expect(pages.canSchedule(1, 16));
    try pages.admit(1, 2, 0);
    try pages.cover(1, 32);
    pages.finish(1);
    try std.testing.expect(reclaim.dropped);
    debugNotIdle(pages, "scheduler idle");
    try std.testing.expect(pages.idle());
}

test "Qwen4 copy-on-write failures restore or quarantine the private page" {
    var problem: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-paged.json"), &problem);
    defer c.deinit();
    const layout = try layout_mod.Page.layout(&c, 16);
    const layouts = try testLayouts(&c, layout, 16, 2);
    const state_pages = layouts.pool.runPages();
    const pool_layout = layouts.pool;
    const page_bytes: usize = @intCast(pool_layout.pageBytes());
    var backend: Backend = .{};
    const page_count = 2 + 2 * state_pages;
    const pages = try Pages(Backend).init(a, &backend, layout, pool_layout, layouts.state, 2, 2, 16, page_count, page_count * page_bytes + 2 * @sizeOf(u32));
    defer pages.deinit();

    try pages.admit(0, 1, 0);
    try pages.cover(0, 16);
    const old = pages.ids(0)[0];
    pages.pool.retain(old);
    try pages.adopt(1, &.{old});
    try pages.admit(1, 1, 0);

    backend.fail_copy = true;
    const before_copy = pages.pool.census();
    const before_copy_promise = pages.leases[1].promised;
    const before_old_holders = pages.pool.holders(old);
    try std.testing.expectError(error.PlantedCopy, pages.prepareWrite(1, 0, 1));
    try std.testing.expectEqualSlices(u32, &.{old}, pages.ids(1));
    const after_copy = pages.pool.census();
    try std.testing.expectEqual(before_copy.free, after_copy.free);
    try std.testing.expectEqual(before_copy.kept, after_copy.kept);
    try std.testing.expectEqual(before_copy.leased, after_copy.leased);
    try std.testing.expectEqual(before_copy.pending, after_copy.pending);
    try std.testing.expectEqual(before_copy_promise, pages.leases[1].promised);
    try std.testing.expectEqual(before_old_holders, pages.pool.holders(old));
    debugCensus(pages, "copy failure", 1, 0);
    try std.testing.expectEqual(@as(usize, 1), pages.pool.census().free);
    try std.testing.expectEqual(@as(usize, 0), pages.pool.census().kept);

    try pages.admit(1, 1, 0);
    backend.fail_writes = 1;
    const before_write = pages.pool.census();
    const before_write_promise = pages.leases[1].promised;
    const before_write_old_holders = pages.pool.holders(old);
    try std.testing.expectError(error.PlantedWrite, pages.prepareWrite(1, 0, 1));
    try std.testing.expectEqualSlices(u32, &.{old}, pages.ids(1));
    var table_id: u32 = undefined;
    @memcpy(std.mem.asBytes(&table_id), pages.tables[pages.tableView(1).offset..][0..@sizeOf(u32)]);
    try std.testing.expectEqual(old, table_id);
    const after_write = pages.pool.census();
    try std.testing.expectEqual(before_write.free, after_write.free);
    try std.testing.expectEqual(before_write.kept, after_write.kept);
    try std.testing.expectEqual(before_write.leased, after_write.leased);
    try std.testing.expectEqual(before_write.pending, after_write.pending);
    try std.testing.expectEqual(before_write_promise, pages.leases[1].promised);
    try std.testing.expectEqual(before_write_old_holders, pages.pool.holders(old));
    debugCensus(pages, "table failure", 1, 0);
    try std.testing.expectEqual(@as(usize, 1), pages.pool.census().free);

    try pages.admit(1, 1, 0);
    backend.fail_writes = 1;
    backend.fail_drain = true;
    try std.testing.expectError(error.PlantedWrite, pages.prepareWrite(1, 0, 1));
    try std.testing.expect(pages.pool.quarantined.load(.acquire));
    try std.testing.expect(!pages.pool.fits(0));
    try std.testing.expectError(error.LaneMemory, pages.pool.promise(&pages.leases[0], 1));
    try std.testing.expectEqual(@as(usize, 2), pages.ids(1).len);
    try std.testing.expectEqual(2 * state_pages + 2, pages.pool.census().leased);
    try std.testing.expectEqual(@as(usize, 0), pages.pool.census().free);
    backend.fail_drain = false;
    try backend.drain();
    try std.testing.expect(pages.pool.quarantined.load(.acquire)); // the failed engine is never revived in place
    try std.testing.expect(!pages.pool.fits(0));
    pages.finish(0);
    pages.finish(1);
    debugNotIdle(pages, "COW idle");
    try std.testing.expect(pages.idle());
}

test "Qwen4 queued restore survives lane clear, prefix eviction, and cross-lane page reuse" {
    var problem: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-paged.json"), &problem);
    defer c.deinit();
    const layout = try layout_mod.Page.layout(&c, 16);
    const layouts = try testLayouts(&c, layout, 16, 2);
    const state_pages = layouts.pool.runPages();
    const page_bytes: usize = @intCast(layouts.pool.pageBytes());
    const page_count = 1 + 2 * state_pages;
    var backend: Backend = .{};
    defer backend.deinit();
    const pages = try Pages(Backend).init(a, &backend, layout, layouts.pool, layouts.state, 2, 2, 16, page_count, page_count * page_bytes + 2 * @sizeOf(u32));
    defer pages.deinit();
    const restore_target = try backend.allocate(page_bytes);
    defer backend.release(restore_target);

    try pages.admit(0, 1, 0);
    try pages.cover(0, 16);
    const saved = pages.ids(0)[0];
    const saved_offset = @as(usize, saved) * page_bytes;
    pages.arena[saved_offset] = 0x5d;
    pages.pool.retain(saved); // the radix tree's hold outlives the request lane
    pages.clearLane(0);
    try std.testing.expectEqual(@as(u32, 1), pages.pool.holders(saved));

    backend.defer_ops = true;
    try backend.copy(restore_target, 0, pages.arena, saved_offset, page_bytes); // a restore reads the immutable page
    pages.pool.release(saved); // eviction retires its last hold while that restore is still queued
    try pages.admit(1, 1, 0);
    try pages.cover(1, 16);
    try std.testing.expectEqual(saved, pages.ids(1)[0]);
    const replacement = try a.alloc(u8, page_bytes);
    defer a.free(replacement);
    @memset(replacement, 0x22);
    try backend.write(pages.arena, saved_offset, replacement);

    // The one ordered stream completes the old restore read before the new lane overwrites the same page.
    try backend.drain();
    try std.testing.expectEqual(@as(u8, 0x5d), restore_target[0]);
    try std.testing.expectEqual(@as(u8, 0x22), pages.arena[saved_offset]);
    try std.testing.expectEqual(@as(usize, 0), backend.pending.items.len);
    try std.testing.expectEqual(@as(usize, 0), pages.pool.census().pending);
    pages.finish(0);
    pages.finish(1);
    try std.testing.expect(pages.idle());
}

test "Qwen4 quarantine blocks page-table uploads and admission from existing leases" {
    var problem: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-paged.json"), &problem);
    defer c.deinit();
    const layout = try layout_mod.Page.layout(&c, 16);
    const layouts = try testLayouts(&c, layout, 32, 2);
    const state_pages = layouts.pool.runPages();
    const page_count = 2 + 2 * state_pages;
    const table_bytes = 2 * 2 * @sizeOf(u32);
    const budget = try std.math.add(
        u64,
        try std.math.mul(u64, @intCast(page_count), layouts.pool.pageBytes()),
        @intCast(table_bytes),
    );
    var backend: Backend = .{};
    const pages = try Pages(Backend).init(
        a,
        &backend,
        layout,
        layouts.pool,
        layouts.state,
        2,
        2,
        32,
        page_count,
        budget,
    );
    defer pages.deinit();

    try pages.admit(0, 1, 0);
    try pages.cover(0, 16);
    try pages.admit(1, 1, 0);
    try pages.cover(1, 16);
    const source = pages.ids(0)[0];
    const replacement = pages.ids(1)[0];
    try std.testing.expect(source != replacement);
    const table = pages.tableView(0);
    var table_before: u32 = undefined;
    @memcpy(std.mem.asBytes(&table_before), pages.tables[table.offset..][0..@sizeOf(u32)]);
    try std.testing.expectEqual(source, table_before);

    pages.pool.quarantine();
    try std.testing.expectError(error.LaneMemory, pages.admit(0, 1, 0));
    try std.testing.expectError(error.PoolQuarantined, pages.prepareWrite(0, 0, 1));
    try std.testing.expectError(error.PoolQuarantined, pages.cover(0, 16));
    try std.testing.expectError(error.PoolQuarantined, pages.share(0, 0, replacement));
    const writer = pages.table(0);
    try std.testing.expectError(error.PoolQuarantined, writer.write(writer.ctx, &.{replacement}, 0));
    var table_after: u32 = undefined;
    @memcpy(std.mem.asBytes(&table_after), pages.tables[table.offset..][0..@sizeOf(u32)]);
    try std.testing.expectEqual(table_before, table_after);
}

test "Qwen4 table-first share refuses ownership transfer if the write quarantines the pool" {
    var problem: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-paged.json"), &problem);
    defer c.deinit();
    const layout = try layout_mod.Page.layout(&c, 16);
    const layouts = try testLayouts(&c, layout, 32, 2);
    const state_pages = layouts.pool.runPages();
    const page_bytes: usize = @intCast(layouts.pool.pageBytes());
    const page_count = 3 + 2 * state_pages;
    var backend: Backend = .{};
    const pages = try Pages(Backend).init(a, &backend, layout, layouts.pool, layouts.state, 2, 2, 32, page_count, page_count * page_bytes + 4 * @sizeOf(u32));
    defer pages.deinit();

    try pages.admit(0, 1, 0);
    try pages.cover(0, 16);
    try pages.admit(1, 1, 0);
    try pages.cover(1, 16);
    const shared = pages.ids(0)[0];
    const old = pages.ids(1)[0];
    try std.testing.expect(shared != old);
    pages.pool.retain(shared); // one prefix-store hold, in addition to lane 0's lease
    defer pages.pool.release(shared);
    const before_shared_holders = pages.pool.holders(shared);
    const before_old_holders = pages.pool.holders(old);
    const before_lease = pages.leases[1].ids.items[0];
    const table = pages.tableView(1);
    backend.quarantine_after_write = &pages.pool;

    try std.testing.expectError(error.PoolQuarantined, pages.share(1, 0, shared));
    var published: u32 = undefined;
    @memcpy(std.mem.asBytes(&published), pages.tables[table.offset..][0..@sizeOf(u32)]);
    try std.testing.expectEqual(shared, published); // device table publication happened first
    try std.testing.expectEqual(before_lease, pages.leases[1].ids.items[0]);
    try std.testing.expectEqual(before_shared_holders, pages.pool.holders(shared));
    try std.testing.expectEqual(before_old_holders, pages.pool.holders(old));
    try std.testing.expect(pages.pool.quarantined.load(.acquire));
    try std.testing.expectError(error.PoolQuarantined, pages.prepareWrite(1, 0, 1));
    try std.testing.expectError(error.PoolQuarantined, pages.cover(1, 16));
    try std.testing.expectError(error.PoolQuarantined, pages.share(1, 0, shared));
}
