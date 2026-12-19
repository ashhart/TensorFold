//! Asynchronous page-table failures keep both cache and request holds until queued writes drain.
const std = @import("std");
const helpers = @import("paged_pages_test.zig");
const cfg = helpers.cfg;
const layout_mod = helpers.layout_mod;
const a = helpers.a;
const Backend = helpers.Backend;
const Pages = helpers.Pages;
const testLayouts = helpers.testLayouts;
const kv_pool = @import("core").kv_pool;

const CensusWatch = struct {
    calls: usize = 0,
    invalid: bool = false,

    fn changed(ctx: *anyopaque, pool: *const kv_pool.Pool) void {
        const self: *@This() = @ptrCast(@alignCast(ctx));
        const census = pool.census();
        self.calls += 1;
        self.invalid = self.invalid or census.promised > census.free;
    }
};

test "Qwen4 clearLane releases shared request pages without promising unavailable pages" {
    var problem: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-paged.json"), &problem);
    defer c.deinit();
    const layout = try layout_mod.Page.layout(&c, 16);
    const layouts = try testLayouts(&c, layout, 16, 2);
    const page_count = 2 + 2 * layouts.pool.runPages();
    const page_bytes: usize = @intCast(layouts.pool.pageBytes());
    var backend: Backend = .{};
    defer backend.deinit();
    const pages = try Pages(Backend).init(a, &backend, layout, layouts.pool, layouts.state, 2, 2, 16, page_count, page_count * page_bytes + 2 * @sizeOf(u32));
    defer pages.deinit();

    try pages.admit(0, 1, 0);
    try pages.cover(0, 16);
    try pages.admit(1, 1, 0); // reserve every remaining free page independently of lane 0
    const cached = pages.ids(0)[0];
    pages.pool.retain(cached);
    const before = pages.pool.census();
    try std.testing.expect(before.free > 0);
    try std.testing.expectEqual(before.free, before.promised); // every remaining free page is already promised
    try std.testing.expectEqual(@as(usize, 0), pages.pool.available());

    var watch: CensusWatch = .{};
    pages.pool.notify = .{ .ctx = &watch, .call = CensusWatch.changed };
    pages.clearLane(0);
    pages.pool.notify = null;

    if (watch.calls != 1) std.debug.print("R16-01 clearLane notifications: got={d}\n", .{watch.calls});
    try std.testing.expectEqual(@as(usize, 1), watch.calls);
    try std.testing.expect(!watch.invalid);
    try std.testing.expectEqual(@as(usize, 0), pages.leases[0].promised);
    try std.testing.expectEqual(@as(usize, 0), pages.leases[0].ids.items.len);
    if (pages.pool.holders(cached) != 1) std.debug.print("R16-01 clearLane cache holders: got={d}\n", .{pages.pool.holders(cached)});
    try std.testing.expectEqual(@as(u32, 1), pages.pool.holders(cached)); // radix still owns the immutable page
    const after = pages.pool.census();
    try std.testing.expectEqual(pages.leases[1].promised, after.promised);
    try std.testing.expectEqual(@as(usize, 1), after.promised); // lane 1 keeps its own reservation
    try std.testing.expect(after.promised <= after.free);
    if (after.kept != 1) std.debug.print("R16-01 clearLane kept pages: got={d}\n", .{after.kept});
    try std.testing.expectEqual(@as(usize, 1), after.kept);
    pages.pool.release(cached);
    pages.finish(1);
    try std.testing.expectEqual(@as(usize, 0), pages.pool.census().promised);
    try std.testing.expect(pages.idle());
}

test "Qwen4 recoverable prefix adoption failure returns a shared lease without phantom promises" {
    var problem: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-paged.json"), &problem);
    defer c.deinit();
    const layout = try layout_mod.Page.layout(&c, 16);
    const layouts = try testLayouts(&c, layout, 16, 2);
    const page_count = 2 + 2 * layouts.pool.runPages();
    const page_bytes: usize = @intCast(layouts.pool.pageBytes());
    var backend: Backend = .{ .fail_writes = 1 };
    defer backend.deinit();
    const pages = try Pages(Backend).init(a, &backend, layout, layouts.pool, layouts.state, 2, 2, 16, page_count, page_count * page_bytes + 2 * @sizeOf(u32));
    defer pages.deinit();

    var cached_page: [1]u32 = undefined;
    try std.testing.expect(pages.pool.hold(&cached_page));
    const cached = cached_page[0];
    pages.pool.retain(cached); // radix handout gives the request a second reference
    try pages.pool.promise(&pages.leases[1], pages.pool.available());
    const before = pages.pool.census();
    try std.testing.expect(before.free > 0);
    try std.testing.expectEqual(before.free, before.promised);

    var watch: CensusWatch = .{};
    pages.pool.notify = .{ .ctx = &watch, .call = CensusWatch.changed };
    const outcome = pages.adoptOutcome(0, &.{cached});
    pages.pool.notify = null;
    switch (outcome) {
        .rolled_back => {},
        else => return error.Qwen4UnexpectedMutationOutcome,
    }
    try std.testing.expectError(error.PlantedWrite, outcome.check());
    try std.testing.expect(!pages.pool.quarantined.load(.acquire));
    try std.testing.expect(!watch.invalid);
    try std.testing.expectEqual(@as(u32, 1), pages.pool.holders(cached)); // only the radix reference remains
    try std.testing.expectEqual(@as(usize, 0), pages.leases[0].promised);
    try std.testing.expectEqual(@as(usize, 0), pages.leases[0].ids.items.len);
    try std.testing.expectEqual(@as(usize, 1), pages.pool.census().promised);
    try std.testing.expectEqual(@as(usize, 1), pages.pool.census().free);
    try std.testing.expectEqual(@as(usize, 0), pages.pool.available());

    pages.pool.unpromise(&pages.leases[1]);
    pages.pool.release(cached);
    try std.testing.expect(pages.idle());
}

test "Qwen4 failed cover upload repairs its introduced table slots before rollback" {
    var problem: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-paged.json"), &problem);
    defer c.deinit();
    const layout = try layout_mod.Page.layout(&c, 16);
    const layouts = try testLayouts(&c, layout, 16, 2);
    const page_count = 2 + 2 * layouts.pool.runPages();
    const page_bytes: usize = @intCast(layouts.pool.pageBytes());

    // A completed first upload plus a completed repair gives a genuine rollback.
    var backend: Backend = .{ .defer_ops = true, .fail_writes = 1 };
    defer backend.deinit();
    const pages = try Pages(Backend).init(a, &backend, layout, layouts.pool, layouts.state, 2, 2, 16, page_count, page_count * page_bytes + 2 * @sizeOf(u32));
    defer pages.deinit();
    try pages.admit(0, 1, 0);
    const outcome = pages.coverOutcome(0, 16);
    switch (outcome) {
        .rolled_back => {},
        else => return error.Qwen4UnexpectedMutationOutcome,
    }
    try std.testing.expectError(error.PlantedWrite, outcome.check());
    try std.testing.expect(!pages.pool.quarantined.load(.acquire));
    try std.testing.expectEqual(@as(usize, 0), pages.ids(0).len);
    try std.testing.expectEqual(@as(usize, 0), backend.pending.items.len);
    var table_id: u32 = undefined;
    @memcpy(std.mem.asBytes(&table_id), pages.tables[pages.tableView(0).offset..][0..@sizeOf(u32)]);
    try std.testing.expectEqual(@import("core").kv_pool.retirement.none, table_id);
    const census = pages.pool.census();
    try std.testing.expectEqual(@as(usize, 2), census.free);
    try std.testing.expectEqual(@as(usize, 0), census.kept);
    try std.testing.expectEqual(@as(usize, 1), census.promised);
    try std.testing.expectEqual(@as(usize, 1), pages.pool.available());
}

test "Qwen4 failed cover repair write or drain quarantines and retains the page lease" {
    for ([_]bool{ false, true }) |fail_repair_drain| {
        var problem: cfg.Problem = .{};
        var c = try cfg.parse(a, @embedFile("fixtures/tiny-paged.json"), &problem);
        defer c.deinit();
        const layout = try layout_mod.Page.layout(&c, 16);
        const layouts = try testLayouts(&c, layout, 16, 2);
        const page_count = 2 + 2 * layouts.pool.runPages();
        const page_bytes: usize = @intCast(layouts.pool.pageBytes());
        var backend: Backend = .{ .defer_ops = true, .fail_writes = if (fail_repair_drain) 1 else 2 };
        if (fail_repair_drain) backend.drains_before_failure = 1;
        defer backend.deinit();
        const pages = try Pages(Backend).init(a, &backend, layout, layouts.pool, layouts.state, 2, 2, 16, page_count, page_count * page_bytes + 2 * @sizeOf(u32));
        defer pages.deinit();
        try pages.admit(0, 1, 0);
        const outcome = pages.coverOutcome(0, 16);
        switch (outcome) {
            .quarantined => {},
            else => return error.Qwen4UnexpectedMutationOutcome,
        }
        try std.testing.expectError(error.PlantedWrite, outcome.check());
        try std.testing.expect(pages.pool.quarantined.load(.acquire));
        try std.testing.expectEqual(@as(usize, 1), pages.ids(0).len);
        const retained = pages.ids(0)[0];
        try std.testing.expectEqual(@as(u32, 1), pages.pool.holders(retained));
        if (fail_repair_drain) {
            try std.testing.expectEqual(@as(usize, 1), backend.pending.items.len);
            backend.drains_before_failure = null;
            try backend.drain();
            try std.testing.expect(pages.pool.quarantined.load(.acquire));
        } else {
            try std.testing.expectEqual(@as(usize, 0), backend.pending.items.len);
        }
        pages.finish(0);
        try std.testing.expect(pages.idle());
    }
}

test "Qwen4 queued failure, cache eviction, and lane teardown cannot reuse the arena before drain" {
    var problem: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-paged.json"), &problem);
    defer c.deinit();
    const layout = try layout_mod.Page.layout(&c, 16);
    const layouts = try testLayouts(&c, layout, 16, 2);
    const state_pages = layouts.pool.runPages();
    const page_bytes: usize = @intCast(layouts.pool.pageBytes());
    const page_count = 2 + 2 * state_pages;
    var backend: Backend = .{};
    defer backend.deinit();
    const pages = try Pages(Backend).init(a, &backend, layout, layouts.pool, layouts.state, 2, 2, 16, page_count, page_count * page_bytes + 2 * @sizeOf(u32));
    defer pages.deinit();

    try pages.admit(0, 1, 0);
    try pages.cover(0, 16);
    const shared = pages.ids(0)[0];
    const old_offset = @as(usize, shared) * page_bytes;
    pages.arena[old_offset] = 0x5d;
    pages.pool.retain(shared); // radix owns the old immutable page
    pages.pool.retain(shared); // Tree.take hands a temporary adoption hold to the request
    try pages.adopt(1, &.{shared});
    try pages.admit(1, 1, 0);

    // Submit the COW copy and table update, then make the synchronization fail before either completes.
    backend.defer_ops = true;
    backend.fail_writes = 1;
    backend.fail_drain = true;
    try std.testing.expectError(error.PlantedWrite, pages.prepareWrite(1, 0, 1));
    try std.testing.expect(pages.pool.quarantined.load(.acquire));
    try std.testing.expect(!pages.pool.fits(0));
    try std.testing.expectError(error.LaneMemory, pages.pool.promise(&pages.leases[0], 1));
    try std.testing.expectEqual(@as(usize, 2), backend.pending.items.len);
    try std.testing.expectEqual(@as(usize, 2), pages.ids(1).len);
    const submitted = pages.ids(1)[1];
    try std.testing.expect(pages.pool.holders(shared) >= 2);
    try std.testing.expectEqual(@as(u32, 1), pages.pool.holders(submitted));
    try std.testing.expectEqual(@as(usize, 0), pages.pool.census().free);
    try std.testing.expectEqual(2 * state_pages + 2, pages.pool.census().leased);
    try std.testing.expectEqual(@as(usize, 1), pages.pool.census().kept);
    try std.testing.expectEqual(@as(usize, 0), pages.pool.census().pending);

    // Cache flush/eviction and lane teardown may drop logical holders, but quarantine still blocks every new lease.
    pages.pool.release(shared);
    pages.finish(0);
    pages.finish(1);
    try std.testing.expectEqual(page_count - 2 * state_pages, pages.pool.census().free);
    try std.testing.expectEqual(2 * state_pages, pages.pool.census().leased);
    try std.testing.expect(!pages.pool.fits(0));
    try std.testing.expectError(error.LaneMemory, pages.pool.promise(&pages.leases[0], 1));

    // The recovery drain applies queued operations FIFO before any holder can finish or reuse a page.
    backend.fail_drain = false;
    try backend.drain();
    try std.testing.expect(pages.pool.quarantined.load(.acquire));
    try std.testing.expect(!pages.pool.fits(0));
    try std.testing.expectEqual(@as(usize, 0), backend.pending.items.len);
    try std.testing.expectEqual(@as(u8, 0x5d), pages.arena[@as(usize, submitted) * page_bytes]);
    var table_id: u32 = undefined;
    const table_at = pages.tableView(1).offset;
    @memcpy(std.mem.asBytes(&table_id), pages.tables[table_at..][0..@sizeOf(u32)]);
    try std.testing.expectEqual(submitted, table_id);

    try std.testing.expect(pages.idle());
    try std.testing.expectEqual(@as(usize, 0), pages.pool.census().pending);
}

test "Qwen4 failed asynchronous prefix adoption quarantines pages until table upload completion" {
    var problem: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-paged.json"), &problem);
    defer c.deinit();
    const layout = try layout_mod.Page.layout(&c, 16);
    const layouts = try testLayouts(&c, layout, 16, 2);
    const page_bytes: usize = @intCast(layouts.pool.pageBytes());
    const page_count = 2 + 2 * layouts.pool.runPages();
    var backend: Backend = .{};
    defer backend.deinit();
    const pages = try Pages(Backend).init(a, &backend, layout, layouts.pool, layouts.state, 2, 2, 16, page_count, page_count * page_bytes + 2 * @sizeOf(u32));
    defer pages.deinit();

    try pages.admit(0, 1, 0);
    try pages.cover(0, 16);
    const saved = pages.ids(0)[0];
    pages.pool.retain(saved);
    pages.clearLane(0);
    try std.testing.expectEqual(@as(u32, 1), pages.pool.holders(saved));

    pages.pool.retain(saved); // Tree.take's temporary hold is separate from the cached page
    backend.defer_ops = true;
    backend.fail_writes = 1;
    backend.fail_drain = true;
    try std.testing.expectError(error.PlantedWrite, pages.adopt(1, &.{saved}));
    try std.testing.expect(pages.pool.quarantined.load(.acquire));
    try std.testing.expect(!pages.pool.fits(0));
    try std.testing.expectError(error.LaneMemory, pages.pool.promise(&pages.leases[0], 1));
    try std.testing.expectEqual(@as(usize, 1), pages.ids(1).len);
    try std.testing.expectEqual(@as(u32, 2), pages.pool.holders(saved));
    try std.testing.expectEqual(@as(usize, 1), backend.pending.items.len);
    try std.testing.expectEqual(@as(usize, 1), pages.pool.census().kept);
    try std.testing.expectEqual(@as(usize, 0), pages.pool.census().pending);

    backend.fail_drain = false;
    try backend.drain();
    try std.testing.expect(pages.pool.quarantined.load(.acquire));
    try std.testing.expect(!pages.pool.fits(0));
    var table_id: u32 = undefined;
    @memcpy(std.mem.asBytes(&table_id), pages.tables[pages.tableView(1).offset..][0..@sizeOf(u32)]);
    try std.testing.expectEqual(saved, table_id);
    pages.finish(1);
    pages.pool.release(saved);
    try std.testing.expect(pages.idle());
}

test "Qwen4 shared-page table changes commit, roll back, or quarantine with both owners accounted" {
    for (0..4) |case| {
        var problem: cfg.Problem = .{};
        var c = try cfg.parse(a, @embedFile("fixtures/tiny-paged.json"), &problem);
        defer c.deinit();
        const layout = try layout_mod.Page.layout(&c, 16);
        const layouts = try testLayouts(&c, layout, 16, 2);
        const page_bytes: usize = @intCast(layouts.pool.pageBytes());
        const page_count = 2 + 2 * layouts.pool.runPages();
        var backend: Backend = .{};
        defer backend.deinit();
        const pages = try Pages(Backend).init(a, &backend, layout, layouts.pool, layouts.state, 2, 2, 16, page_count, page_count * page_bytes + 2 * @sizeOf(u32));
        defer pages.deinit();

        try pages.admit(0, 1, 0);
        try pages.cover(0, 16);
        const old = pages.ids(0)[0];
        try pages.admit(1, 1, 0);
        try pages.cover(1, 16);
        const replacement = pages.ids(1)[0];
        pages.pool.retain(replacement);
        pages.finish(1);

        backend.defer_ops = true;
        if (case == 1 or case == 3) backend.fail_writes = 1 else if (case == 2) backend.fail_writes = 2;
        if (case == 3) backend.drains_before_failure = 1;
        const outcome = pages.shareOutcome(0, 0, replacement);
        switch (case) {
            0 => switch (outcome) {
                .committed => {},
                else => return error.Qwen4UnexpectedMutationOutcome,
            },
            1 => {
                try std.testing.expectError(error.PlantedWrite, outcome.check());
                switch (outcome) {
                    .rolled_back => {},
                    else => return error.Qwen4UnexpectedMutationOutcome,
                }
                try std.testing.expect(!pages.pool.quarantined.load(.acquire));
            },
            2, 3 => {
                try std.testing.expectError(error.PlantedWrite, outcome.check());
                switch (outcome) {
                    .quarantined => {},
                    else => return error.Qwen4UnexpectedMutationOutcome,
                }
                try std.testing.expect(pages.pool.quarantined.load(.acquire));
            },
            else => unreachable,
        }
        if (case == 0 or case == 3) {
            if (case == 3) backend.drains_before_failure = null;
            try backend.drain();
        }
        var table_id: u32 = undefined;
        @memcpy(std.mem.asBytes(&table_id), pages.tables[pages.tableView(0).offset..][0..@sizeOf(u32)]);
        try std.testing.expectEqual(if (case == 0) replacement else old, table_id);
        try std.testing.expectEqual(if (case == 0) replacement else old, pages.ids(0)[0]);
        try std.testing.expectEqual(@as(u32, if (case == 0) 0 else 1), pages.pool.holders(old));
        try std.testing.expectEqual(@as(u32, if (case == 0) 2 else 1), pages.pool.holders(replacement));
        try std.testing.expectEqual(@as(usize, 0), backend.pending.items.len);

        pages.finish(0);
        pages.pool.release(replacement);
        try std.testing.expect(pages.idle());
    }
}
