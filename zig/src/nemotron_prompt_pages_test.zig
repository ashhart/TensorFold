//! TF_KV_SHARE on Metal (families/nemotron/prompt_pages.zig) over a recording store: who resumes and who keeps.
const std = @import("std");
const lanes = @import("lanes");
const kv = @import("core/kv_pool.zig");
const hooks = @import("core/kv_prompts.zig");
const Pass = @import("families/nemotron/prompt_pages.zig").Pass;
const t = std.testing;
const gpa = t.allocator;

/// One kept state of one prompt, its pages held by the store; `begin` hands them on as the real store does.
const Store = struct {
    pool: *kv.Pool,
    backend: *Backend,
    key: []const u32 = &.{},
    at: u32 = 0,
    pages: [2]u32 = undefined,
    begins: usize = 0,
    starts: []const u32 = &.{}, // the chunk starts the last begin was asked with
    keep_starts: []const u32 = &.{}, // and the last keep
    keeps: usize = 0,
    reports: usize = 0,

    fn of(ctx: *anyopaque) *Store {
        return @ptrCast(@alignCast(ctx));
    }
    fn begin(ctx: *anyopaque, q: hooks.Query, _: u32, _: []const u32, _: *anyopaque, adopt: *std.ArrayList(u32)) anyerror!hooks.Plan {
        const x = of(ctx);
        x.begins += 1;
        x.starts = q.starts;
        const marks = try gpa.dupe(u32, &.{256});
        if (x.at == 0 or !std.mem.startsWith(u32, q.key, x.key)) return .{ .marks = marks };
        for (x.pages) |id| x.pool.retain(id); // held once more for the stream
        try adopt.appendSlice(gpa, &x.pages);
        x.backend.pending = x; // the state the stream's pass restores
        return .{ .from = x.at, .marks = marks };
    }
    fn keep(ctx: *anyopaque, q: hooks.Query, at: u32, _: *anyopaque, mine: []const u32, path: []u32) usize {
        const x = of(ctx);
        x.keeps += 1;
        x.keep_starts = q.starts;
        x.key = q.key[0..at];
        x.at = at;
        for (mine, 0..) |id, i| {
            x.pool.retain(id);
            x.pages[i] = id;
        }
        @memcpy(path, mine);
        return mine.len;
    }
    fn report(ctx: *anyopaque, _: usize, _: u32, _: u64) void {
        of(ctx).reports += 1;
    }
    fn free(_: *anyopaque, marks: []const u32) void {
        gpa.free(marks);
    }
    const vtable: hooks.Prompts.VTable = .{ .begin = begin, .keep = keep, .report = report, .free = free };
};

/// What Pass reads of the Metal backend: the store, its pending resume and the pool its pages go back to.
const Backend = struct {
    gpa: std.mem.Allocator = gpa,
    prompts: ?hooks.Prompts = null,
    pending: ?*const anyopaque = null,
    kv_pages: ?*Pages,
};

const Pages = struct { pool: kv.Pool };

test "TF_KV_SHARE Metal: an untaught stream neither resumes from nor keeps a taught prompt's pages and state" {
    var pages: Pages = .{ .pool = try kv.Pool.init(gpa, 8, 1) };
    defer pages.pool.deinit();
    var b: Backend = .{ .kv_pages = &pages };
    var store: Store = .{ .pool = &pages.pool, .backend = &b };
    b.prompts = .{ .ctx = &store, .vtable = &Store.vtable };
    const ids: [300]u32 = @splat(7);
    // a taught pass keeps its first 256 rows: two of its lane's pages and its state
    var taught = try lanes.Stream.init(gpa, .{ .id = "taught", .prompt = &ids, .max_new = 1 });
    defer taught.deinit(gpa);
    var p = try Pass.begin(&b, &taught);
    try t.expect(p.on);
    try t.expectEqualSlices(u32, &.{256}, p.marks);
    var lane: [2]u32 = undefined;
    try t.expect(pages.pool.hold(&lane));
    var path: [2]u32 = undefined;
    try t.expectEqual(@as(usize, 2), b.prompts.?.keep(.of(taught.prompt()), 256, &taught, &lane, &path));
    p.end(&b, &taught, true);
    for (lane) |id| pages.pool.release(id); // the taught stream ends: the store's hold remains
    try t.expectEqual(@as(usize, 1), store.reports);
    // the same prompt untaught: no resume from the taught state, no pages adopted, no marks to keep at
    var plain = try lanes.Stream.init(gpa, .{ .id = "untaught", .prompt = &ids, .max_new = 1, .untaught = true });
    defer plain.deinit(gpa);
    var u = try Pass.begin(&b, &plain);
    try t.expect(!u.on);
    try t.expectEqual(@as(u32, 0), u.from);
    try t.expectEqual(@as(usize, 0), u.held());
    try t.expectEqual(@as(usize, 0), u.marks.len);
    try t.expectEqual(@as(?*const anyopaque, null), b.pending);
    u.end(&b, &plain, true);
    try t.expectEqual(@as(usize, 1), store.begins);
    try t.expectEqual(@as(usize, 1), store.keeps);
    try t.expectEqual(@as(usize, 1), store.reports);
    for (lane) |id| try t.expectEqual(@as(u32, 1), pages.pool.holders(id)); // the store's alone
    // control: a taught stream of that prompt does resume there, its adopted pages back when its pass fails
    var again = try lanes.Stream.init(gpa, .{ .id = "again", .prompt = &ids, .max_new = 1 });
    defer again.deinit(gpa);
    var c = try Pass.begin(&b, &again);
    try t.expectEqual(@as(u32, 256), c.from);
    try t.expectEqual(@as(usize, 2), c.held());
    try t.expect(b.pending != null);
    c.end(&b, &again, false);
    for (lane) |id| try t.expectEqual(@as(u32, 1), pages.pool.holders(id));
    for (lane) |id| pages.pool.release(id);
    try t.expectEqual(@as(usize, 8), pages.pool.available());
}

test "TF_KV_SHARE Metal: two folded-memory streams of one placeholder prompt neither keep nor resume each other's state" {
    var pages: Pages = .{ .pool = try kv.Pool.init(gpa, 8, 1) };
    defer pages.pool.deinit();
    var b: Backend = .{ .kv_pages = &pages };
    var store: Store = .{ .pool = &pages.pool, .backend = &b };
    b.prompts = .{ .ctx = &store, .vtable = &Store.vtable };
    // lane_stream.open's prompt for a memory: zeros where the snapshot goes, then the tail; two memories, one prompt
    var ids: [300]u32 = @splat(0);
    @memset(ids[256..], 9);
    // memory A: no plan, so no mark to keep its state at
    var a = try lanes.Stream.init(gpa, .{ .id = "memory a", .prompt = &ids, .max_new = 1, .memory_active = true });
    defer a.deinit(gpa);
    var pa = try Pass.begin(&b, &a);
    try t.expect(!pa.on);
    try t.expectEqual(@as(usize, 0), pa.marks.len);
    pa.end(&b, &a, true);
    // a state of that prompt in the store (as A kept it before the bypass)
    var lane: [2]u32 = undefined;
    try t.expect(pages.pool.hold(&lane));
    var path: [2]u32 = undefined;
    try t.expectEqual(@as(usize, 2), b.prompts.?.keep(.of(a.prompt()), 256, &a, &lane, &path));
    for (lane) |id| pages.pool.release(id);
    // memory B, another snapshot behind the same placeholders: it takes nothing of A's, its own restore decides
    var mb = try lanes.Stream.init(gpa, .{ .id = "memory b", .prompt = &ids, .max_new = 1, .memory_active = true });
    defer mb.deinit(gpa);
    var pb = try Pass.begin(&b, &mb);
    try t.expect(!pb.on);
    try t.expectEqual(@as(u32, 0), pb.from);
    try t.expectEqual(@as(usize, 0), pb.held());
    try t.expectEqual(@as(?*const anyopaque, null), b.pending);
    pb.end(&b, &mb, true);
    try t.expectEqual(@as(usize, 0), store.begins);
    try t.expectEqual(@as(usize, 0), store.reports);
    for (lane) |id| try t.expectEqual(@as(u32, 1), pages.pool.holders(id)); // the store's alone
    // control: the key is one key, so a stream without a memory of that prompt resumes on A's state
    var plain = try lanes.Stream.init(gpa, .{ .id = "plain", .prompt = &ids, .max_new = 1 });
    defer plain.deinit(gpa);
    var c = try Pass.begin(&b, &plain);
    try t.expectEqual(@as(u32, 256), c.from);
    try t.expectEqual(@as(usize, 2), c.held());
    c.end(&b, &plain, false);
    for (lane) |id| pages.pool.release(id);
    try t.expectEqual(@as(usize, 8), pages.pool.available());
}

test "TF_KV_SHARE Metal: Bolt's 16-row chunks keep on the 256-row page grid, a 2,048-row chunk on its own" {
    const page = 256; // core/metal_kv_pages.zig's page_tokens
    // Bolt (nemotron_h_puzzle): prompts take the decode kernels, 16 rows a chunk; the store keeps on whole pages
    try t.expectEqual(@as(u32, 256), hooks.shareGrid(16, page));
    // control: the other Nemotrons' 2,048-row chunk keeps its own grid, as before
    try t.expectEqual(@as(u32, 2048), hooks.shareGrid(2048, page));
    // every mark on Bolt's grid is a cold pass's 16-row seam and a page's edge, so a resume cuts as a cold pass
    const grid = hooks.shareGrid(16, page);
    var at: u32 = grid;
    while (at <= 4096) : (at += grid) {
        try t.expectEqual(@as(u32, 0), at % 16);
        try t.expectEqual(@as(u32, 0), at % page);
    }
}

test "TF_KV_SHARE Metal: a pass asks the store with its request's own chunk starts, not the store's grid" {
    var pages: Pages = .{ .pool = try kv.Pool.init(gpa, 8, 1) };
    defer pages.pool.deinit();
    var b: Backend = .{ .kv_pages = &pages };
    var store: Store = .{ .pool = &pages.pool, .backend = &b };
    b.prompts = .{ .ctx = &store, .vtable = &Store.vtable };
    const ids: [5000]u32 = @splat(7);
    // a template's starts shift the cold pass off the 2,048-row grid: 4,096 is none of its seams
    const starts = [_]u32{ 100, 2148, 4196 };
    var s = try lanes.Stream.init(gpa, .{ .id = "shifted", .prompt = &ids, .max_new = 1, .chunks = &starts });
    defer s.deinit(gpa);
    var p = try Pass.begin(&b, &s);
    try t.expect(p.on);
    try t.expectEqualSlices(u32, &starts, store.starts); // the store plans marks and resumes on these
    p.end(&b, &s, false);
    // control: a request without starts asks on the store's grid
    var g = try lanes.Stream.init(gpa, .{ .id = "grid", .prompt = &ids, .max_new = 1 });
    defer g.deinit(gpa);
    var pg = try Pass.begin(&b, &g);
    try t.expectEqual(@as(usize, 0), store.starts.len);
    pg.end(&b, &g, false);
}

test "TF_KV_SHARE Metal: the keep call site asks with the request's starts (Pass.keepInStore, the one call Pass.keep makes)" {
    var pages: Pages = .{ .pool = try kv.Pool.init(gpa, 8, 1) };
    defer pages.pool.deinit();
    var b: Backend = .{ .kv_pages = &pages };
    var store: Store = .{ .pool = &pages.pool, .backend = &b };
    b.prompts = .{ .ctx = &store, .vtable = &Store.vtable };
    const ids: [600]u32 = @splat(7);
    const starts = [_]u32{ 16, 300, 540 }; // a shifted schedule: 256 is no seam of it
    var s = try lanes.Stream.init(gpa, .{ .id = "k", .prompt = &ids, .max_new = 1, .chunks = &starts });
    defer s.deinit(gpa);
    var path: [2]u32 = undefined;
    // the stream holds its pages (the lane's), then keeps them: the store's keep retains each once more
    var mine: [2]u32 = undefined;
    try t.expect(pages.pool.hold(&mine));
    _ = Pass.keepInStore(&b, &s, 256, &mine, &path);
    try t.expectEqual(@as(usize, 1), store.keeps);
    try t.expectEqualSlices(u32, &starts, store.keep_starts); // the keep carries the stream's starts, not the grid's
    for (mine) |id| pages.pool.release(id); // the stream ends: the store's holds remain
    for (mine) |id| pages.pool.release(id); // and the store lets its holds go at the test's end
    // control: the stream without starts keeps on the grid
    var g = try lanes.Stream.init(gpa, .{ .id = "g", .prompt = &ids, .max_new = 1 });
    defer g.deinit(gpa);
    var mine2: [2]u32 = undefined;
    try t.expect(pages.pool.hold(&mine2));
    _ = Pass.keepInStore(&b, &g, 256, &mine2, &path);
    try t.expectEqual(@as(usize, 0), store.keep_starts.len);
    for (mine2) |id| pages.pool.release(id);
    for (mine2) |id| pages.pool.release(id);
}
