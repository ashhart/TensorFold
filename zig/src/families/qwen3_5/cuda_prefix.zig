//! TF_QWEN_KV_SHARE: a prompt cache over the pool's pages (prompt_radix.zig); a resume adopts them, restores the state.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
pub const radix = @import("engine_api").prompt_radix;
const kv_prompts = @import("core").kv_prompts;
const kv = @import("core").kv_pool;
const engine = @import("cuda_engine.zig");
const pages_mod = @import("cuda_pages.zig");
const caches = @import("cuda_cache.zig");

const Engine = engine.Engine;
const Cache = caches.Cache;

/// TF_QWEN_KV_SHARE=n: keep prompts as pool pages and at most n recurrent-state snapshots (0, empty or unset: off).
pub fn sharing() !usize {
    const v = @import("core").profile.given(.TF_QWEN_KV_SHARE) orelse return 0;
    return std.fmt.parseInt(usize, v, 10) catch error.BadQwenKvShare;
}

/// The latest message starts a pass keeps, floored to the 4,096-row compute grid (TF_QWEN_REQUEST_STARTS=1, #7241).
pub fn startsKept() u8 {
    return if (@import("cuda_request_starts.zig").on()) 4 else 0;
}

/// Below 4 snapshots a stream, live streams evict each other's before a resume (8 at 8 streams resumed none).
pub fn fewSnapshots(snaps: usize, parallel: usize) bool {
    return snaps > 0 and snaps < perStream() * parallel;
}

/// Snapshots a stream needs: 4, and one for each message start a pass keeps beside them.
pub fn perStream() usize {
    return 4 + @as(usize, startsKept());
}

test "TF_QWEN_KV_SHARE below 4 snapshots a stream is too few; off is not" {
    try std.testing.expect(fewSnapshots(8, 8));
    try std.testing.expect(fewSnapshots(31, 8));
    try std.testing.expect(!fewSnapshots(32, 8));
    try std.testing.expect(!fewSnapshots(0, 8));
}

test "TF_QWEN_KV_SHARE: unset, empty or whitespace-only text is off, a count keeps its meaning, other text is refused" {
    if (comptime @import("builtin").os.tag == .windows) return error.SkipZigTest;
    const t = std.testing;
    const env = @import("sys").env;
    const name = "TF_QWEN_KV_SHARE";
    const before = if (std.c.getenv(name)) |v| try t.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer {
        if (before) |v| {
            _ = env.setenv(name, v, 1);
            t.allocator.free(v);
        } else _ = env.unsetenv(name);
    }
    _ = env.unsetenv(name);
    try t.expectEqual(@as(usize, 0), try sharing());
    for ([_][:0]const u8{ "", " ", "\t", " \t\r\n" }) |v| {
        try t.expectEqual(@as(c_int, 0), env.setenv(name, v, 1));
        try t.expectEqual(@as(usize, 0), try sharing());
    }
    for ([_][:0]const u8{ "0", "32", "016" }, [_]usize{ 0, 32, 16 }) |v, n| {
        try t.expectEqual(@as(c_int, 0), env.setenv(name, v, 1));
        try t.expectEqual(n, try sharing());
    }
    for ([_][:0]const u8{ "on", " 32", "32 ", "-1" }) |v| {
        try t.expectEqual(@as(c_int, 0), env.setenv(name, v, 1));
        try t.expectError(error.BadQwenKvShare, sharing());
    }
}

/// A stream the store keeps from or restores into: its lane's cache, or (before the lane opens) the state to restore.
pub const Owner = struct { cache: ?*Cache = null, pending: ?radix.Saved = null };

/// A kept recurrent state in one bounded device buffer, or the existing pinned-host fallback.
const Snap = struct { host: cuda.HostBuffer, dev: ?cuda.DeviceBuffer = null };

fn deviceSnapshots() bool {
    const v = @import("core").profile.lookup("TF_QWEN_KV_SNAPSHOT_GPU") orelse return false;
    return std.mem.eql(u8, v, "1");
}

/// Message starts floored to the cold pass's grid, where it cuts anyway: a kept start adds a save, not a forward.
pub fn gridStarts(gpa: std.mem.Allocator, starts: []const u32) ![]u32 {
    var out: std.ArrayList(u32) = .empty;
    errdefer out.deinit(gpa);
    for (starts) |at| {
        const g = at - at % engine.grid_rows;
        if (g > 0 and (out.items.len == 0 or out.items[out.items.len - 1] != g)) try out.append(gpa, g);
    }
    return out.toOwnedSlice(gpa);
}

/// The store's rules: a state at the history, grid-floored message starts (startsKept) and the tail, 256 rows apart.
pub fn rules(page_tokens: u32) radix.Rules {
    return .{ .page = page_tokens, .min_gap = 256, .min_prompt = 0, .tail = true, .message_starts = startsKept() };
}

pub const Prefix = struct {
    gpa: std.mem.Allocator,
    e: *Engine,
    pages: *pages_mod.Pages,
    store: radix.Store,
    gpu: bool,

    pub fn init(gpa: std.mem.Allocator, e: *Engine, p: *pages_mod.Pages, snaps: usize) !*Prefix {
        const x = try gpa.create(Prefix);
        errdefer gpa.destroy(x);
        const pool_pages = radix.pagesOf(kv.Pool, &p.pool, p.layout.pageBytes());
        x.* = .{ .gpa = gpa, .e = e, .pages = p, .gpu = deviceSnapshots(), .store = try radix.Store.init(gpa, .{ .ptr = x, .vtable = &family }, pool_pages, rules(p.layout.page_tokens)) };
        errdefer x.store.deinit();
        x.store.limit(.{ .pages = p.pool.total(), .snaps = snaps });
        try p.pool.joinReclaim(.{ .ctx = x, .call = reclaim }); // a promise evicts its idle pages before it fails
        return x;
    }

    pub fn deinit(x: *Prefix) void {
        x.pages.pool.leaveReclaim(x);
        x.store.deinit(); // drops every snapshot and releases the tree's pages
        x.gpa.destroy(x);
    }

    fn reclaim(ctx: *anyopaque, want: usize) bool {
        const x: *Prefix = @ptrCast(@alignCast(ctx));
        return x.store.reclaim(want);
    }

    fn query(ids: []const u32, salt: ?u64, images: []const radix.Identity) radix.Query {
        var q = radix.Query.salted(ids, salt);
        q.images = images;
        return q;
    }

    /// A pass's query: with the request's message starts, which the store's rules keep or ignore (startsKept).
    fn queryStarts(ids: []const u32, salt: ?u64, images: []const radix.Identity, starts: []const u32) radix.Query {
        var q = query(ids, salt, images);
        q.message_starts = starts;
        return q;
    }

    /// Before a pass: the deepest kept boundary (pages in `adopt`, state in `owner.pending`) and the marks to keep.
    pub fn begin(x: *Prefix, prompt: []const u32, salt: ?u64, history_len: u32, shared: []const u32, owner: *Owner, adopt: *std.ArrayList(u32)) !radix.Plan {
        return x.beginImages(prompt, salt, &.{}, history_len, shared, owner, adopt);
    }

    pub fn beginImages(
        x: *Prefix,
        prompt: []const u32,
        salt: ?u64,
        images: []const lanes.stream.Image,
        history_len: u32,
        shared: []const u32,
        owner: *Owner,
        adopt: *std.ArrayList(u32),
    ) !radix.Plan {
        const ids = try kv_prompts.imagesAs(radix.Identity, x.gpa, images);
        defer x.gpa.free(ids);
        return x.store.begin(x.gpa, query(prompt, salt, ids), history_len, shared, owner, adopt);
    }

    /// The pending state copied into the stream's cache (its lane open and its pages adopted).
    pub fn put(x: *Prefix, owner: *Owner) !void {
        const saved = owner.pending orelse return;
        const s: *Snap = @ptrCast(@alignCast(saved));
        const cache = owner.cache.?;
        const e = x.e;
        try cache.flush(e);
        if (s.dev) |dev|
            try e.d.check(e.d.api.cuMemcpyDtoDAsync_v2(cache.state.ptr, dev.ptr, e.g.stateBytes(), e.stream.handle), "cuMemcpyDtoDAsync")
        else
            try e.d.check(e.d.api.cuMemcpyHtoDAsync_v2(cache.state.ptr, s.host.bytes.ptr, e.g.stateBytes(), e.stream.handle), "cuMemcpyHtoDAsync");
        try e.stream.synchronize();
    }

    /// At page boundary `at` the tree takes the pages it lacks and the state; ones it held replace the stream's own.
    pub fn keep(x: *Prefix, cache: *Cache, prompt: []const u32, salt: ?u64, at: usize) !void {
        return x.keepImages(cache, prompt, salt, &.{}, at);
    }

    pub fn keepImages(
        x: *Prefix,
        cache: *Cache,
        prompt: []const u32,
        salt: ?u64,
        images: []const lanes.stream.Image,
        at: usize,
    ) !void {
        if (!x.store.on()) return;
        try x.e.stream.synchronize(); // the rows below `at` are written before the tree holds them
        const img_ids = try kv_prompts.imagesAs(radix.Identity, x.gpa, images);
        defer x.gpa.free(img_ids);
        const n = at / x.pages.layout.page_tokens;
        const path = try x.gpa.alloc(u32, n);
        defer x.gpa.free(path);
        const mine = try x.gpa.dupe(u32, cache.paged.?.ids[0..n]);
        defer x.gpa.free(mine);
        var owner: Owner = .{ .cache = cache };
        const kept = x.store.keep(query(prompt, salt, img_ids), @intCast(at), &owner, mine, path);
        try x.pages.swap(cache, path[0..kept.shared]);
    }

    pub const Opened = struct { cache: *Cache, plan: radix.Plan };

    /// The deepest kept boundary of the prompt `ids` and a pool lane holding its pages; the lane's state put back.
    pub fn open(
        x: *Prefix,
        ids: []const u32,
        max_new: usize,
        history_len: u32,
        shared: []const u32,
        salt: ?u64,
    ) !Opened {
        return x.openImages(ids, max_new, history_len, shared, salt, &.{}, &.{});
    }

    pub fn openImages(
        x: *Prefix,
        ids: []const u32,
        max_new: usize,
        history_len: u32,
        shared: []const u32,
        salt: ?u64,
        images: []const lanes.stream.Image,
        message_starts: []const u32,
    ) !Opened {
        var owner: Owner = .{};
        var adopt: std.ArrayList(u32) = .empty;
        defer adopt.deinit(x.gpa);
        const img_ids = try kv_prompts.imagesAs(radix.Identity, x.gpa, images);
        defer x.gpa.free(img_ids);
        const starts = try gridStarts(x.gpa, message_starts);
        defer x.gpa.free(starts);
        var plan = try x.store.begin(x.gpa, queryStarts(ids, salt, img_ids, starts), history_len, shared, &owner, &adopt);
        // the adopted pages are held for this call until openWith takes them
        plan.marks = x.onGrid(plan) catch |err| {
            for (adopt.items) |id| x.pages.pool.release(id);
            return err;
        };
        errdefer x.gpa.free(plan.marks);
        // released if the lane cannot open: the request waits and asks again
        owner.cache = try x.pages.openWith(ids.len, max_new, adopt.items);
        errdefer _ = x.pages.close(owner.cache.?);
        try x.put(&owner);
        return .{ .cache = owner.cache.?, .plan = plan };
    }

    /// The plan's page-edge marks become real cold-pass cuts, independent of the compute chunk grid; the plan's freed.
    fn onGrid(x: *Prefix, plan: radix.Plan) ![]const u32 {
        defer x.gpa.free(plan.marks);
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(x.gpa);
        for (plan.marks) |m| {
            const g = m - m % x.pages.layout.page_tokens;
            if (g > plan.from and (out.items.len == 0 or out.items[out.items.len - 1] != g)) try out.append(x.gpa, g);
        }
        return out.toOwnedSlice(x.gpa);
    }
    test "Qwen share faults: save marks use the page grid, not the compute grid" {
        const t = std.testing;
        var p: pages_mod.Pages = undefined;
        p.layout.page_tokens = 256;
        var x: Prefix = undefined;
        x.gpa = t.allocator;
        x.pages = &p;
        const plan: radix.Plan = .{ .from = 256, .marks = try t.allocator.dupe(u32, &.{ 512, 768, 1024, 4096 }) };
        const marks = try x.onGrid(plan);
        defer t.allocator.free(marks);
        try t.expectEqualSlices(u32, &.{ 512, 768, 1024, 4096 }, marks);
    }

    fn of(ptr: *anyopaque) *Prefix {
        return @ptrCast(@alignCast(ptr));
    }

    fn snapBytes(ptr: *anyopaque, _: u32) u64 {
        return of(ptr).e.g.stateBytes();
    }

    fn freeFailedSave(e: *Engine, s: *Snap) void {
        if (s.dev) |*dev| {
            cuda.completion.drain(e.d, e.stream, "qwen3_5: a failed prefix snapshot's device copy did not drain");
            dev.free();
            return;
        }
        e.stream.synchronize() catch {
            std.log.warn("qwen3_5: a failed prefix snapshot's pinned copy goes to the copy-source quarantine", .{});
            cuda.copy_source.retainPinned(e.d, s.host, e.stream);
            return;
        };
        s.host.free();
    }

    fn save(ptr: *anyopaque, owner: ?*anyopaque, _: u32) anyerror!radix.Saved {
        const x = of(ptr);
        const o: *Owner = @ptrCast(@alignCast(owner orelse return error.NoQwenOwner));
        const cache = o.cache orelse return error.NoQwenOwner;
        const e = x.e;
        const s = try x.gpa.create(Snap);
        errdefer x.gpa.destroy(s);
        const dev: ?cuda.DeviceBuffer = if (x.gpu) cuda.DeviceBuffer.alloc(e.d, e.g.stateBytes()) catch null else null;
        const host: cuda.HostBuffer = if (dev) |_| .{ .d = e.d, .bytes = &.{} } else try cuda.HostBuffer.alloc(e.d, e.g.stateBytes());
        s.* = .{ .host = host, .dev = dev };
        errdefer freeFailedSave(e, s);
        try cache.flush(e);
        if (s.dev) |saved|
            try e.d.check(e.d.api.cuMemcpyDtoDAsync_v2(saved.ptr, cache.state.ptr, e.g.stateBytes(), e.stream.handle), "cuMemcpyDtoDAsync")
        else
            try e.d.check(e.d.api.cuMemcpyDtoHAsync_v2(s.host.bytes.ptr, cache.state.ptr, e.g.stateBytes(), e.stream.handle), "cuMemcpyDtoHAsync");
        try e.stream.synchronize();
        return @ptrCast(s);
    }

    fn restore(_: *anyopaque, owner: ?*anyopaque, saved: radix.Saved) anyerror!void {
        const o: *Owner = @ptrCast(@alignCast(owner orelse return error.NoQwenOwner));
        o.pending = saved; // copied once the stream's lane is open (put)
    }

    fn drop(ptr: *anyopaque, saved: radix.Saved) void {
        const x = of(ptr);
        const s: *Snap = @ptrCast(@alignCast(saved));
        if (s.dev) |*dev| dev.free() else s.host.free();
        x.gpa.destroy(s);
    }

    const family: radix.Snapshots.VTable = .{ .bytes = snapBytes, .save = save, .restore = restore, .drop = drop };
};
