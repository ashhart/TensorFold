//! Gemma's paged leases and prompt store; snapshots hold sliding tails in pages of the same pool.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const lanes = @import("lanes");
const fwd = @import("cuda_forward.zig");
const snap = @import("cuda_snap.zig");
const Stream = lanes.Stream;
const max_window = @import("cuda_backend.zig").max_window;

pub fn pagesFor(prompt: usize, max_new: usize) usize {
    return pagesOf(prompt + max_new + max_window);
}

fn pagesOf(n: usize) usize {
    return (n + fwd.pages.tokens - 1) / fwd.pages.tokens;
}

pub fn attach(x: anytype, extra: usize, count: usize) !void {
    try x.s.synchronize();
    if (x.relocated) |r| r.call(r.ctx);
    try fwd.pages.attach(x.m, x.s, extra, count);
    x.pool = try core.kv_pool.Pool.init(x.gpa, count, fwd.pages.pageBytes(x.m));
}

pub fn admits(x: anytype, prompt: usize, max_new: usize) bool {
    if (prompt + max_new + max_window > x.m.context) return true;
    if (std.mem.indexOfScalar(bool, x.free[0..x.m.slots], true) == null) return false;
    return if (x.pool) |*p| p.fits(pagesFor(prompt, max_new)) else true;
}

/// The pool's free pages in a seeded random order, leased in that order (a check's hook).
pub fn shufflePages(x: anytype, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    if (x.pool) |*p| prng.random().shuffle(u32, p.free[0..p.nfree]);
}

/// The idle server's line (TF_KV_SHARE: the store holds pages).
pub fn report(x: anytype) void {
    core.kv_prompts.idleLine(&(x.pool orelse return), x.prompts != null);
}

/// A slot's table entries from `from` on, for the pool's `cover` and `keepPages`.
fn Map(comptime X: type) type {
    return struct {
        x: X,
        slot: usize,
        fn write(ctx: *anyopaque, ids: []const u32, from: usize) anyerror!void {
            const m: *@This() = @ptrCast(@alignCast(ctx));
            try fwd.pages.map(m.x.m, m.x.s, m.slot, ids[from..], from);
        }
    };
}

pub fn reach(x: anytype, l: anytype, end: usize) !void {
    const p = if (x.pool) |*p| p else return;
    const n = pagesOf(end);
    if (n <= l.lease.ids.items.len) return;
    const M = Map(@TypeOf(x));
    var map: M = .{ .x = x, .slot = l.slot };
    try p.cover(&l.lease, n, .{ .ctx = &map, .write = M.write });
}

/// Restore rings while begin protects its found state, before a promise can reclaim the snapshot.
pub fn restore(x: anytype, k: *const snap.Saved) !void {
    const slot = x.restore_slot orelse return error.NoOwner;
    if (k.from != k.at or k.at == 0) return error.KeptStateMismatch;
    try snap.restore(x.m, x.s, slot, k);
    x.restored_at = k.at;
}

pub fn save(x: anytype, slot: usize, at: u32) !*snap.Saved {
    const p = if (x.pool) |*p| p else return error.NoPool;
    const ids = try x.gpa.alloc(u32, snap.blobPages(x.m, at, at));
    if (!p.hold(ids)) {
        x.gpa.free(ids);
        return error.NoCachePages;
    }
    return snap.saveShared(x.gpa, x.m, x.s, slot, at, at, ids) catch |err| {
        cuda.completion.drain(x.d, x.s, "Gemma shared snapshot save failed before pool pages could be returned");
        for (ids) |id| p.release(id);
        x.gpa.free(ids);
        return err;
    };
}

pub fn drop(x: anytype, k: *snap.Saved) void {
    if (k.blob.len > 0) {
        cuda.completion.drain(x.d, x.s, "Gemma shared snapshot drop did not drain before releasing its pool pages");
        for (k.blob) |id| x.pool.?.release(id);
        x.gpa.free(k.blob);
        k.blob = &.{};
    }
    snap.drop(x.gpa, x.s, k);
}

fn insideImage(s: *const Stream, p: usize) bool {
    for (s.images) |im| if (im.at < p and p < im.at + im.tokens) return true;
    return false;
}

pub fn opening(comptime Lane: type, x: anytype, s: *Stream) !*Lane {
    const prompt = s.prompt();
    if (prompt.len == 0) return error.EmptyPrompt;
    if (prompt.len + s.max_new + max_window > x.m.context) return error.PastContext;
    if (x.lanes.contains(s)) return error.StreamAlreadyOpen;
    const slot = std.mem.indexOfScalar(bool, x.free[0..x.m.slots], true) orelse return error.NoFreeSlot;
    var adopt: std.ArrayList(u32) = .empty;
    defer adopt.deinit(x.gpa);
    x.restore_slot = slot;
    defer x.restore_slot = null;
    x.restored_at = 0;
    var adopted = false;
    errdefer if (!adopted) for (adopt.items) |id| x.pool.?.release(id);
    const key = core.kv_prompts.cacheKey(s);
    const pr = if (s.reuse.saved == null and key != null and core.kv_prompts.cacheable(s)) x.prompts else null;
    const imgs = if (pr != null) try core.kv_prompts.images(x.gpa, s.images) else &[_]core.kv_prompts.Image{};
    defer if (pr != null) x.gpa.free(imgs);
    const q: core.kv_prompts.Query = if (key) |k|
        .{ .key = k, .prompt_len = @intCast(prompt.len), .images = imgs, .salt = s.cache_salt }
    else
        .of(prompt);
    const plan: core.kv_prompts.Plan = if (pr) |p| try p.begin(q, s.history_len, s.shared_prefixes, s, &adopt) else .{};
    if (pr != null) s.cache_why = plan.why;
    var l: Lane = .{ .slot = slot, .last = x.slot_bufs[2 * slot].ptr, .rule = x.slot_bufs[2 * slot + 1].ptr, .marks = plan.marks, .shared = pr != null };
    errdefer {
        x.m.caps[slot] = 0;
        x.pool.?.finish(&l.lease);
        x.gpa.free(l.marks);
        if (l.images) |*b| {
            x.s.synchronize() catch {};
            b.free();
        }
    }
    try x.pool.?.promise(&l.lease, pagesFor(prompt.len, s.max_new) - adopt.items.len);
    adopted = true; // adopt releases its input references itself on failure
    try x.pool.?.adopt(&l.lease, adopt.items);
    if (adopt.items.len > 0) try fwd.pages.map(x.m, x.s, slot, adopt.items, 0);
    try reach(x, &l, prompt.len);
    s.cached = 0;
    if (pr != null) {
        if (plan.from != x.restored_at or insideImage(s, plan.from)) return error.KeptStateMismatch;
        s.cached = plan.from;
        l.fill = plan.from;
    } else l.fill = x.resumeAt(s, &l, prompt.len);
    if (cuda.sample.ruleFor(s.sampling)) |rule| {
        try x.upload(l.rule, std.mem.asBytes(&rule));
        l.sampled = true;
    }
    if (s.images.len > 0) try x.encodeImages(s, &l, l.fill.?);
    try x.lanes.put(x.gpa, s, l);
    x.free[slot] = false;
    s.fill_at.store(@intCast(l.fill.?), .monotonic);
    return x.lanes.getPtr(s).?;
}

pub fn marked(x: anytype, s: *Stream, l: anytype, at: usize) !void {
    const pr = x.prompts orelse return;
    if (!l.shared) return;
    if (std.mem.indexOfScalar(u32, l.marks, @intCast(at)) != null) {
        const key = core.kv_prompts.cacheKey(s) orelse return;
        const imgs = try core.kv_prompts.images(x.gpa, s.images);
        defer x.gpa.free(imgs);
        const q: core.kv_prompts.Query = .{
            .key = key,
            .prompt_len = @intCast(s.prompt().len),
            .images = imgs,
            .salt = s.cache_salt,
        };
        const M = Map(@TypeOf(x));
        var map: M = .{ .x = x, .slot = l.slot };
        const writer: core.kv_pool.Table = .{ .ctx = &map, .write = M.write };
        if (try pr.keepPages(x.gpa, &x.pool.?, &l.lease, q, at, s, fwd.pages.tokens, writer)) l.kept += 1;
    }
    if (at == s.prompt().len) pr.report(at, s.cached, l.kept);
}

pub fn legacyOpening(comptime Lane: type, x: anytype, s: *Stream) !*Lane {
    const p = s.prompt();
    if (p.len == 0) return error.EmptyPrompt;
    if (p.len + @as(usize, s.max_new) + max_window > x.m.context) return error.PastContext;
    const got = try x.lanes.getOrPut(x.gpa, s);
    if (!got.found_existing) {
        const slot = std.mem.indexOfScalar(bool, x.free, true) orelse {
            x.lanes.removeByPtr(got.key_ptr);
            return error.NoFreeSlot;
        };
        x.free[slot] = false;
        got.value_ptr.* = .{ .slot = slot, .last = x.slot_bufs[2 * slot].ptr, .rule = x.slot_bufs[2 * slot + 1].ptr };
    }
    const l = got.value_ptr;
    l.sampled = false;
    l.mark = null;
    if (cuda.sample.ruleFor(s.sampling)) |r| {
        try x.upload(l.rule, std.mem.asBytes(&r));
        l.sampled = true;
    }
    s.cached = 0;
    l.fill = x.resumeAt(s, l, p.len); // first, so the images its kept state holds are not encoded
    if (s.images.len > 0) try x.encodeImages(s, l, l.fill.?);
    s.fill_at.store(@intCast(l.fill.?), .monotonic);
    return l;
}

test "a request holds its prompt, its reply and one verify window in whole pages of 256 positions" {
    try std.testing.expectEqual(@as(usize, 1), pagesFor(1, 1));
    try std.testing.expectEqual(@as(usize, 1), pagesFor(200, 40));
    try std.testing.expectEqual(@as(usize, 2), pagesFor(200, 41));
    try std.testing.expectEqual(@as(usize, 129), pagesFor(32768, 0));
}
