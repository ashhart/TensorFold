//! Device KV on pages: each slot a reserved range in the flat layout, its growing runs mapped from one shared pool.
const std = @import("std");
const hip = @import("hip");
const kv = @import("core").kv_pool;
const cache = @import("cache.zig");
const Engine = @import("engine.zig").Engine;
const config = @import("../config.zig");

const none = std.math.maxInt(u32);
/// The buffer whose free makes the device forget unmapped translations, held from the pool's creation.
const flush_bytes: usize = 2 << 20;

/// What places pages: the device's virtual memory, or a test's record of it.
pub const Mapper = struct {
    ctx: *anyopaque,
    reserve: *const fn (ctx: *anyopaque, bytes: usize) anyerror!u64,
    free: *const fn (ctx: *anyopaque, base: u64, bytes: usize) void,
    /// Page `id` at `at`; on an error nothing stays mapped there.
    map: *const fn (ctx: *anyopaque, at: u64, id: u32) anyerror!void,
    /// The page at `at` zeroed as a fresh allocation is: a stream never reads another's stale rows.
    clear: *const fn (ctx: *anyopaque, at: u64) anyerror!void,
    unmap: *const fn (ctx: *anyopaque, at: u64) void,
    /// Before unmapping (launches reading the pages done) and after mapping (the pages' clears done).
    quiesce: *const fn (ctx: *anyopaque) void,
    /// After unmapping: the device forgets the old translations (false: not done, so no page maps again yet).
    flush: *const fn (ctx: *anyopaque) bool,
};

/// A run of a slot's bytes: `row` bytes a position (a pooled block `ratio` positions); fixed runs never grow.
const Run = struct { start: usize, end: usize, row: usize = 0, ratio: usize = 1, grows: bool = false };

/// A slot's runs at `len` positions in address order: each sparse layer's K, V heads, raw, pooled; then the rest.
const Runs = struct {
    l: cache.Layout,
    len: usize,
    i: usize = 0,

    fn next(r: *Runs) ?Run {
        const l = r.l;
        const per = 2 * l.kv_heads + 2;
        defer r.i += 1;
        if (r.i == l.sparse * per) return .{ .start = l.sparse * l.sparseBytes(), .end = l.bytes() };
        if (r.i > l.sparse * per) return null;
        const at = r.i / per * l.sparseBytes();
        const k = r.i % per;
        const n = @min(r.len, l.cap);
        if (k < 2 * l.kv_heads) {
            const row = l.head_dim * l.act;
            const start = at + k / l.kv_heads * l.kv_bytes + k % l.kv_heads * l.cap * row;
            return .{ .start = start, .end = start + n * row, .row = row, .grows = true };
        }
        const raw = at + 2 * l.kv_bytes;
        const irow = l.index_dim * l.act;
        if (k == 2 * l.kv_heads) return .{ .start = raw, .end = raw + n * irow, .row = irow, .grows = true };
        const blocks = if (n == 0) 0 else @min(n / l.ratio + 1, l.pooled_bytes / irow);
        const pooled = raw + l.raw_bytes;
        return .{ .start = pooled, .end = pooled + blocks * irow, .row = irow, .ratio = l.ratio, .grows = true };
    }
};

/// Pages a slot laid out as `l` maps at `len` positions (0: its fixed runs alone), each counted once.
pub fn pagesFor(l: cache.Layout, len: usize, page: usize) usize {
    var it: Runs = .{ .l = l, .len = len };
    var n: usize = 0;
    var next_page: usize = 0;
    while (it.next()) |r| {
        if (r.end <= r.start) continue;
        const last = (r.end - 1) / page;
        const first = @max(r.start / page, next_page);
        if (last >= first) n += last - first + 1;
        next_page = @max(next_page, last + 1);
    }
    return n;
}

/// One pool of physical pages every slot maps from; promises keep a stream's reply in pages it is sure to get.
pub const Shared = struct {
    gpa: std.mem.Allocator,
    pool: kv.Pool,
    page: usize,
    mapper: Mapper,
    /// Pages one stream can be promised at most: the pool past every slot's fixed pages.
    most: usize,
    vmm: ?hip.vmm.Vmm = null,
    handles: []hip.vmm.Handle = &.{},
    /// The runtime whose device-wide wait comes before an unmap (null: a test's mapper).
    runtime: ?*const hip.Runtime = null,
    /// Pages were unmapped and the device may still hold their translations: nothing maps until a flush succeeds.
    pending: bool = false,
    /// The next flush's buffer, so a flush needs no allocation when memory is short.
    spare: ?hip.DeviceBuffer = null,

    pub fn init(gpa: std.mem.Allocator, count: usize, page: usize, mapper: Mapper) !*Shared {
        const s = try gpa.create(Shared);
        errdefer gpa.destroy(s);
        s.* = .{ .gpa = gpa, .pool = try kv.Pool.init(gpa, count, page), .page = page, .mapper = mapper, .most = count };
        return s;
    }

    /// `count` physical pages on the device behind `v`.
    pub fn initDevice(gpa: std.mem.Allocator, r: *const hip.Runtime, v: hip.vmm.Vmm, count: usize) !*Shared {
        const handles = try gpa.alloc(hip.vmm.Handle, count);
        errdefer gpa.free(handles);
        try v.create(handles);
        errdefer v.release(handles);
        var spare = try spareOf(r);
        errdefer spare.free();
        const s = try init(gpa, count, v.page, undefined);
        s.vmm = v;
        s.runtime = r;
        s.handles = handles;
        s.spare = spare;
        s.mapper = .{ .ctx = s, .reserve = devReserve, .free = devFree, .map = devMap, .clear = devClear, .unmap = devUnmap, .quiesce = devQuiesce, .flush = devFlush };
        return s;
    }

    pub fn deinit(s: *Shared) void {
        if (s.spare) |*b| b.free();
        if (s.vmm) |v| v.release(s.handles);
        s.gpa.free(s.handles);
        s.pool.deinit();
        s.gpa.destroy(s);
    }

    fn dev(ctx: *anyopaque) *Shared {
        return @ptrCast(@alignCast(ctx));
    }
    fn devReserve(ctx: *anyopaque, bytes: usize) anyerror!u64 {
        return dev(ctx).vmm.?.reserve(bytes);
    }
    fn devFree(ctx: *anyopaque, base: u64, bytes: usize) void {
        dev(ctx).vmm.?.free(base, bytes);
    }
    fn devMap(ctx: *anyopaque, at: u64, id: u32) anyerror!void {
        const s = dev(ctx);
        try s.vmm.?.map(at, s.handles[id]);
    }
    fn devClear(ctx: *anyopaque, at: u64) anyerror!void {
        const s = dev(ctx);
        try hip.runtime.check(s.runtime.?.api.hipMemsetD32Async(@ptrFromInt(at), 0, s.page / 4, null));
    }
    fn devUnmap(ctx: *anyopaque, at: u64) void {
        dev(ctx).vmm.?.unmap(at);
    }
    fn devQuiesce(ctx: *anyopaque) void {
        if (dev(ctx).runtime) |r| _ = r.api.hipDeviceSynchronize();
    }
    /// gfx12 amdgpu skips a VMM unmap's TLB flush (fixed upstream, 566ed98e48be); a plain free flushes them all.
    fn devFlush(ctx: *anyopaque) bool {
        const s = dev(ctx);
        const r = s.runtime orelse return true;
        var b = if (s.spare) |held| held else spareOf(r) catch return false;
        s.spare = null;
        b.free();
        _ = r.api.hipDeviceSynchronize();
        s.spare = spareOf(r) catch null;
        return true;
    }
    fn spareOf(r: *const hip.Runtime) !hip.DeviceBuffer {
        var b = try hip.DeviceBuffer.alloc(r, flush_bytes);
        errdefer b.free();
        try b.fill32(0);
        return b;
    }

    /// Every unmapped page's translation gone from the device before any page maps again.
    fn settle(s: *Shared) error{KvFlush}!void {
        if (!s.pending) return;
        if (!s.mapper.flush(s.mapper.ctx)) return error.KvFlush;
        s.pending = false;
    }
};

/// A cache slot's address range: its fixed runs mapped while it lives, its growing runs' pages leased per stream.
pub const Slot = struct {
    shared: *Shared,
    base: u64,
    bytes: usize,
    layout: cache.Layout,
    /// Each page's pool id (none: unmapped).
    ids: []u32,
    fixed: kv.Lease = .{},
    grow: kv.Lease = .{},
    /// The pages the stream's lease mapped, unmapped when it ends.
    grown: std.ArrayList(u32) = .empty,
    /// Positions every growing run has pages for.
    covered: usize = 0,

    pub fn init(shared: *Shared, l: cache.Layout) !*Slot {
        const gpa = shared.gpa;
        const page = shared.page;
        const bytes = std.mem.alignForward(usize, l.bytes(), page);
        const s = try gpa.create(Slot);
        errdefer gpa.destroy(s);
        const ids = try gpa.alloc(u32, bytes / page);
        errdefer gpa.free(ids);
        @memset(ids, none);
        const base = try shared.mapper.reserve(shared.mapper.ctx, bytes);
        s.* = .{ .shared = shared, .base = base, .bytes = bytes, .layout = l, .ids = ids };
        errdefer s.unmapAll();
        try shared.pool.promise(&s.fixed, pagesFor(l, 0, page));
        try s.mapRuns(0, &s.fixed, false);
        return s;
    }

    pub fn deinit(s: *Slot) void {
        const gpa = s.shared.gpa;
        s.unmapAll();
        s.grown.deinit(gpa);
        gpa.free(s.ids);
        gpa.destroy(s);
    }

    fn unmapAll(s: *Slot) void {
        s.release();
        const m = s.shared.mapper;
        for (s.ids, 0..) |id, p| if (id != none) m.unmap(m.ctx, s.base + p * s.shared.page);
        s.shared.pending = true;
        s.shared.settle() catch {};
        @memset(s.ids, none);
        s.shared.pool.finish(&s.fixed);
        m.free(m.ctx, s.base, s.bytes);
    }

    /// Unmapped pages the growing runs need at `len` positions.
    pub fn need(s: *const Slot, len: usize) usize {
        var it: Runs = .{ .l = s.layout, .len = len };
        var n: usize = 0;
        var next_page: usize = 0;
        while (it.next()) |r| {
            if (!r.grows or r.end <= r.start) continue;
            const last = (r.end - 1) / s.shared.page;
            var p = @max(r.start / s.shared.page, next_page);
            while (p <= last) : (p += 1) n += @intFromBool(s.ids[p] == none);
            next_page = @max(next_page, last + 1);
        }
        return n;
    }

    /// A stream begins: the pages of its `total` positions promised (LaneMemory: not now), its `prompt`'s mapped.
    pub fn admit(s: *Slot, total: usize, prompt: usize) !void {
        const want = s.need(@min(total, s.layout.cap));
        if (want > s.shared.most) return error.KvPoolTooSmall;
        if (want > s.grow.promised) try s.shared.pool.promise(&s.grow, want - s.grow.promised);
        try s.cover(prompt);
    }

    /// Pages behind every growing run's first `len` positions, past the promise only if the pool has them.
    pub fn cover(s: *Slot, len: usize) !void {
        if (len <= s.covered) return;
        try s.mapRuns(len, &s.grow, true);
    }

    fn mapRuns(s: *Slot, len: usize, lease: *kv.Lease, growing: bool) !void {
        const page = s.shared.page;
        const m = s.shared.mapper;
        var covered: usize = s.layout.cap;
        var made = false;
        defer if (made) m.quiesce(m.ctx);
        var it: Runs = .{ .l = s.layout, .len = len };
        while (it.next()) |r| {
            if (r.grows != growing) continue;
            if (r.end > r.start) {
                const last = (r.end - 1) / page;
                for (r.start / page..last + 1) |p| if (s.ids[p] == none) {
                    if (growing) try s.grown.ensureUnusedCapacity(s.shared.gpa, 1);
                    if (lease.promised == 0) try s.shared.pool.promise(lease, 1);
                    try s.shared.settle();
                    const id = try s.shared.pool.take(lease);
                    const at = s.base + p * page;
                    m.map(m.ctx, at, id) catch |err| {
                        s.shared.pending = true;
                        return err;
                    };
                    m.clear(m.ctx, at) catch |err| {
                        m.unmap(m.ctx, at);
                        s.shared.pending = true;
                        return err;
                    };
                    s.ids[p] = id;
                    made = true;
                    if (growing) s.grown.appendAssumeCapacity(@intCast(p));
                };
            }
            if (growing) covered = @min(covered, coverage(r, page));
        }
        if (growing) s.covered = covered;
    }

    /// Positions run `r`'s pages hold, its last page mapped through its end.
    fn coverage(r: Run, page: usize) usize {
        if (r.end <= r.start) return 0;
        const end = ((r.end - 1) / page + 1) * page;
        const rows = (end - r.start) / r.row;
        return if (r.ratio == 1) rows else rows * r.ratio -| 1;
    }

    /// The stream ended: the pages it grew into unmapped, them and its promise back to the pool.
    pub fn release(s: *Slot) void {
        const m = s.shared.mapper;
        if (s.grown.items.len > 0) m.quiesce(m.ctx);
        for (s.grown.items) |p| {
            m.unmap(m.ctx, s.base + p * s.shared.page);
            s.ids[p] = none;
        }
        if (s.grown.items.len > 0) {
            s.shared.pending = true;
            s.shared.settle() catch {};
        }
        s.grown.clearRetainingCapacity();
        s.shared.pool.finish(&s.grow);
        s.covered = 0;
    }
};

/// kv_pages for `e`: off without VMM or above one rank; `auto` on when flat KV holds too few streams.
pub fn resolve(e: *Engine, scratch: usize) !hip.Policy.KvPages {
    const asked = e.o.policy.kv_pages;
    if (asked == .off or e.o.world > 1) return .off;
    if (hip.vmm.Vmm.open(&e.driver, e.ctx.device) == null) return if (asked == .on) error.NoVirtualMemory else .off;
    if (asked == .on) return .on;
    if (e.o.want <= 1) return .off;
    const room = (try hip.admission.budget(e.gpa, e.io, e.ctx)).room(hip.usage(false).device) -| scratch;
    return if (room / e.streamBytes(e.o.capacity) < e.o.want) .on else .off;
}

/// A stream's cache bytes as admission counts them: on pages, its fixed runs and a page a growing run; else flat.
pub fn slotBytes(e: *const Engine, l: cache.Layout) usize {
    if (e.o.policy.kv_pages != .on) return l.bytes();
    return pagesFor(l, 1, hip.vmm.page_bytes) * hip.vmm.page_bytes;
}

fn layoutOf(e: *const Engine) !cache.Layout {
    var buf: [config.max_layers]bool = undefined;
    return cache.Layout.of(e.weights.model.dims, try e.kinds(&buf), e.o.capacity, e.act);
}

/// The pages behind every slot: the room past `streams` streams' other bytes (`per` each, `credited` already held).
pub fn open(e: *Engine, streams: usize, per: usize, credited: u64) !void {
    if (e.o.policy.kv_pages != .on) return;
    const v = hip.vmm.Vmm.open(&e.driver, e.ctx.device) orelse return error.NoVirtualMemory;
    const l = try layoutOf(e);
    const room = ((try hip.admission.budget(e.gpa, e.io, e.ctx)).room(hip.usage(false).device) +| credited) -| flush_bytes;
    const count = (room -| streams * (per -| slotBytes(e, l))) / v.page;
    const fixed = pagesFor(l, 0, v.page);
    if (count < streams * pagesFor(l, 1, v.page)) return error.KvPoolTooSmall;
    const s = try Shared.initDevice(e.gpa, &e.driver, v, count);
    s.most = count - streams * fixed;
    e.pool.pages = s;
    const gib = @as(f64, @floatFromInt(v.page)) / (1 << 30);
    std.log.info("paged KV: {d} pages of {d} MiB ({d:.2} GiB) shared by {d} streams of up to {d} positions " ++
        "({d:.2} GiB fixed each, {d:.2} GiB at the full window)", .{
        count,                                v.page >> 20,                                              gib * @as(f64, @floatFromInt(count)), streams, l.cap,
        gib * @as(f64, @floatFromInt(fixed)), gib * @as(f64, @floatFromInt(pagesFor(l, l.cap, v.page))),
    });
}

/// Before a verify: the window's rows on pages (false: the pool has none left; the stream ends at `length`).
pub fn grow(ptr: *anyopaque, w: @import("lanes").backend.Window) bool {
    const f = @import("lanes.zig").Fx.of(ptr);
    const lane = f.lanes.get(w.stream) orelse return true;
    const s = lane.caches.paged orelse return true;
    const end = @max(@as(usize, @intCast(w.positions[w.rows() - 1])), @as(usize, @intCast((w.positions[0] -| 1) + w.rows())));
    s.cover(end) catch return false;
    return true;
}

const Record = struct {
    mapped: std.AutoHashMapUnmanaged(u64, u32) = .empty,
    next: u64 = 1 << 40,
    quiesced: usize = 0,
    flushed: usize = 0,
    /// The next clear fails once; the next `flush_fails` flushes report the device not yet flushed.
    fail_clear: bool = false,
    flush_fails: usize = 0,

    fn of(ctx: *anyopaque) *Record {
        return @ptrCast(@alignCast(ctx));
    }
    fn reserve(ctx: *anyopaque, bytes: usize) anyerror!u64 {
        const r = of(ctx);
        defer r.next += bytes;
        return r.next;
    }
    fn free(_: *anyopaque, _: u64, _: usize) void {}
    fn map(ctx: *anyopaque, at: u64, id: u32) anyerror!void {
        const r = of(ctx);
        if (r.mapped.contains(at)) return error.MappedTwice;
        try r.mapped.put(std.testing.allocator, at, id);
    }
    fn clear(ctx: *anyopaque, _: u64) anyerror!void {
        const r = of(ctx);
        if (!r.fail_clear) return;
        r.fail_clear = false;
        return error.ClearFailed;
    }
    fn unmap(ctx: *anyopaque, at: u64) void {
        if (!of(ctx).mapped.remove(at)) @panic("unmapped a page never mapped");
    }
    fn quiesce(ctx: *anyopaque) void {
        of(ctx).quiesced += 1;
    }
    fn flush(ctx: *anyopaque) bool {
        const r = of(ctx);
        r.flushed += 1;
        if (r.flush_fails == 0) return true;
        r.flush_fails -= 1;
        return false;
    }
    fn mapper(r: *Record) Mapper {
        return .{ .ctx = r, .reserve = reserve, .free = free, .map = map, .clear = clear, .unmap = unmap, .quiesce = quiesce, .flush = flush };
    }
};

/// Two sparse layers of two KV heads, 64-byte pages: a K head's 32 positions a page, raw 16, pooled 128.
fn testLayout() cache.Layout {
    return .{
        .sparse = 2,
        .linear = 1,
        .act = 2,
        .cap = 256,
        .kv_bytes = 2 * 256 * 1 * 2,
        .raw_bytes = 256 * 2 * 2,
        .pooled_bytes = (256 / 4 + 1) * 2 * 2,
        .conv_bytes = 48,
        .state_bytes = 64,
        .tail_rows = 2,
        .tail_bytes = 16,
        .kv_heads = 2,
        .head_dim = 1,
        .index_dim = 2,
        .ratio = 4,
    };
}

test "a slot maps its fixed runs at once and a growing run's pages as positions reach them" {
    const l = testLayout();
    var rec: Record = .{};
    defer rec.mapped.deinit(std.testing.allocator);
    const s = try Shared.init(std.testing.allocator, 128, 64, rec.mapper());
    defer s.deinit();
    const slot = try Slot.init(s, l);
    const fixed = pagesFor(l, 0, 64);
    try std.testing.expectEqual(fixed, rec.mapped.count());
    try std.testing.expect(pagesFor(l, 1, 64) > fixed and pagesFor(l, l.cap, 64) * 64 >= l.bytes());
    for ([_]usize{ 1, 15, 16, 17, 31, 32, 33, 100, 255, 256 }) |len| {
        const before = rec.mapped.count();
        const want = slot.need(len);
        try slot.cover(len);
        try std.testing.expectEqual(before + want, rec.mapped.count());
        try std.testing.expectEqual(pagesFor(l, len, 64), rec.mapped.count());
        try std.testing.expect(slot.covered >= len and slot.need(len) == 0);
    }
    const settled = rec.quiesced;
    slot.release();
    try std.testing.expectEqual(fixed, rec.mapped.count());
    try std.testing.expectEqual(settled + 1, rec.quiesced);
    try std.testing.expectEqual(@as(usize, 1), rec.flushed);
    slot.deinit();
    try std.testing.expectEqual(@as(usize, 0), rec.mapped.count());
    try std.testing.expect(s.pool.idle());
}

test "a stream waits (LaneMemory) for the pages its reply needs until another stream's go back" {
    const l = testLayout();
    var rec: Record = .{};
    defer rec.mapped.deinit(std.testing.allocator);
    const fixed = pagesFor(l, 0, 64);
    const full = pagesFor(l, l.cap, 64) - fixed;
    const s = try Shared.init(std.testing.allocator, 2 * fixed + full + full / 2, 64, rec.mapper());
    defer s.deinit();
    s.most = s.pool.total() - 2 * fixed;
    const a = try Slot.init(s, l);
    defer a.deinit();
    const b = try Slot.init(s, l);
    defer b.deinit();
    try a.admit(l.cap, 40);
    try std.testing.expectEqual(pagesFor(l, 40, 64), rec.mapped.count() - fixed);
    try std.testing.expectError(error.LaneMemory, b.admit(l.cap, 40));
    try b.admit(64, 40); // a short reply still fits beside it
    b.release();
    s.most = 1;
    try std.testing.expectError(error.KvPoolTooSmall, b.admit(l.cap, 1));
    s.most = s.pool.total() - 2 * fixed;
    a.release();
    try b.admit(l.cap, 200);
    try std.testing.expectEqual(2 * fixed + growPages(l, 200), rec.mapped.count());
    b.release();
    try std.testing.expectEqual(s.pool.total() - 2 * fixed, s.pool.available());
}

/// Every live mapping is one of the slot's pages at the id it took, and every page it holds is mapped.
fn owned(slot: *const Slot, rec: *const Record) !void {
    var n: usize = 0;
    for (slot.ids, 0..) |id, p| if (id != none) {
        try std.testing.expectEqual(@as(?u32, id), rec.mapped.get(slot.base + p * slot.shared.page));
        n += 1;
    };
    try std.testing.expectEqual(n, rec.mapped.count());
}

test "a page whose clear fails is unmapped before the error and maps again only after a flush" {
    const l = testLayout();
    var rec: Record = .{};
    defer rec.mapped.deinit(std.testing.allocator);
    const s = try Shared.init(std.testing.allocator, 128, 64, rec.mapper());
    defer s.deinit();
    const slot = try Slot.init(s, l);
    try slot.admit(l.cap, 16);
    rec.fail_clear = true;
    try std.testing.expectError(error.ClearFailed, slot.cover(100));
    try owned(slot, &rec);
    try std.testing.expect(s.pending and slot.covered < 100);
    const flushed = rec.flushed;
    try slot.cover(100);
    try std.testing.expectEqual(flushed + 1, rec.flushed);
    try owned(slot, &rec);
    try std.testing.expect(!s.pending and slot.covered >= 100);
    slot.release();
    try std.testing.expectEqual(s.pool.total() - pagesFor(l, 0, 64), s.pool.available());
    slot.deinit();
    try std.testing.expectEqual(@as(usize, 0), rec.mapped.count());
    try std.testing.expect(s.pool.idle());
}

test "after a failed flush no page maps anywhere until a flush succeeds" {
    const l = testLayout();
    var rec: Record = .{};
    defer rec.mapped.deinit(std.testing.allocator);
    const s = try Shared.init(std.testing.allocator, 128, 64, rec.mapper());
    defer s.deinit();
    const slot = try Slot.init(s, l);
    try slot.admit(l.cap, 100);
    rec.flush_fails = 2;
    slot.release();
    try std.testing.expect(s.pending);
    try std.testing.expectEqual(pagesFor(l, 0, 64), rec.mapped.count());
    try std.testing.expectError(error.KvFlush, slot.admit(l.cap, 100));
    try std.testing.expectEqual(pagesFor(l, 0, 64), rec.mapped.count());
    try owned(slot, &rec);
    try slot.admit(l.cap, 100);
    try std.testing.expect(!s.pending and slot.covered >= 100);
    try owned(slot, &rec);
    slot.release();
    slot.deinit();
    try std.testing.expectEqual(@as(usize, 0), rec.mapped.count());
    try std.testing.expect(s.pool.idle());
}

fn growPages(l: cache.Layout, len: usize) usize {
    return pagesFor(l, len, 64) - pagesFor(l, 0, 64);
}

test "the served layout: 10 sparse layers' 262208 positions on 2 MiB pages" {
    const l: cache.Layout = .{
        .sparse = 10,
        .linear = 30,
        .act = 2,
        .cap = 262208,
        .kv_bytes = 2 * 262208 * 256 * 2,
        .raw_bytes = 262208 * 128 * 2,
        .pooled_bytes = (262208 / 4 + 1) * 128 * 2,
        .conv_bytes = 3 * 8192 * 4,
        .state_bytes = 32 * 128 * 128 * 4,
        .tail_rows = 6,
        .tail_bytes = 6 * 4096 * 2,
        .kv_heads = 2,
        .head_dim = 256,
        .index_dim = 128,
        .ratio = 4,
    };
    const page = 2 << 20;
    const full = pagesFor(l, l.cap, page);
    try std.testing.expect(full * page >= l.bytes() and full * page < l.bytes() + page);
    // a 4K-token stream: one or two pages for each K, V head, raw and pooled run, past the fixed ones
    const short = pagesFor(l, 4096, page) - pagesFor(l, 0, page);
    try std.testing.expect(short >= 10 * 6 and short <= 10 * 11);
    try std.testing.expect(pagesFor(l, 0, page) * page < 96 << 20);
}
