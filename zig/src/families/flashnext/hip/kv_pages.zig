//! Device KV on pages: each slot a reserved range in the flat layout, its growing runs mapped from one shared pool.
const std = @import("std");
const hip = @import("hip");
const kv = @import("core").kv_pool;
const cache = @import("cache.zig");
const Engine = @import("engine.zig").Engine;
const config = @import("../config.zig");

const none = std.math.maxInt(u32);
/// The buffer whose free invalidates device translations, held from the pool's creation.
const flush_bytes: usize = 2 << 20;

/// What places pages: the device's virtual memory, or a test's record of it.
pub const Mapper = struct {
    ctx: *anyopaque,
    reserve: *const fn (ctx: *anyopaque, bytes: usize) anyerror!u64,
    free: *const fn (ctx: *anyopaque, base: u64, bytes: usize) anyerror!void,
    /// Page `id` at `at`; MapRetained means failed rollback still owns that mapping.
    map: *const fn (ctx: *anyopaque, at: u64, id: u32) anyerror!void,
    /// The page at `at` zeroed as a fresh allocation is: a stream never reads another's stale rows.
    clear: *const fn (ctx: *anyopaque, at: u64) anyerror!void,
    unmap: *const fn (ctx: *anyopaque, at: u64) anyerror!void,
    /// Before mapping or unmapping (prior work done) and after mapping and clearing (the clears done).
    quiesce: *const fn (ctx: *anyopaque) anyerror!void,
    /// After map/access or unmap: invalidate translations; false keeps the affected pages owned and unusable.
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
    /// Page-table edits may still be cached: no reuse or device writes until a flush succeeds.
    pending: bool = false,
    /// The next flush's buffer, so a flush needs no allocation when memory is short.
    spare: ?hip.DeviceBuffer = null,

    /// A failed retirement refuses new admissions until this pool is destroyed.
    failed: bool = false,
    /// Failed slot teardown stays owned until final pool cleanup retries it.
    quarantined: ?*Slot = null,
    slots: usize = 0,
    /// The old spare was freed, but its completion still needs confirmation.
    flush_freed: bool = false,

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
        errdefer v.release(handles) catch @panic("HIP physical page cleanup failed");
        var spare = try spareOf(r);
        errdefer spare.freeChecked() catch @panic("HIP flush buffer cleanup failed");
        const s = try init(gpa, count, v.page, undefined);
        s.vmm = v;
        s.runtime = r;
        s.handles = handles;
        s.spare = spare;
        s.mapper = .{ .ctx = s, .reserve = devReserve, .free = devFree, .map = devMap, .clear = devClear, .unmap = devUnmap, .quiesce = devQuiesce, .flush = devFlush };
        return s;
    }

    pub fn deinit(s: *Shared) void {
        while (s.quarantined) |slot| {
            slot.unmapAll() catch @panic("HIP KV retirement failed during pool teardown");
            s.quarantined = slot.next;
            slot.destroy();
        }
        if (s.slots != 0 or !s.pool.idle()) @panic("HIP KV pool still owns live slots or leases");
        if (s.runtime) |r| hip.runtime.check(r.api.hipDeviceSynchronize()) catch @panic("HIP KV completion failed during teardown");
        if (s.spare) |*b| b.freeChecked() catch @panic("HIP flush buffer cleanup failed");
        if (s.vmm) |v| v.release(s.handles) catch @panic("HIP physical page cleanup failed");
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
    fn devFree(ctx: *anyopaque, base: u64, bytes: usize) anyerror!void {
        try dev(ctx).vmm.?.free(base, bytes);
    }
    fn devMap(ctx: *anyopaque, at: u64, id: u32) anyerror!void {
        const s = dev(ctx);
        try s.vmm.?.map(at, s.handles[id]);
    }
    fn devClear(ctx: *anyopaque, at: u64) anyerror!void {
        const s = dev(ctx);
        try hip.runtime.check(s.runtime.?.api.hipMemsetD32Async(@ptrFromInt(at), 0, s.page / 4, null));
    }
    fn devUnmap(ctx: *anyopaque, at: u64) anyerror!void {
        try dev(ctx).vmm.?.unmap(at);
    }
    fn devQuiesce(ctx: *anyopaque) anyerror!void {
        if (dev(ctx).runtime) |r| try hip.runtime.check(r.api.hipDeviceSynchronize());
    }
    /// amdgpu can leave VMM translations stale; an ordinary free invalidates after the latest page-table edits.
    fn devFlush(ctx: *anyopaque) bool {
        const s = dev(ctx);
        const r = s.runtime orelse return true;
        hip.runtime.check(r.api.hipDeviceSynchronize()) catch return false;
        if (!s.flush_freed) {
            s.ensureSpare() catch return false;
            s.spare.?.freeChecked() catch return false;
            s.spare = null;
            s.flush_freed = true;
        }
        hip.runtime.check(r.api.hipDeviceSynchronize()) catch return false;
        s.flush_freed = false;
        s.ensureSpare() catch return false;
        return true;
    }
    fn ensureSpare(s: *Shared) !void {
        if (s.spare == null) s.spare = try hip.DeviceBuffer.alloc(s.runtime.?, flush_bytes);
        try s.spare.?.fill32(0);
    }
    fn spareOf(r: *const hip.Runtime) !hip.DeviceBuffer {
        var b = try hip.DeviceBuffer.alloc(r, flush_bytes);
        errdefer b.freeChecked() catch @panic("HIP flush buffer cleanup failed");
        try b.fill32(0);
        return b;
    }

    /// Confirm the device has invalidated translations after the latest page-table edits.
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

    retiring: bool = false,
    next: ?*Slot = null,

    pub fn init(shared: *Shared, l: cache.Layout) !*Slot {
        if (shared.failed) return error.KvRetirement;
        const s = try empty(shared, l);
        errdefer s.deinit();
        try shared.pool.promise(&s.fixed, pagesFor(l, 0, shared.page));
        try s.mapRuns(0, &s.fixed, false);
        return s;
    }

    fn empty(shared: *Shared, l: cache.Layout) !*Slot {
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
        shared.slots += 1;
        return s;
    }

    pub fn deinit(s: *Slot) void {
        s.unmapAll() catch {
            s.shared.failed = true;
            s.shared.pending = true;
            s.next = s.shared.quarantined;
            s.shared.quarantined = s;
            return;
        };
        s.destroy();
    }

    fn destroy(s: *Slot) void {
        const gpa = s.shared.gpa;
        s.shared.slots -= 1;
        s.grown.deinit(gpa);
        gpa.free(s.ids);
        gpa.destroy(s);
    }

    fn unmapAll(s: *Slot) !void {
        try s.releaseChecked();
        const m = s.shared.mapper;
        try m.quiesce(m.ctx);
        for (s.ids, 0..) |id, p| if (id != none) {
            s.shared.pending = true;
            try m.unmap(m.ctx, s.base + p * s.shared.page);
            s.ids[p] = none;
        };
        try s.shared.settle();
        try m.free(m.ctx, s.base, s.bytes);
        s.shared.pool.finish(&s.fixed);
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
        if (s.shared.failed) return error.KvRetirement;
        if (s.retiring) try s.releaseChecked();
        const want = s.need(@min(total, s.layout.cap));
        if (want > s.shared.most) return error.KvPoolTooSmall;
        if (want > s.grow.promised) try s.shared.pool.promise(&s.grow, want - s.grow.promised);
        try s.cover(prompt);
    }

    /// Pages behind every growing run's first `len` positions, past the promise only if the pool has them.
    pub fn cover(s: *Slot, len: usize) !void {
        if (s.shared.failed) return error.KvRetirement;
        if (s.retiring) try s.releaseChecked();
        if (len <= s.covered) return;
        try s.mapRuns(len, &s.grow, true);
    }

    fn rollbackMapped(s: *Slot, mapped: []const u32, growing: bool, needs_quiesce: bool) void {
        if (mapped.len == 0) return;
        const m = s.shared.mapper;
        s.shared.pending = true;
        if (needs_quiesce) m.quiesce(m.ctx) catch {
            s.shared.failed = true;
            return;
        };
        var i = mapped.len;
        while (i > 0) {
            i -= 1;
            const p = mapped[i];
            m.unmap(m.ctx, s.base + p * s.shared.page) catch {
                s.shared.failed = true;
                return;
            };
            s.ids[p] = none;
            if (growing) _ = s.grown.pop();
        }
    }

    fn mapRuns(s: *Slot, len: usize, lease: *kv.Lease, growing: bool) !void {
        const page = s.shared.page;
        const m = s.shared.mapper;
        var covered: usize = s.layout.cap;
        var quiesced = false;
        const start_grown = s.grown.items.len;
        var fixed_mapped: std.ArrayList(u32) = .empty;
        defer fixed_mapped.deinit(s.shared.gpa);
        var it: Runs = .{ .l = s.layout, .len = len };
        while (it.next()) |r| {
            if (r.grows != growing) continue;
            if (r.end > r.start) {
                const last = (r.end - 1) / page;
                for (r.start / page..last + 1) |p| if (s.ids[p] == none) {
                    if (!quiesced) {
                        m.quiesce(m.ctx) catch |err| {
                            s.shared.failed = true;
                            s.shared.pending = true;
                            return err;
                        };
                        quiesced = true;
                    }
                    if (growing) {
                        s.grown.ensureUnusedCapacity(s.shared.gpa, 1) catch |err| {
                            s.rollbackMapped(s.grown.items[start_grown..], true, false);
                            return err;
                        };
                    } else {
                        fixed_mapped.ensureUnusedCapacity(s.shared.gpa, 1) catch |err| {
                            s.rollbackMapped(fixed_mapped.items, false, false);
                            return err;
                        };
                    }
                    if (lease.promised == 0) s.shared.pool.promise(lease, 1) catch |err| {
                        s.rollbackMapped(if (growing) s.grown.items[start_grown..] else fixed_mapped.items, growing, false);
                        return err;
                    };
                    s.shared.settle() catch |err| {
                        s.rollbackMapped(if (growing) s.grown.items[start_grown..] else fixed_mapped.items, growing, false);
                        return err;
                    };
                    const id = s.shared.pool.take(lease) catch |err| {
                        s.rollbackMapped(if (growing) s.grown.items[start_grown..] else fixed_mapped.items, growing, false);
                        return err;
                    };
                    const at = s.base + p * page;
                    m.map(m.ctx, at, id) catch |err| {
                        s.shared.pending = true;
                        if (err == error.MapRetained) {
                            s.ids[p] = id;
                            if (growing) s.grown.appendAssumeCapacity(@intCast(p)) else fixed_mapped.appendAssumeCapacity(@intCast(p));
                            s.shared.failed = true;
                            return err;
                        }
                        s.rollbackMapped(if (growing) s.grown.items[start_grown..] else fixed_mapped.items, growing, false);
                        return err;
                    };
                    s.ids[p] = id;
                    if (growing) s.grown.appendAssumeCapacity(@intCast(p)) else fixed_mapped.appendAssumeCapacity(@intCast(p));
                };
            }
            if (growing) covered = @min(covered, coverage(r, page));
        }
        const newly = if (growing) s.grown.items[start_grown..] else fixed_mapped.items;
        if (newly.len > 0) {
            m.quiesce(m.ctx) catch |err| {
                s.shared.failed = true;
                s.rollbackMapped(newly, growing, false);
                return err;
            };
            s.shared.pending = true;
            s.shared.settle() catch |err| {
                s.shared.failed = true;
                return err;
            };
            for (newly, 0..) |p, idx| {
                m.clear(m.ctx, s.base + p * page) catch |err| {
                    s.rollbackMapped(newly[idx..], growing, true);
                    return err;
                };
            }
            m.quiesce(m.ctx) catch |err| {
                s.shared.failed = true;
                s.shared.pending = true;
                return err;
            };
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
        s.releaseChecked() catch {};
    }

    fn releaseChecked(s: *Slot) !void {
        const m = s.shared.mapper;
        s.retiring = true;
        s.covered = 0;
        try s.shared.settle();
        if (s.grown.items.len > 0) m.quiesce(m.ctx) catch |err| {
            s.shared.failed = true;
            s.shared.pending = true;
            return err;
        };
        for (s.grown.items) |p| {
            if (s.ids[p] == none) continue;
            s.shared.pending = true;
            m.unmap(m.ctx, s.base + p * s.shared.page) catch |err| {
                s.shared.failed = true;
                return err;
            };
            s.ids[p] = none;
        }
        try s.shared.settle();
        s.grown.clearRetainingCapacity();
        s.shared.pool.finish(&s.grow);
        s.retiring = false;
    }
};

/// kv_pages for `e`: off without VMM, on `kv=host`, or above one rank; `auto` when flat KV holds too few streams.
pub fn resolve(e: *Engine, scratch: usize) !hip.Policy.KvPages {
    const asked = e.o.policy.kv_pages;
    if (asked == .off or e.o.world > 1 or e.o.policy.kv == .host) return .off;
    if (hip.vmm.Vmm.open(&e.driver, e.ctx.device) == null) return if (asked == .on) error.NoVirtualMemory else .off;
    if (asked == .on) return .on;
    if (e.o.want <= 1) return .off;
    const room = (try hip.admission.budget(e.gpa, e.io, e.ctx)).room(hip.usage(false).device) -| scratch;
    return if (room / e.streamBytes(e.o.capacity) < e.o.want) .on else .off;
}

/// A stream's device cache bytes: non-sparse state on `kv=host`, initial pages on VMM, else flat.
pub fn slotBytes(e: *const Engine, l: cache.Layout) usize {
    if (e.o.policy.kv == .host) return @max(l.restBytes(), 4);
    if (e.o.policy.kv_pages != .on) return l.bytes();
    return pagesFor(l, 1, hip.vmm.page_bytes) * hip.vmm.page_bytes;
}

fn layoutOf(e: *const Engine) !cache.Layout {
    var buf: [config.max_layers]bool = undefined;
    return cache.Layout.of(e.weights.model.dims, try e.kinds(&buf), e.o.capacity, e.act);
}

/// The pages behind every slot: the room past `streams` streams' other bytes (`per` each, `credited` already held).
pub fn open(e: *Engine, streams: usize, per: usize, credited: u64) !void {
    if (e.o.policy.kv_pages != .on or e.o.policy.kv == .host) return;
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

test {
    _ = @import("kv_pages_test.zig");
    _ = @import("kv_pages_fault_test.zig");
    _ = @import("kv_pages_order_test.zig");
}
