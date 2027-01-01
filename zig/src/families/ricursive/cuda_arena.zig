//! Ripple's caches on CUDA: every slot's sliding rings and global pages in one buffer, then the page table.
const std = @import("std");
const cuda = @import("cuda");
const cfg = @import("config.zig");
const fwd = @import("cuda_model.zig");

const wa = cuda.window_attention;
const l2_persist = cuda.memory_receipt.l2_persist;
const Stream = cuda.Stream;
const DeviceBuffer = cuda.DeviceBuffer;
const Config = cfg.Config;
const ring_rows = fwd.ring_rows;
const page_tokens = fwd.page_tokens;
const buffer_align = fwd.buffer_align;

/// The pages a slot's global layer holds: the context in whole pages.
pub fn pagesOf(context: usize) usize {
    return (context + page_tokens - 1) / page_tokens;
}

/// A layer's caches from slot 0: a sliding layer's rings [slots][ring][kv_heads][128], or (`pg`) a global's pages.
pub const Cache = struct { kc: u64, vc: u64, pg: ?wa.Pages = null };

/// One slot's rows of a layer as a snapshot copies them: position p at ring row p % ring_rows, or global row p.
pub const Span = struct { k: u64, v: u64, rows: usize, row_bytes: usize, ring: bool };

/// One slot's caches: a sliding layer's K and V rings, a global layer's K and V pages for `context`.
pub fn slotBytes(c: Config, context: usize) usize {
    const kvw = c.kvWidth();
    const g = c.globals();
    return (c.layers - g) * 2 * ring_rows * kvw * 2 + g * 2 * pagesOf(context) * page_tokens * kvw * 2;
}

/// Every slot's caches in one buffer: contiguous sliding rings first (for L2 pinning), then global pages, then table.
pub const Arena = struct {
    gpa: std.mem.Allocator,
    kv: DeviceBuffer,
    caches: []Cache, // a layer each, at slot 0
    ids: []i32, // the page table's host copy [slots][per_slot]: the call tables gather its rows
    slots: usize,
    per_slot: usize, // pages a slot's global layer holds
    kvw: usize,
    sliding_bytes: usize = 0, // contiguous prefix [kv.ptr, kv.ptr + sliding_bytes) of all sliding K/V rings

    /// `slots` slots' caches for `context` positions and the int32 table (one slot: M1's State.bytes).
    pub fn bytes(c: Config, context: usize, slots: usize) usize {
        return slots * slotBytes(c, context) + std.mem.alignForward(usize, slots * pagesOf(context) * 4, buffer_align);
    }

    /// Zeroed caches (no stale bits under a masked key), the identity table: slot s's page j is page s * per_slot + j.
    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, s: Stream, c: Config, context: usize, slots: usize) !Arena {
        const kvw = c.kvWidth();
        const per = pagesOf(context);
        var kv = try DeviceBuffer.alloc(d, bytes(c, context, slots));
        errdefer kv.free();
        try d.check(d.api.cuMemsetD8Async(kv.ptr, 0, kv.len, s.handle), "cuMemsetD8Async");
        const caches = try gpa.alloc(Cache, c.layers);
        errdefer gpa.free(caches);
        const ids = try gpa.alloc(i32, slots * per);
        errdefer gpa.free(ids);
        for (ids, 0..) |*x, i| x.* = @intCast(i);
        const table_at = kv.len - std.mem.alignForward(usize, ids.len * 4, buffer_align);
        try cuda.copy_source.enqueue(d, kv.ptr + table_at, std.mem.sliceAsBytes(ids), s);
        var at: u64 = kv.ptr;
        for (caches, 0..) |*cache, i| {
            if (c.global[i]) continue;
            const half: usize = slots * ring_rows * kvw * 2;
            cache.* = .{ .kc = at, .vc = at + half };
            at += 2 * half;
        }
        const sliding_bytes: usize = @intCast(at - kv.ptr);
        for (caches, 0..) |*cache, i| {
            if (!c.global[i]) continue;
            const half: usize = slots * per * page_tokens * kvw * 2;
            cache.* = .{
                .kc = at,
                .vc = at + half,
                .pg = .{ .table = kv.ptr + table_at, .page_elems = page_tokens * kvw, .tokens = page_tokens, .stride = per },
            };
            at += 2 * half;
        }
        std.debug.assert(at == kv.ptr + table_at);
        const out: Arena = .{
            .gpa = gpa,
            .kv = kv,
            .caches = caches,
            .ids = ids,
            .slots = slots,
            .per_slot = per,
            .kvw = kvw,
            .sliding_bytes = sliding_bytes,
        };
        _ = l2_persist.applySpan(d, s, out.slidingPersistSpan());
        return out;
    }

    /// Contiguous sliding-window K/V ring span for Blackwell sm_120 and GB10 sm_121 L2 persistence.
    pub fn slidingPersistSpan(a: *const Arena) l2_persist.Span {
        if (a.kv.ptr == 0 or a.sliding_bytes == 0) return .{};
        return .{ .ptr = a.kv.ptr, .bytes = a.sliding_bytes };
    }

    pub fn deinit(a: *Arena) void {
        a.gpa.free(a.ids);
        a.gpa.free(a.caches);
        a.kv.free();
        a.* = undefined;
    }

    /// Layer i's caches of one slot as a prompt chunk reads them: its rings, or the pools and its table row (stride 0).
    pub fn slotCache(a: *const Arena, i: usize, slot: usize) Cache {
        const c = a.caches[i];
        if (c.pg) |pg| {
            var row = pg;
            row.table += slot * a.per_slot * 4;
            row.stride = 0;
            return .{ .kc = c.kc, .vc = c.vc, .pg = row };
        }
        const ring = ring_rows * a.kvw * 2;
        return .{ .kc = c.kc + slot * ring, .vc = c.vc + slot * ring };
    }

    /// Layer i's rows of one slot.
    pub fn span(a: *const Arena, i: usize, slot: usize) Span {
        const c = a.caches[i];
        const row = a.kvw * 2;
        const rows: usize = if (c.pg != null) a.per_slot * page_tokens else ring_rows;
        return .{ .k = c.kc + slot * rows * row, .v = c.vc + slot * rows * row, .rows = rows, .row_bytes = row, .ring = c.pg == null };
    }

    /// The V pools' offset from the K pools in bf16 elements: the same in every global layer.
    pub fn vOff(a: *const Arena) usize {
        for (a.caches) |c| if (c.pg != null) return (c.vc - c.kc) / 2;
        return 0;
    }
};

test "ricursive Arena packs sliding rings contiguously ahead of global pages for Blackwell/GB10 L2 pinning" {
    const t = std.testing;
    const abi = cuda.abi;
    const Fake = struct {
        var next_ptr: u64 = 0x3000_0000;
        var live_dev: usize = 0;
        var host_slots: [8]?[]align(16) u8 = @splat(null);

        fn reset() void {
            next_ptr = 0x3000_0000;
            live_dev = 0;
            host_slots = @splat(null);
        }
        fn memAlloc(out: *abi.DevicePtr, len: usize) callconv(.c) abi.Result {
            const p = next_ptr;
            next_ptr += std.mem.alignForward(usize, @max(len, 256), 256);
            live_dev += 1;
            out.* = p;
            return abi.success;
        }
        fn memFree(_: abi.DevicePtr) callconv(.c) abi.Result {
            live_dev -= 1;
            return abi.success;
        }
        fn memsetAsync(_: abi.DevicePtr, _: u8, _: usize, _: abi.Stream) callconv(.c) abi.Result {
            return abi.success;
        }
        fn hostAlloc(out: *?*anyopaque, len: usize, _: c_uint) callconv(.c) abi.Result {
            for (&host_slots) |*slot| if (slot.* == null) {
                const b = t.allocator.alignedAlloc(u8, .@"16", len) catch return abi.error_not_ready;
                slot.* = b;
                out.* = b.ptr;
                return abi.success;
            };
            return abi.error_not_ready;
        }
        fn hostFree(ptr: ?*anyopaque) callconv(.c) abi.Result {
            const addr = @intFromPtr(ptr orelse return abi.success);
            for (&host_slots) |*slot| if (slot.*) |b| if (@intFromPtr(b.ptr) == addr) {
                t.allocator.free(b);
                slot.* = null;
                return abi.success;
            };
            return abi.success;
        }
        fn copyHtoD(_: abi.DevicePtr, _: ?*const anyopaque, _: usize, _: abi.Stream) callconv(.c) abi.Result {
            return abi.success;
        }
        fn streamSync(_: abi.Stream) callconv(.c) abi.Result {
            return abi.success;
        }
        fn ctxSync() callconv(.c) abi.Result {
            return abi.success;
        }
        fn eventCreate(out: *abi.Event, _: c_uint) callconv(.c) abi.Result {
            out.* = @ptrFromInt(1);
            return abi.success;
        }
        fn eventRecord(_: abi.Event, _: abi.Stream) callconv(.c) abi.Result {
            return abi.success;
        }
        fn eventQuery(_: abi.Event) callconv(.c) abi.Result {
            return abi.success;
        }
        fn eventSync(_: abi.Event) callconv(.c) abi.Result {
            return abi.success;
        }
        fn eventDestroy(_: abi.Event) callconv(.c) abi.Result {
            return abi.success;
        }
        fn driver() cuda.Driver {
            var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
            d.api.cuMemAlloc_v2 = memAlloc;
            d.api.cuMemFree_v2 = memFree;
            d.api.cuMemsetD8Async = memsetAsync;
            d.api.cuMemHostAlloc = hostAlloc;
            d.api.cuMemFreeHost = hostFree;
            d.api.cuMemcpyHtoDAsync_v2 = copyHtoD;
            d.api.cuStreamSynchronize = streamSync;
            d.api.cuCtxSynchronize = ctxSync;
            d.api.cuEventCreate = eventCreate;
            d.api.cuEventRecord = eventRecord;
            d.api.cuEventQuery = eventQuery;
            d.api.cuEventSynchronize = eventSync;
            d.api.cuEventDestroy_v2 = eventDestroy;
            return d;
        }
    };

    const source = cuda.copy_source;
    const prev_ctx = source.current();
    const ctx: abi.Context = @ptrFromInt(0x7201);
    source.setCurrent(ctx);
    defer source.setCurrent(prev_ctx);

    var c: Config = .{
        .hidden = 512,
        .intermediate = 1024,
        .layers = 4,
        .heads = 4,
        .kv_heads = 2,
        .vocab = 1024,
        .eps = 1e-6,
        .theta = 10000.0,
        .window = 1024,
        .embed_scale = 1.0,
        .clamp = 10.0,
        .context = 2048,
    };
    // Interleaved sliding (layers 0, 2, 3) and global (layer 1): 3 sliding layers = 9 MiB/slot.
    c.global[1] = true;

    var d = Fake.driver();
    Fake.reset();
    const s: Stream = .{ .d = &d, .handle = @ptrFromInt(0x41) };
    const dev_before = cuda.memory.usage(false).device;
    const host_before = cuda.memory.usage(false).host;
    defer source.dropSpares(&d, ctx);

    const MiB: usize = 1024 * 1024;
    const rtx: l2_persist.Caps = .{ .l2_bytes = 96 * MiB, .max_persisting = 64 * MiB, .max_window = 128 * MiB };
    const spark: l2_persist.Caps = .{ .l2_bytes = 24 * MiB, .max_persisting = 18 * MiB, .max_window = 64 * MiB };

    {
        var a1 = try Arena.init(t.allocator, &d, s, c, 1024, 1);
        defer a1.deinit();
        try s.synchronize();
        const per_slide = 2 * ring_rows * c.kvWidth() * 2;
        const sp1 = a1.slidingPersistSpan();
        try t.expectEqual(a1.kv.ptr, sp1.ptr);
        try t.expectEqual(3 * per_slide, sp1.bytes);
        try t.expectEqual(@as(usize, 9 * MiB), sp1.bytes);
        // Sliding layers 0, 2, 3 sit contiguously inside [sp1.ptr, sp1.ptr + sp1.bytes).
        try t.expectEqual(sp1.ptr + 0 * per_slide, a1.caches[0].kc);
        try t.expectEqual(sp1.ptr + 1 * per_slide, a1.caches[2].kc);
        try t.expectEqual(sp1.ptr + 2 * per_slide, a1.caches[3].kc);
        // Global layer 1 sits immediately after the sliding slab and exposes valid page table + vOff.
        try t.expectEqual(sp1.ptr + sp1.bytes, a1.caches[1].kc);
        try t.expect(a1.caches[1].pg != null);
        try t.expectEqual(a1.per_slot * page_tokens * c.kvWidth(), a1.vOff());

        const rtx1 = l2_persist.computePlan(rtx, sp1.ptr, sp1.bytes) orelse return error.TestUnexpectedResult;
        const spk1 = l2_persist.computePlan(spark, sp1.ptr, sp1.bytes) orelse return error.TestUnexpectedResult;
        try t.expectEqual(@as(f32, 1.0), rtx1.hit_ratio);
        try t.expectEqual(@as(f32, 1.0), spk1.hit_ratio);
    }

    {
        var a2 = try Arena.init(t.allocator, &d, s, c, 1024, 2);
        defer a2.deinit();
        try s.synchronize();
        const sp2 = a2.slidingPersistSpan();
        try t.expectEqual(@as(usize, 18 * MiB), sp2.bytes);
        try t.expectEqual(sp2.ptr + sp2.bytes, a2.caches[1].kc);
        try t.expectEqual(a2.caches[0].kc + ring_rows * c.kvWidth() * 2, a2.slotCache(0, 1).kc);
        try t.expectEqual(a2.caches[0].kc + ring_rows * c.kvWidth() * 2, a2.span(0, 1).k);

        const rtx2 = l2_persist.computePlan(rtx, sp2.ptr, sp2.bytes) orelse return error.TestUnexpectedResult;
        try t.expectEqual(@as(f32, 1.0), rtx2.hit_ratio);
        try t.expectEqual(l2_persist.Outcome.skipped_oversized_for_small_l2, l2_persist.classify(spark, sp2.ptr, sp2.bytes).outcome);
    }

    source.dropSpares(&d, ctx);
    for (Fake.host_slots) |sl| try t.expect(sl == null);
    try t.expectEqual(@as(usize, 0), Fake.live_dev);
    try t.expectEqual(dev_before, cuda.memory.usage(false).device);
    try t.expectEqual(host_before, cuda.memory.usage(false).host);
}
