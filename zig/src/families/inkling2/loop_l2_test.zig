//! Host tests for Inkling 2 Mini's contiguous conv-state L2 persistence span across addSlots, reset, and dropSlots.
const std = @import("std");
const cuda = @import("cuda");
const config = @import("config.zig");
const config_test = @import("config_test.zig");
const plan_ = @import("plan.zig");
const loop = @import("loop.zig");
const weights_ = @import("loop_weights.zig");
const engine = @import("loop_engine.zig");

const Model = engine.Model;
const l2_persist = cuda.memory_receipt.l2_persist;
const abi = cuda.abi;
const t = std.testing;

const FakeDriver = struct {
    var next_dev_ptr: u64 = 0x2000_0000;
    var live_dev_allocs: usize = 0;
    var last_zero_ptr: u64 = 0;
    var last_zero_bytes: usize = 0;
    var copy_d2d_calls: usize = 0;
    var host_slots: [16]?[]align(16) u8 = @splat(null);

    fn reset() void {
        next_dev_ptr = 0x2000_0000;
        live_dev_allocs = 0;
        last_zero_ptr = 0;
        last_zero_bytes = 0;
        copy_d2d_calls = 0;
        host_slots = @splat(null);
    }

    fn memAlloc(out: *abi.DevicePtr, len: usize) callconv(.c) abi.Result {
        const p = next_dev_ptr;
        next_dev_ptr += std.mem.alignForward(usize, @max(len, 256), 256);
        live_dev_allocs += 1;
        out.* = p;
        return abi.success;
    }

    fn memFree(_: abi.DevicePtr) callconv(.c) abi.Result {
        live_dev_allocs -= 1;
        return abi.success;
    }

    fn memsetAsync(dst: abi.DevicePtr, _: u8, len: usize, _: abi.Stream) callconv(.c) abi.Result {
        last_zero_ptr = dst;
        last_zero_bytes = len;
        return abi.success;
    }

    fn copyDtoD(_: abi.DevicePtr, _: abi.DevicePtr, _: usize, _: abi.Stream) callconv(.c) abi.Result {
        copy_d2d_calls += 1;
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
        d.api.cuMemcpyDtoDAsync_v2 = copyDtoD;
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

test "inkling2 convPersistSpan tracks contiguous 48-visit conv slab across addSlots, slot switch, reset, dropSlots" {
    const source = cuda.copy_source;
    const prev_ctx = source.current();
    const ctx: abi.Context = @ptrFromInt(0x7101);
    source.setCurrent(ctx);
    defer source.setCurrent(prev_ctx);

    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var why: config.Why = .{};
    const c = try config.parse(arena.allocator(), config_test.mini, &why);
    var precisions: [24]plan_.Precision = @splat(.nvfp4);
    const p = try plan_.build(&c.text, &precisions);
    const layout = try loop.CacheLayout.init(&c.text, &p, 4096);

    var d = FakeDriver.driver();
    FakeDriver.reset();
    const s: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(0x31) };
    const w: weights_.Weights = .{ .gpa = t.allocator, .c = c, .p = p };

    const dev_before = cuda.memory.usage(false).device;
    const host_before = cuda.memory.usage(false).host;
    defer source.dropSpares(&d, ctx);

    var m: Model = .{ .gpa = t.allocator, .d = &d, .w = &w, .context = 4096, .layout = layout };
    defer m.deinit();
    try t.expectEqual(l2_persist.Span{}, m.convPersistSpan());

    try m.addSlots(s, 1);
    const conv0: usize = @intCast(layout.at(0).conv_offset);
    const expected_bytes: usize = @intCast(layout.bytes - layout.at(0).conv_offset);
    try t.expect(expected_bytes > 0);
    const sp0 = m.convPersistSpan();
    try t.expectEqual(m.caches.ptr + conv0, sp0.ptr);
    try t.expectEqual(expected_bytes, sp0.bytes);
    try t.expectEqual(sp0.ptr, FakeDriver.last_zero_ptr);
    try t.expectEqual(sp0.bytes, FakeDriver.last_zero_bytes);

    // Fits comfortably in both RTX PRO 6000 (sm_120 96 MiB) and DGX Spark GB10 (sm_121 24 MiB) L2 budgets.
    const MiB: usize = 1024 * 1024;
    const rtx: l2_persist.Caps = .{ .l2_bytes = 96 * MiB, .max_persisting = 64 * MiB, .max_window = 128 * MiB };
    const spark: l2_persist.Caps = .{ .l2_bytes = 24 * MiB, .max_persisting = 18 * MiB, .max_window = 64 * MiB };
    const p_rtx = l2_persist.computePlan(rtx, sp0.ptr, sp0.bytes) orelse return error.TestUnexpectedResult;
    const p_spark = l2_persist.computePlan(spark, sp0.ptr, sp0.bytes) orelse return error.TestUnexpectedResult;
    try t.expectEqual(@as(f32, 1.0), p_rtx.hit_ratio);
    try t.expectEqual(@as(f32, 1.0), p_spark.hit_ratio);
    try t.expectEqual(sp0.bytes, p_spark.persist_bytes);

    // Growing to 2 slots relocates caches and shifts convPersistSpan cleanly per active slot.
    try m.addSlots(s, 2);
    try t.expectEqual(@as(usize, 1), FakeDriver.copy_d2d_calls);
    const sp_slot0 = m.convPersistSpan();
    try t.expectEqual(m.caches.ptr + conv0, sp_slot0.ptr);
    try t.expectEqual(expected_bytes, sp_slot0.bytes);
    m.slot = 1;
    const sp_slot1 = m.convPersistSpan();
    try t.expectEqual(sp_slot0.ptr + m.stride(), sp_slot1.ptr);
    try t.expectEqual(expected_bytes, sp_slot1.bytes);

    FakeDriver.last_zero_ptr = 0;
    FakeDriver.last_zero_bytes = 0;
    try m.reset(s);
    try t.expectEqual(sp_slot1.ptr, FakeDriver.last_zero_ptr);
    try t.expectEqual(sp_slot1.bytes, FakeDriver.last_zero_bytes);

    try m.dropSlots(s);
    try t.expectEqual(l2_persist.Span{}, m.convPersistSpan());
    source.dropSpares(&d, ctx);
    for (FakeDriver.host_slots) |sl| try t.expect(sl == null);
    try t.expectEqual(@as(usize, 0), FakeDriver.live_dev_allocs);
    try t.expectEqual(dev_before, cuda.memory.usage(false).device);
    try t.expectEqual(host_before, cuda.memory.usage(false).host);
}
