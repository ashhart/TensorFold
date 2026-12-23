const std = @import("std");
const hip = @import("hip");
const pages = @import("kv_pages.zig");
const cache = @import("cache.zig");
const abi = hip.abi;
const vmm = hip.vmm;
const none = std.math.maxInt(u32);

pub const Event = struct { kind: u8, at: u64 = 0, bytes: usize = 0 };

pub const Calls = struct {
    mapped: std.AutoHashMapUnmanaged(u64, usize) = .empty,
    next: usize = 1 << 32,
    unmap_fails: bool = false,
    access_fails: bool = false,
    free_fails: bool = false,
    clear_fails: bool = false,
    address_fails: bool = false,
    release_fails: bool = false,
    address_frees: usize = 0,
    unmaps: usize = 0,
    unmap_fail_at: usize = 0,
    sync_fail_at: usize = 0,
    syncs: usize = 0,
    fail_after_free: bool = false,
    allocs: usize = 0,
    malloc_fails: bool = false,
    stream_fails: bool = false,
    fail_replenish: bool = false,
    fail_spare_sync: bool = false,
    frees: usize = 0,
    device: c_int = 0,
    active_streams: u8 = 0,
    trace: [4096]Event = undefined,
    used: usize = 0,

    fn log(kind: u8, at: u64, bytes: usize) void {
        calls.trace[calls.used] = .{ .kind = kind, .at = at, .bytes = bytes };
        calls.used += 1;
    }

    fn reserve(out: *abi.DevicePtr, bytes: usize, alignment: usize, hint: ?*anyopaque, flags: c_ulonglong) callconv(.c) abi.Result {
        if (bytes % 64 != 0 or alignment != 64 or hint != null or flags != 0) return 1;
        out.* = @ptrFromInt(calls.next);
        calls.next += bytes;
        return 0;
    }
    fn addressFree(_: abi.DevicePtr, _: usize) callconv(.c) abi.Result {
        if (calls.address_fails) return 1;
        calls.address_frees += 1;
        return 0;
    }
    fn create(out: *vmm.Handle, bytes: usize, prop: *const vmm.Prop, flags: c_ulonglong) callconv(.c) abi.Result {
        if (bytes != 64 or prop.kind != 1 or prop.where != 1 or prop.id != calls.device or flags != 0) return 1;
        out.* = @ptrFromInt(calls.next);
        calls.next += 64;
        return 0;
    }
    fn release(_: vmm.Handle) callconv(.c) abi.Result {
        return if (calls.release_fails) 1 else 0;
    }
    fn map(at: abi.DevicePtr, bytes: usize, offset: usize, h: vmm.Handle, flags: c_ulonglong) callconv(.c) abi.Result {
        log('M', @intFromPtr(at), bytes);
        if (calls.active_streams != 0 or bytes != 64 or @intFromPtr(at) % 64 != 0 or offset != 0 or flags != 0 or h == null) return 1;
        if (calls.mapped.contains(@intFromPtr(at))) return 1;
        calls.mapped.put(std.testing.allocator, @intFromPtr(at), @intFromPtr(h)) catch return 1;
        return 0;
    }
    fn unmap(at: abi.DevicePtr, bytes: usize) callconv(.c) abi.Result {
        log('U', @intFromPtr(at), bytes);
        if (calls.active_streams != 0 or bytes != 64) return 1;
        calls.unmaps += 1;
        if (calls.unmap_fails or calls.unmaps == calls.unmap_fail_at) return 1;
        _ = calls.mapped.remove(@intFromPtr(at));
        return 0;
    }
    fn access(at: abi.DevicePtr, bytes: usize, desc: *const vmm.Access, n: usize) callconv(.c) abi.Result {
        log('A', @intFromPtr(at), bytes);
        if (bytes != 64 or n != 1 or desc.where != 1 or desc.id != calls.device or desc.flags != 3) return 1;
        if (!calls.mapped.contains(@intFromPtr(at))) return 1;
        return if (calls.access_fails) 1 else 0;
    }
    fn granularity(out: *usize, _: *const vmm.Prop, _: c_int) callconv(.c) abi.Result {
        out.* = 64;
        return 0;
    }
    fn malloc(out: *abi.DevicePtr, bytes: usize) callconv(.c) abi.Result {
        if (calls.malloc_fails) return 1;
        out.* = @ptrFromInt(calls.next);
        calls.next += bytes;
        calls.allocs += 1;
        return 0;
    }
    fn free(_: abi.DevicePtr) callconv(.c) abi.Result {
        log('F', 0, 0);
        if (calls.free_fails) return 1;
        calls.frees += 1;
        if (calls.fail_replenish) calls.malloc_fails = true;
        if (calls.fail_spare_sync) calls.stream_fails = true;
        if (calls.fail_after_free) {
            calls.sync_fail_at = calls.syncs + 1;
            calls.fail_after_free = false;
        }
        return 0;
    }
    fn fill(_: abi.DevicePtr, _: c_int, _: usize) callconv(.c) abi.Result {
        return 0;
    }
    fn clear(at: abi.DevicePtr, value: c_int, words: usize, stream: abi.Stream) callconv(.c) abi.Result {
        log('C', @intFromPtr(at), words * 4);
        if (value != 0 or words != 16 or stream != null) return 1;
        return if (calls.clear_fails) 1 else 0;
    }
    fn streamSync(_: abi.Stream) callconv(.c) abi.Result {
        return if (calls.stream_fails) 1 else 0;
    }
    fn sync() callconv(.c) abi.Result {
        log('S', 0, 0);
        calls.syncs += 1;
        if (calls.syncs == calls.sync_fail_at) return 1;
        calls.active_streams = 0;
        return 0;
    }
    pub fn runtime() hip.Runtime {
        var r: hip.Runtime = undefined;
        r.api.hipMalloc = malloc;
        r.api.hipFree = free;
        r.api.hipMemsetD32 = fill;
        r.api.hipMemsetD32Async = clear;
        r.api.hipStreamSynchronize = streamSync;
        r.api.hipDeviceSynchronize = sync;
        return r;
    }
    pub fn virtual() vmm.Vmm {
        return .{ .device = calls.device, .page = 64, .api = .{
            .hipMemAddressReserve = reserve,
            .hipMemAddressFree = addressFree,
            .hipMemCreate = create,
            .hipMemRelease = release,
            .hipMemMap = map,
            .hipMemUnmap = unmap,
            .hipMemSetAccess = access,
            .hipMemGetAllocationGranularity = granularity,
        } };
    }
};
pub var calls: Calls = .{};

pub fn layout() cache.Layout {
    return .{ .sparse = 1, .linear = 0, .act = 2, .cap = 256, .kv_bytes = 1024, .raw_bytes = 1024, .pooled_bytes = 260, .conv_bytes = 0, .state_bytes = 0, .tail_rows = 2, .tail_bytes = 16, .kv_heads = 2, .head_dim = 1, .index_dim = 2, .ratio = 4 };
}
pub fn start() void {
    calls = .{};
}
pub fn finish() void {
    calls.mapped.deinit(std.testing.allocator);
}
pub fn resetFaults() void {
    calls.unmap_fails = false;
    calls.access_fails = false;
    calls.free_fails = false;
    calls.sync_fail_at = 0;
    calls.fail_after_free = false;
    calls.clear_fails = false;
    calls.address_fails = false;
    calls.release_fails = false;
    calls.unmap_fail_at = 0;
    calls.malloc_fails = false;
    calls.stream_fails = false;
    calls.fail_replenish = false;
    calls.fail_spare_sync = false;
}
fn ownership(slot: *pages.Slot) !void {
    var n: usize = 0;
    for (slot.ids, 0..) |id, p| if (id != none) {
        n += 1;
        try std.testing.expectEqual(@as(?usize, @intFromPtr(slot.shared.handles[id])), calls.mapped.get(slot.base + p * 64));
    };
    try std.testing.expectEqual(n, calls.mapped.count());
}

test "HIP KV retirement: real unmap failure retains mapping, page lease and address" {
    start();
    defer finish();
    var r = Calls.runtime();
    const shared = try pages.Shared.initDevice(std.testing.allocator, &r, Calls.virtual(), 128);
    defer shared.deinit();
    const slot = try pages.Slot.init(shared, layout());
    defer {
        resetFaults();
        slot.release();
        slot.deinit();
    }
    try slot.admit(256, 16);
    const available = shared.pool.available();
    calls.unmap_fails = true;
    slot.release();
    try std.testing.expectEqual(available, shared.pool.available());
    try ownership(slot);
    try std.testing.expectError(error.KvRetirement, slot.cover(100));
}

test "HIP KV retirement: failed real access rollback keeps the mapped page in its ledger" {
    start();
    defer finish();
    var r = Calls.runtime();
    const shared = try pages.Shared.initDevice(std.testing.allocator, &r, Calls.virtual(), 128);
    defer shared.deinit();
    const slot = try pages.Slot.init(shared, layout());
    defer {
        resetFaults();
        slot.release();
        slot.deinit();
    }
    try slot.admit(256, 16);
    calls.access_fails = true;
    calls.unmap_fails = true;
    slot.cover(100) catch {};
    try ownership(slot);
    try std.testing.expectError(error.KvRetirement, slot.cover(100));
}

test "HIP KV retirement: real HIP free failure leaves flush pending and the spare owned" {
    start();
    defer finish();
    var r = Calls.runtime();
    const shared = try pages.Shared.initDevice(std.testing.allocator, &r, Calls.virtual(), 128);
    defer shared.deinit();
    const slot = try pages.Slot.init(shared, layout());
    defer {
        resetFaults();
        slot.release();
        slot.deinit();
    }
    try slot.admit(256, 16);
    const available = shared.pool.available();
    const bytes = hip.usage(false).device;
    const allocs = calls.allocs;
    calls.free_fails = true;
    slot.release();
    try std.testing.expect(shared.pending);
    try std.testing.expect(shared.spare != null);
    try std.testing.expectEqual(available, shared.pool.available());
    try std.testing.expectEqual(bytes, hip.usage(false).device);
    try std.testing.expectEqual(allocs, calls.allocs);
    resetFaults();
    slot.release();
    try std.testing.expect(!shared.pending);
}

test "HIP KV retirement: real device sync failure cannot be hidden by allocating a spare" {
    for ([_]bool{ false, true }) |after_free| {
        start();
        defer finish();
        var r = Calls.runtime();
        const shared = try pages.Shared.initDevice(std.testing.allocator, &r, Calls.virtual(), 128);
        defer shared.deinit();
        const slot = try pages.Slot.init(shared, layout());
        defer {
            resetFaults();
            slot.release();
            slot.deinit();
        }
        try slot.admit(256, 16);
        if (after_free) calls.fail_after_free = true else calls.sync_fail_at = calls.syncs + 1;
        slot.release();
        try std.testing.expect(shared.pending);
        resetFaults();
        slot.release();
        try std.testing.expect(!shared.pending);
    }
}

test "HIP KV retirement: partial unmap keeps the remaining ledger and full lease" {
    start();
    defer finish();
    var r = Calls.runtime();
    const shared = try pages.Shared.initDevice(std.testing.allocator, &r, Calls.virtual(), 128);
    defer shared.deinit();
    const slot = try pages.Slot.init(shared, layout());
    defer {
        resetFaults();
        slot.release();
        slot.deinit();
    }
    try slot.admit(256, 100);
    const available = shared.pool.available();
    const mapped = calls.mapped.count();
    calls.unmap_fail_at = calls.unmaps + 2;
    slot.release();
    try std.testing.expectEqual(mapped - 1, calls.mapped.count());
    try std.testing.expectEqual(available, shared.pool.available());
    try ownership(slot);
    try std.testing.expectError(error.KvRetirement, slot.admit(256, 16));
}

test "HIP KV retirement: clear rollback failure retains the actual mapping" {
    start();
    defer finish();
    var r = Calls.runtime();
    const shared = try pages.Shared.initDevice(std.testing.allocator, &r, Calls.virtual(), 128);
    defer shared.deinit();
    const slot = try pages.Slot.init(shared, layout());
    defer {
        resetFaults();
        slot.release();
        slot.deinit();
    }
    try slot.admit(256, 16);
    calls.clear_fails = true;
    calls.unmap_fails = true;
    try std.testing.expectError(error.HipFailed, slot.cover(100));
    try ownership(slot);
    try std.testing.expectError(error.KvRetirement, slot.cover(100));
}

test "HIP KV retirement: failed slot teardown remains owned by the failed pool" {
    for ([_]bool{ false, true }) |address| {
        start();
        defer finish();
        var r = Calls.runtime();
        const shared = try pages.Shared.initDevice(std.testing.allocator, &r, Calls.virtual(), 128);
        defer {
            resetFaults();
            shared.deinit();
        }
        const slot = try pages.Slot.init(shared, layout());
        try slot.admit(256, 16);
        const available = shared.pool.available();
        if (address) calls.address_fails = true else calls.unmap_fails = true;
        slot.deinit();
        try std.testing.expect(shared.quarantined == slot and shared.failed);
        try std.testing.expectEqual(@as(usize, 1), shared.slots);
        try std.testing.expectEqual(@as(usize, 0), calls.address_frees);
        try std.testing.expect(shared.pool.available() < shared.pool.total());
        if (!address) {
            try std.testing.expectEqual(available, shared.pool.available());
            try ownership(slot);
        }
        try std.testing.expectError(error.KvRetirement, pages.Slot.init(shared, layout()));
    }
}

test "HIP KV retirement: checked physical release retains failed handles and byte accounting" {
    start();
    defer finish();
    const v = Calls.virtual();
    const before = hip.usage(false).device;
    var handles: [2]vmm.Handle = undefined;
    try v.create(&handles);
    defer {
        resetFaults();
        v.release(&handles) catch unreachable;
    }
    calls.release_fails = true;
    try std.testing.expectError(error.HipFailed, v.release(&handles));
    try std.testing.expect(handles[0] != null and handles[1] != null);
    try std.testing.expectEqual(before + 128, hip.usage(false).device);
}

test "HIP KV retirement: another slot cannot place new unmaps behind an incomplete free" {
    start();
    defer finish();
    var r = Calls.runtime();
    const shared = try pages.Shared.initDevice(std.testing.allocator, &r, Calls.virtual(), 128);
    defer shared.deinit();
    const first = try pages.Slot.init(shared, layout());
    defer {
        resetFaults();
        first.release();
        first.deinit();
    }
    const second = try pages.Slot.init(shared, layout());
    defer {
        resetFaults();
        second.release();
        second.deinit();
    }
    try first.admit(256, 16);
    try second.admit(256, 16);
    const frees = calls.frees;
    calls.fail_after_free = true;
    first.release();
    try std.testing.expect(shared.pending and shared.flush_freed);
    try std.testing.expectEqual(frees + 1, calls.frees);
    resetFaults();
    second.release();
    try std.testing.expect(!shared.pending);
    try std.testing.expectEqual(frees + 2, calls.frees);
}

test "HIP KV retirement: replacement allocation or completion failure keeps pages leased" {
    for ([_]bool{ false, true }) |sync| {
        start();
        defer finish();
        var r = Calls.runtime();
        const shared = try pages.Shared.initDevice(std.testing.allocator, &r, Calls.virtual(), 128);
        defer shared.deinit();
        const slot = try pages.Slot.init(shared, layout());
        defer {
            resetFaults();
            slot.release();
            slot.deinit();
        }
        try slot.admit(256, 16);
        const available = shared.pool.available();
        if (sync) calls.fail_spare_sync = true else calls.fail_replenish = true;
        slot.release();
        try std.testing.expect(shared.pending);
        try std.testing.expectEqual(available, shared.pool.available());
        try std.testing.expectEqual(sync, shared.spare != null);
        resetFaults();
        slot.release();
        try std.testing.expect(!shared.pending);
    }
}

test "HIP KV retirement: pre-map and post-map quiesce failures quarantine pool with exact ownership" {
    for ([_]usize{ 1, 2 }) |offset| {
        start();
        defer finish();
        var r = Calls.runtime();
        const shared = try pages.Shared.initDevice(std.testing.allocator, &r, Calls.virtual(), 128);
        defer shared.deinit();
        const slot = try pages.Slot.init(shared, layout());
        defer {
            resetFaults();
            slot.release();
            slot.deinit();
        }
        try slot.admit(256, 16);
        const before = calls.mapped.count();
        calls.sync_fail_at = calls.syncs + offset;
        try std.testing.expectError(error.HipFailed, slot.cover(100));
        try std.testing.expect(shared.failed and shared.pending);
        try std.testing.expectEqual(before, calls.mapped.count());
        try ownership(slot);
        try std.testing.expectError(error.KvRetirement, slot.cover(100));
    }
}
