const std = @import("std");
const cuda = @import("cuda");
const memory = cuda.memory;
const Driver = cuda.Driver;
const abi = cuda.abi;
const Kernels = cuda.tfq6.Kernels;
const t = std.testing;

const Fake = struct {
    var next: u64 = 0x10000;
    var live: usize = 0;
    var busy: bool = false;
    var refuse_sync: bool = false;
    var syncs: usize = 0;
    var early_frees: usize = 0;
    var protected: [5]u64 = @splat(0);

    fn alloc(_: *anyopaque, _: usize) ?u64 {
        next += 0x1000;
        live += 1;
        return next;
    }

    fn free(_: *anyopaque, ptr: u64) bool {
        if (busy) for (protected) |old| {
            if (old == ptr) early_frees += 1;
        };
        live -= 1;
        return true;
    }

    fn sync() callconv(.c) abi.Result {
        syncs += 1;
        if (refuse_sync) return abi.error_not_ready;
        busy = false;
        return abi.success;
    }

    fn reset() void {
        next = 0x10000;
        live = 0;
        busy = false;
        refuse_sync = false;
        syncs = 0;
        early_frees = 0;
        protected = @splat(0);
    }

    fn protect(k: *const Kernels) void {
        const buffers = [_]?memory.DeviceBuffer{ k.x_i8, k.x_sc, k.partials, k.moe_act, k.moe_batch };
        for (buffers, &protected) |buffer, *ptr| ptr.* = if (buffer) |b| b.ptr else 0;
        busy = true;
    }
};

fn empty(d: *const Driver) Kernels {
    var k: Kernels = undefined;
    k.d = d;
    k.x_i8 = null;
    k.x_sc = null;
    k.partials = null;
    k.moe_act = null;
    k.moe_batch = null;
    k.x_i8_elems = 0;
    k.x_sc_floats = 0;
    k.partials_floats = 0;
    k.moe_act_floats = 0;
    k.moe_batch_slots = 0;
    return k;
}

fn release(k: *Kernels) void {
    Fake.busy = false;
    for ([_]*?memory.DeviceBuffer{ &k.x_i8, &k.x_sc, &k.partials, &k.moe_act, &k.moe_batch }) |slot| {
        if (slot.*) |*buffer| buffer.free();
        slot.* = null;
    }
}

fn grow(k: *Kernels, kind: usize, count: usize) !void {
    switch (kind) {
        0 => try k.reserve(count, 0),
        1 => try k.reserve(0, count),
        2 => try k.reserveMoeBatch(count),
        3 => try k.reserveMoe(count),
        else => unreachable,
    }
}

test "CUDA TFQ v6: scratch growth waits before returning old arena buffers" {
    const previous = memory.currentHook();
    var token: u8 = 0;
    memory.setHook(.{ .ctx = &token, .alloc = Fake.alloc, .free = Fake.free });
    defer memory.setHook(previous);
    for (0..4) |kind| {
        Fake.reset();
        var d: Driver = undefined;
        d.api.cuCtxSynchronize = Fake.sync;
        var k = empty(&d);
        defer release(&k);
        try grow(&k, kind, 128);
        try t.expectEqual(@as(usize, 0), Fake.syncs);
        Fake.protect(&k);
        try grow(&k, kind, 256);
        try t.expectEqual(@as(usize, 0), Fake.early_frees);
        try t.expectEqual(@as(usize, 1), Fake.syncs);
        try grow(&k, kind, 128);
        try t.expectEqual(@as(usize, 1), Fake.syncs);
        release(&k);
        try t.expectEqual(@as(usize, 0), Fake.live);
    }
}

test "CUDA TFQ v6: failed scratch-growth wait retains old ownership and refunds replacements" {
    const previous = memory.currentHook();
    var token: u8 = 0;
    memory.setHook(.{ .ctx = &token, .alloc = Fake.alloc, .free = Fake.free });
    defer memory.setHook(previous);
    for (0..4) |kind| {
        Fake.reset();
        var d: Driver = undefined;
        d.api.cuCtxSynchronize = Fake.sync;
        var k = empty(&d);
        defer release(&k);
        try grow(&k, kind, 128);
        Fake.protect(&k);
        const old = Fake.protected;
        const live = Fake.live;
        const usage = memory.usage(false).device;
        Fake.refuse_sync = true;
        try t.expectError(error.NotReady, grow(&k, kind, 256));
        try t.expectEqual(@as(usize, 0), Fake.early_frees);
        try t.expectEqual(live, Fake.live);
        try t.expectEqual(usage, memory.usage(false).device);
        Fake.protect(&k);
        try t.expectEqualSlices(u64, &old, &Fake.protected);
        Fake.refuse_sync = false;
        try grow(&k, kind, 256);
    }
}
