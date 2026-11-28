// The open hand-over, driven (owner F4): the pool hand-over re-opens the released context, a

// failed map put recycles the live context, and the device-usage comparison strands nothing.

// The cell drives the REAL openStream/release (the ask-8 guard's order executed, not scanned):

// the staged-mark write order shows in what open() writes before the maps live and in what the

// failing open returns to the pool.

const std = @import("std");
const cuda = @import("cuda");
const openz = @import("cuda_lilicorr_open.zig");
const lc = @import("cuda_lilicorr.zig");
const lanes = @import("lanes");
const Stream = lanes.Stream;

// -- device-byte comparison: every device byte acquired returned, each address exactly once --

const Rec = struct {
    var next_addr: u64 = 0x7b000000;
    var alloc_calls: usize = 0;
    var free_calls: usize = 0;

    fn reset() void {
        next_addr = 0x7b000000;
        alloc_calls = 0;
        free_calls = 0;
    }
};

const Fakes = struct {
    fn memAlloc(p: *cuda.abi.DevicePtr, _: usize) callconv(.c) cuda.abi.Result {
        Rec.next_addr += 0x40000;
        p.* = Rec.next_addr;
        Rec.alloc_calls += 1;
        return cuda.abi.success;
    }

    fn memFree(_: cuda.abi.DevicePtr) callconv(.c) cuda.abi.Result {
        Rec.free_calls += 1;
        return cuda.abi.success;
    }

    fn sync(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return cuda.abi.success;
    }

    fn memset(_: cuda.abi.DevicePtr, _: u8, _: usize) callconv(.c) cuda.abi.Result {
        return cuda.abi.success;
    }
};

fn armDriver(drv: *cuda.Driver) void {
    drv.* = undefined;
    drv.api.cuMemAlloc_v2 = Fakes.memAlloc;
    drv.api.cuMemFree_v2 = Fakes.memFree;
    drv.api.cuStreamSynchronize = Fakes.sync;
    drv.api.cuMemsetD8_v2 = Fakes.memset; // the reset rig's ring fill: no stream, the sync face
}

test "the pool hand-over re-opens the released context and a failed put returns the context (owner F4)" {
    const a = std.testing.allocator;
    var drv: cuda.Driver = undefined;
    armDriver(&drv);
    var ctx_dev: cuda.Context = .{ .d = &drv, .device = 0, .handle = null };
    var e_dummy: lc.E = undefined;
    e_dummy.ctx = &ctx_dev;
    const base = cuda.memory.usage(false); // the comparison anchor: acquired minus released = 0

    // scope A (the hand-over crest): open → release → re-open re-uses the same context
    {
        const d = try a.create(lc.Draft); // the REAL handover shape: create() = undefined fields
        defer a.destroy(d);
        d.ready = false; // real open()'s three staged-mark writes, in write order
        d.ds = .{};
        d.open_stage = .none; // the staged mark: written before any teardown reads it
        d.c = .{
            .hidden = 128,
            .intermediate = 128,
            .layers = 1,
            .vocab = 16,
            .heads = 2,
            .kv_heads = 1,
            .head_dim = 32,
            .block = 4,
            .mask = 0,
            .window = 4096,
            .group = 8,
            .rank = 4,
            .topk = 2,
            .eps = 1e-5,
            .theta = 10000,
            .taps = .{ 1, 2, 3, 4, 5, 6, 7, 8 },
            .n_taps = 4,
        };
        // the reset rig initializes the two maps exactly as real init() writes them (streams, then pool)
        d.streams = .empty;
        d.pool = .empty;
        d.gpa = a;
        d.e = &e_dummy;
        const s = try a.create(Stream); // a bare stream: a map key, never dereferenced
        defer a.destroy(s);
        s.* = undefined;

        try openz.openStream(d, s); // the REAL open: create → reset → put
        const created = d.streams.get(s).?;
        try std.testing.expectEqual(@as(usize, 0), d.pool.items.len);
        openz.release(d, s); // the hand-over crest: the live context parks in the idle pool
        try std.testing.expectEqual(@as(usize, 1), d.pool.items.len);
        Rec.reset();
        try openz.openStream(d, s); // the REAL hand-over: pool.pop returns it, no fresh create
        try std.testing.expect(d.streams.get(s) == created); // the same context, not a second one
        try std.testing.expectEqual(@as(usize, 0), Rec.alloc_calls); // the hand-over allocates no device byte

        // the failed-put arm: its own fresh draft (a fresh stream map); the put refuses and the ask-8

        // guard recycles the live context — parked back when the guard's own pool append can still

        // run, dropped whole (nothing stranded) when that append races the same exhausted gpa.

        // This cell pins the PARK arm strictly: the guard's retry capacity sits pre-reserved on

        // the plain allocator before the failing gpa takes over, so the refusal ordinal (the map

        // put's single buffer) cannot re-fire on the guard's own append — std's FailingAllocator

        // advances its index on SUCCESS only, so a bare fail_index re-fails the append and only

        // ever shows the drop arm (this seat's earlier cell graded exactly that drop shape).
        {
            const d2 = try a.create(lc.Draft);
            defer a.destroy(d2);
            d2.ready = false;
            d2.ds = .{};
            d2.open_stage = .none;
            d2.c = d.c;
            d2.streams = .empty;
            d2.pool = .empty;
            try d2.pool.ensureTotalCapacity(a, 1); // the guard's append lands in reserved space
            var fa = std.testing.FailingAllocator.init(a, .{ .fail_index = 1 }); // the put refuses
            d2.gpa = fa.allocator();
            d2.e = &e_dummy;
            const s2 = try a.create(Stream);
            defer a.destroy(s2);
            s2.* = undefined;
            Rec.reset();
            const r2 = openz.openStream(d2, s2);
            try std.testing.expect(std.meta.isError(r2)); // the put refused: no silent open
            try std.testing.expectEqual(@as(usize, 0), d2.streams.count());
            try std.testing.expectEqual(@as(usize, 1), d2.pool.items.len); // the park arm, strictly
            try std.testing.expectEqual(@as(usize, 0), Rec.free_calls); // nothing freed behind the guard
            try std.testing.expectEqual(@as(usize, 1), Rec.alloc_calls); // the fresh create went through
            while (d2.pool.pop()) |pooled| openz.drop(d2, pooled); // the parked arm's context too
            d2.pool.deinit(a);
            d2.streams.deinit(a);
        }

        openz.release(d, s);
        Rec.reset();
        while (d.pool.pop()) |pooled| openz.drop(d, pooled); // teardown drops every pooled context once
        d.pool.deinit(a);
        d.streams.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), Rec.free_calls); // that ring freed exactly once
        try std.testing.expectEqual(base.device, cuda.memory.usage(false).device); // no strand, no double
    }
}
