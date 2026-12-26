//! TF_DSV41_EXL3_EXACT's K-contiguous copies of dense trellises: core's repack kernel into slabs, once at load.
const std = @import("std");
const mtl = @import("metal");
const x3 = @import("exl3_proj").exl3_projection;
const nax = @import("exl3_proj").exl3_nax;

pub const Matrix = x3.Matrix;

/// A slab of copies holds at most this much, well under the device's buffer limit (the head alone is 0.6 GiB).
pub const slab_cap: usize = 1 << 30;

/// Where a matrix's K-contiguous copy lies.
pub const Entry = struct { buf: mtl.Buffer, off: usize };

/// Where a copy goes: its slab and its offset there.
pub const Slot = struct { slab: u32, off: usize };

/// First fit in order at 256-byte offsets; a copy past `cap` takes a slab alone. Returns the slab count.
pub fn plan(sizes: []const usize, cap: usize, slots: []Slot, slab_bytes: []usize) u32 {
    var slab: u32 = 0;
    var used: usize = 0;
    for (sizes, slots) |bytes, *s| {
        var off = std.mem.alignForward(usize, used, 256);
        if (used > 0 and off + bytes > cap) {
            slab_bytes[slab] = used;
            slab += 1;
            off = 0;
        }
        s.* = .{ .slab = slab, .off = off };
        used = off + bytes;
    }
    if (sizes.len == 0) return 0;
    slab_bytes[slab] = used;
    return slab + 1;
}

/// A matrix is known by where its trellis lies on the GPU.
pub fn key(m: Matrix) u64 {
    return m.trellis.buffer.gpuAddress() + m.trellis.offset;
}

/// Core's repack kernel and the copies load made with it.
pub const Copies = struct {
    pipes: nax.Pipelines,
    a: ?std.mem.Allocator = null,
    /// a matrix's trellis address to its copy; written by `repack` at load, read-only after
    table: std.AutoHashMapUnmanaged(u64, Entry) = .empty,
    /// the slabs, and every other buffer load made for the lane (its column norms)
    slabs: std.ArrayList(mtl.Buffer) = .empty,
    /// bytes of the copies
    bytes: u64 = 0,
    /// the first slab that joined no residency set at load (the drafter's pass adds these to its own set)
    unheld_first: ?usize = null,

    pub fn load(device: mtl.Device) !Copies {
        return .{ .pipes = try nax.Pipelines.load(device) };
    }

    pub fn deinit(l: *Copies) void {
        if (l.a) |a| {
            for (l.slabs.items) |b| b.deinit();
            l.slabs.deinit(a);
            l.table.deinit(a);
        }
        l.pipes.deinit();
    }

    /// Frees every copy and forgets every matrix: for a caller whose trellises are freed and made again.
    pub fn clear(l: *Copies) void {
        for (l.slabs.items) |b| b.deinit();
        l.slabs.clearRetainingCapacity();
        l.table.clearRetainingCapacity();
        l.bytes = 0;
        l.unheld_first = null;
    }

    /// Slabs load put in no residency set: whoever binds them holds them resident.
    pub fn unheld(l: *const Copies) []const mtl.Buffer {
        return if (l.unheld_first) |f| l.slabs.items[f..] else &.{};
    }

    pub fn find(l: *const Copies, m: Matrix) ?Entry {
        return l.table.get(key(m));
    }

    /// K-contiguous copies of `mats` (none of them copied before, none twice) in new slabs; waits for the GPU.
    pub fn repack(l: *Copies, a: std.mem.Allocator, device: mtl.Device, mats: []const Matrix) !void {
        l.a = a;
        if (mats.len == 0) return;
        const sizes = try a.alloc(usize, mats.len);
        defer a.free(sizes);
        for (mats, sizes) |m, *s| s.* = try nax.repackedBytes(m.k, m.n, m.width);
        const slots = try a.alloc(Slot, mats.len);
        defer a.free(slots);
        const slab_bytes = try a.alloc(usize, mats.len);
        defer a.free(slab_bytes);
        const count = plan(sizes, slab_cap, slots, slab_bytes);
        const before = l.bytes;
        const first = l.slabs.items.len;
        // a failure leaves the copies as they were: no slab of this call, no count of it, no table entry
        errdefer {
            for (l.slabs.items[first..]) |b| b.deinit();
            l.slabs.shrinkRetainingCapacity(first);
            l.bytes = before;
        }
        try l.slabs.ensureUnusedCapacity(a, count);
        try l.table.ensureUnusedCapacity(a, @intCast(mats.len));
        for (slab_bytes[0..count]) |bytes| {
            l.slabs.appendAssumeCapacity(try device.buffer(@max(bytes, 256), mtl.ResourceOptions.private_untracked));
            l.bytes += bytes;
        }
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const q = try device.queue();
        defer q.deinit();
        var i: usize = 0;
        for (0..count) |si| {
            const cb = q.commandBuffer();
            const enc = cb.compute(.concurrent);
            var bad: ?anyerror = null;
            while (i < mats.len and slots[i].slab == si) : (i += 1)
                l.pipes.encodeRepack(enc, mats[i], l.slabs.items[first + si], slots[i].off) catch |err| {
                    bad = bad orelse err;
                };
            // an encoder is always ended; a slab with a refused matrix is never committed
            enc.end();
            if (bad) |err| return err;
            cb.commit();
            cb.wait();
            if (cb.status() != .completed) return error.MetalRepackFailed;
        }
        // only copies the GPU finished are entered, so a failed load leaves no matrix pointing at a half-made slab
        for (mats, slots) |m, s| l.table.putAssumeCapacity(key(m), .{ .buf = l.slabs.items[first + s.slab], .off = s.off });
    }
};

test "dsv41 exl3 exact host: copies fill slabs in order at 256-byte offsets, a large one alone" {
    const t = std.testing;
    var slots: [5]Slot = undefined;
    var bytes: [5]usize = undefined;
    try t.expectEqual(@as(u32, 0), plan(&.{}, 1000, slots[0..0], bytes[0..0]));
    try t.expectEqual(@as(u32, 4), plan(&.{ 300, 300, 600, 5000, 10 }, 1000, &slots, &bytes));
    try t.expectEqual(Slot{ .slab = 0, .off = 0 }, slots[0]);
    try t.expectEqual(Slot{ .slab = 0, .off = 512 }, slots[1]);
    try t.expectEqual(Slot{ .slab = 1, .off = 0 }, slots[2]);
    try t.expectEqual(Slot{ .slab = 2, .off = 0 }, slots[3]);
    try t.expectEqual(Slot{ .slab = 3, .off = 0 }, slots[4]);
    try t.expectEqualSlices(usize, &.{ 812, 600, 5000, 10 }, bytes[0..4]);
}
