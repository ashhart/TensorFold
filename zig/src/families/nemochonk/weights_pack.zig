//! Lossless Private+Untracked GPU weight arena and blit batcher for exact BF16 + native MXFP4 NemoChonk weights.
const std = @import("std");
const mtl = @import("metal");
const store = @import("store.zig");
const kernels = @import("kernels.zig");

const Ref = kernels.Ref;
const DenseWeight = kernels.DenseWeight;
const Tensor = store.Tensor;

pub const Owned = struct {
    gpa: std.mem.Allocator,
    bufs: std.ArrayList(mtl.Buffer) = .empty,
    bytes: u64 = 0,

    pub fn allocBuf(o: *Owned, device: mtl.Device, size: usize) !mtl.Buffer {
        const b = try device.buffer(@max(size, 16), mtl.ResourceOptions.private | mtl.ResourceOptions.untracked);
        errdefer b.deinit();
        try o.bufs.append(o.gpa, b);
        o.bytes += size;
        return b;
    }

    pub fn releaseBuf(o: *Owned, target: mtl.Buffer, size: usize) void {
        for (o.bufs.items, 0..) |b, idx| {
            if (b.id == target.id) {
                b.deinit();
                _ = o.bufs.swapRemove(idx);
                if (o.bytes >= size) o.bytes -= size;
                return;
            }
        }
    }

    pub fn deinit(o: *Owned) void {
        for (o.bufs.items) |b| b.deinit();
        o.bufs.deinit(o.gpa);
    }
};

const BlitJob = struct {
    src: Ref,
    dst: Ref,
    bytes: usize,
};

const small_arena_cap: usize = 16 * 1024 * 1024;

pub const Packer = struct {
    gpa: std.mem.Allocator,
    device: mtl.Device,
    owned: *Owned,
    src: ?store.Source = null,
    blits: std.ArrayList(BlitJob) = .empty,
    staging: std.ArrayList(mtl.Buffer) = .empty,
    small_buf: ?mtl.Buffer = null,
    small_off: usize = 0,

    pub fn deinit(p: *Packer) void {
        for (p.staging.items) |b| b.deinit();
        p.staging.deinit(p.gpa);
        p.blits.deinit(p.gpa);
    }

    /// Stage a small tensor (norm/conv/bias/router_bias/wide_logit) into a 16B-aligned Private+Untracked slab.
    pub fn copyPrivate(p: *Packer, t: Tensor) !Ref {
        const aligned = (t.bytes() + 15) & ~@as(usize, 15);
        if (p.small_buf == null or p.small_off + aligned > small_arena_cap) {
            p.small_buf = try p.owned.allocBuf(p.device, @max(small_arena_cap, aligned));
            p.small_off = 0;
        }
        const dst = Ref{ .buf = p.small_buf.?, .off = p.small_off };
        p.small_off += aligned;
        try p.blits.append(p.gpa, .{ .src = t.ref, .dst = dst, .bytes = t.bytes() });
        return dst;
    }

    /// Stage a Shared staging buffer into its own Private+Untracked GPU buffer and release staging after flush.
    pub fn copyPrivateBuf(p: *Packer, staging_buf: mtl.Buffer, bytes: usize) !mtl.Buffer {
        const priv = try p.device.buffer(@max(bytes, 16), mtl.ResourceOptions.private | mtl.ResourceOptions.untracked);
        errdefer priv.deinit();
        try p.staging.append(p.gpa, staging_buf);
        errdefer _ = p.staging.pop();
        try p.blits.append(p.gpa, .{
            .src = .{ .buf = staging_buf, .off = 0 },
            .dst = .{ .buf = priv, .off = 0 },
            .bytes = bytes,
        });
        return priv;
    }

    /// Copy an exact native BF16 weight matrix into a 16B-aligned Private+Untracked GPU buffer.
    pub fn one(p: *Packer, w: Tensor) !DenseWeight {
        const N = w.shape[0];
        const K = w.shape[1];
        const bytes = @as(usize, N) * K * 2;
        const dst_buf = try p.owned.allocBuf(p.device, bytes);
        try p.blits.append(p.gpa, .{ .src = w.ref, .dst = .{ .buf = dst_buf, .off = 0 }, .bytes = bytes });
        return .{ .w = .{ .buf = dst_buf }, .N = N, .K = K };
    }

    /// Concatenate exact native BF16 weight matrices along N into one 16B-aligned Private+Untracked GPU buffer.
    pub fn fused(p: *Packer, items: []const Tensor, K: u32) !DenseWeight {
        var total_N: u32 = 0;
        for (items) |it| total_N += it.shape[0];
        const total_bytes = @as(usize, total_N) * K * 2;
        const dst_buf = try p.owned.allocBuf(p.device, total_bytes);
        var row_off: usize = 0;
        for (items) |it| {
            const bytes = @as(usize, it.shape[0]) * K * 2;
            try p.blits.append(p.gpa, .{
                .src = it.ref,
                .dst = .{ .buf = dst_buf, .off = row_off * K * 2 },
                .bytes = bytes,
            });
            row_off += it.shape[0];
        }
        return .{ .w = .{ .buf = dst_buf }, .N = total_N, .K = K };
    }

    /// Flush queued GPU blits into Private+Untracked buffers.
    pub fn flushBlits(p: *Packer, queue: mtl.Queue) !void {
        if (p.blits.items.len == 0) return;
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const be = cb.blit();
        for (p.blits.items) |bj| {
            be.copy(bj.src.buf, bj.src.off, bj.dst.buf, bj.dst.off, bj.bytes);
        }
        be.end();
        cb.commit();
        cb.wait();
        if (cb.failure()) |msg| {
            std.log.err("nemochonk: private weight blit failed: {s}", .{msg});
            return error.GpuFailed;
        }
        for (p.staging.items) |b| b.deinit();
        p.staging.clearRetainingCapacity();
        p.blits.clearRetainingCapacity();
        if (p.src) |s| s.flushed(false);
    }

    pub fn flush(p: *Packer, queue: mtl.Queue) !void {
        try p.flushBlits(queue);
    }
};
