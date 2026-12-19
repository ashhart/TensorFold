//! Private|untracked GPU storage allocation and synchronous blit staging helpers for Metal 4.
const std = @import("std");
const objc = @import("objc.zig");
const mtl = @import("metal4.zig");
const Id = objc.Id;
const Context = mtl.Context;
const Buffer = mtl.Buffer;
const Error = mtl.Error;
const Range = mtl.Range;
const resource_storage_private = mtl.resource_storage_private;
const resource_hazard_untracked = mtl.resource_hazard_untracked;

/// Allocate a GPU-only Private + Hazard-Untracked buffer (zero cross-die coherence overhead).
pub fn allocBufferPrivate(self: *Context, byte_len: usize) Error!Buffer {
    const aligned_len = @max((byte_len + 15) & ~@as(usize, 15), 16);
    const opts = resource_storage_private | resource_hazard_untracked;
    const id = objc.send(?Id, self.device, "newBufferWithLength:options:", .{ aligned_len, opts }) orelse return error.BufferAllocFailed;
    const gpu_addr = objc.send(u64, id, "gpuAddress", .{});
    if (self.residency) |res| {
        objc.send(void, res, "addAllocation:", .{id});
    }
    return .{ .id = id, .gpu_addr = gpu_addr, .ptr = @ptrFromInt(16), .len = aligned_len, .is_private = true };
}

/// Synchronous GPU blit copy from `src` to `dst` (used for staging Private+Untracked weights & tables).
pub fn blitCopySync(self: *Context, src: Buffer, src_off: usize, dst: Buffer, dst_off: usize, byte_len: usize) void {
    if (byte_len == 0) return;
    const pool = objc.Pool.push();
    defer pool.pop();
    const cb = objc.send(Id, self.m3_queue, "commandBuffer", .{});
    const enc = objc.send(Id, cb, "blitCommandEncoder", .{});
    objc.send(void, enc, "copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:", .{
        src.id, src_off, dst.id, dst_off, byte_len,
    });
    objc.send(void, enc, "endEncoding", .{});
    objc.send(void, cb, "commit", .{});
    objc.send(void, cb, "waitUntilCompleted", .{});
}

/// Synchronous GPU blit fill-zero on a Private or Shared buffer.
pub fn blitFillZeroSync(self: *Context, dst: Buffer, off: usize, byte_len: usize) void {
    if (byte_len == 0) return;
    const pool = objc.Pool.push();
    defer pool.pop();
    const cb = objc.send(Id, self.m3_queue, "commandBuffer", .{});
    const enc = objc.send(Id, cb, "blitCommandEncoder", .{});
    objc.send(void, enc, "fillBuffer:range:value:", .{
        dst.id, Range{ .location = off, .length = byte_len }, @as(u8, 0),
    });
    objc.send(void, enc, "endEncoding", .{});
    objc.send(void, cb, "commit", .{});
    objc.send(void, cb, "waitUntilCompleted", .{});
}

/// Transient Shared staging buffer excluded from the Metal 4 residency set (used only on m3_queue blit).
pub fn allocStagingBuffer(self: *const Context, byte_len: usize) Error!Buffer {
    const aligned_len = @max((byte_len + 15) & ~@as(usize, 15), 16);
    const id = objc.send(?Id, self.device, "newBufferWithLength:options:", .{ aligned_len, resource_hazard_untracked }) orelse return error.BufferAllocFailed;
    const gpu_addr = objc.send(u64, id, "gpuAddress", .{});
    const ptr = objc.send([*]u8, id, "contents", .{});
    return .{ .id = id, .gpu_addr = gpu_addr, .ptr = ptr, .len = aligned_len, .is_private = false };
}

/// Upload CPU bytes directly into a newly allocated Private + Hazard-Untracked GPU buffer.
pub fn stagePrivateBuffer(self: *Context, src_bytes: []const u8) Error!Buffer {
    const priv = try self.allocBufferPrivate(src_bytes.len);
    errdefer self.freeBuffer(priv);
    if (src_bytes.len > 0) {
        const stg = try allocStagingBuffer(self, src_bytes.len);
        defer stg.deinit();
        @memcpy(stg.ptr[0..src_bytes.len], src_bytes);
        self.blitCopySync(stg, 0, priv, 0, src_bytes.len);
    }
    return priv;
}

/// Two-phase staging handle: pack CPU data via `work.ptr`, then commit blit to `priv` and free staging.
pub const StagedPrivate = struct {
    priv: Buffer,
    staging: ?Buffer = null,
    work: Buffer,
    bytes: usize,

    pub fn commitAndFreeStaging(self: *StagedPrivate, ctx: *Context) void {
        if (self.staging) |stg| {
            ctx.blitCopySync(stg, 0, self.priv, 0, self.bytes);
            stg.deinit();
            self.staging = null;
            self.work = self.priv;
        }
    }

    pub fn abortStaging(self: *StagedPrivate, _: *Context) void {
        if (self.staging) |stg| {
            stg.deinit();
            self.staging = null;
        }
    }
};

/// Begin staging a Private+Untracked GPU buffer, falling back to Shared on failure or MLX_TF_SHARED_WEIGHTS=1.
pub fn beginStagedPrivate(self: *Context, byte_len: usize) Error!StagedPrivate {
    const force_shared = (std.c.getenv("MLX_TF_SHARED_WEIGHTS") != null);
    if (!force_shared) {
        if (self.allocBufferPrivate(byte_len)) |priv| {
            if (allocStagingBuffer(self, byte_len)) |stg| {
                return .{
                    .priv = priv,
                    .staging = stg,
                    .work = .{ .id = priv.id, .gpu_addr = priv.gpu_addr, .ptr = stg.ptr, .len = priv.len, .is_private = false },
                    .bytes = priv.len,
                };
            } else |_| {
                self.freeBuffer(priv);
            }
        } else |_| {}
    }
    const sh = try self.allocBuffer(byte_len);
    return .{ .priv = sh, .staging = null, .work = sh, .bytes = sh.len };
}

pub const Timeline = struct {
    heap: Id,
    device: Id,
    names: [][32]u8,
    count: usize = 0,

    pub fn init(a: std.mem.Allocator, ctx: *const Context, capacity: usize) !Timeline {
        const desc = objc.allocInit("MTL4CounterHeapDescriptor");
        defer objc.release(desc);
        objc.send(void, desc, "setType:", .{@as(isize, 1)}); // timestamp
        objc.send(void, desc, "setCount:", .{capacity});
        var err: ?Id = null;
        const heap = objc.send(?Id, ctx.device, "newCounterHeapWithDescriptor:error:", .{ desc, &err }) orelse return error.NoMetal4Support;
        errdefer objc.release(heap);
        return .{
            .heap = heap,
            .device = ctx.device,
            .names = try a.alloc([32]u8, capacity),
        };
    }

    pub fn reset(self: *Timeline) void {
        self.count = 0;
    }

    pub fn readTicks(self: *const Timeline, out: []u64) void {
        const range = Range{ .location = 0, .length = self.count };
        const data = objc.send(Id, self.heap, "resolveCounterRange:", .{range});
        const words: [*]align(1) const u64 = @ptrCast(objc.send([*]const u8, data, "bytes", .{}));
        for (out[0..self.count], 0..) |*dst, i| dst.* = words[i];
    }

    pub fn frequencyHz(self: *const Timeline) f64 {
        return @floatFromInt(objc.send(u64, self.device, "queryTimestampFrequency", .{}));
    }

    pub fn deinit(self: *Timeline, a: std.mem.Allocator) void {
        a.free(self.names);
        objc.release(self.heap);
    }
};
