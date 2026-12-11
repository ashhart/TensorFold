//! One command buffer and fence on the device's queue, and staged uploads and readbacks through it.
const std = @import("std");
const builtin = @import("builtin");
const c = @import("vk");
const runtime = @import("runtime.zig");
const memory = @import("memory.zig");
const Device = @import("device.zig").Device;
const Buffer = memory.Buffer;
const Hazards = @import("hazard.zig").Hazards;
const Error = runtime.Error;
const check = runtime.check;

const max_streams = 64;

const StreamSlot = struct {
    id: std.atomic.Value(u64) = .init(0),
    completed: std.atomic.Value(u64) = .init(0),
};

var stream_gen: std.atomic.Value(u64) = .init(1);
var stream_slots: [max_streams]StreamSlot = @splat(.{});

fn claimStreamSlot() Error!u64 {
    for (&stream_slots, 0..) |*slot, idx| {
        const gen = stream_gen.fetchAdd(1, .monotonic);
        const id = (gen << 8) | @as(u64, @intCast(idx));
        if (slot.id.cmpxchgStrong(0, id, .acq_rel, .monotonic) == null) {
            slot.completed.store(0, .release);
            return id;
        }
    }
    return error.OutOfMemory;
}

/// True when `stream_id` has completed `epoch` (fence signalled or discarded) or was cleanly deinitialized.
pub fn isLeaseFree(stream_id: u64, epoch: u64) bool {
    if (stream_id == 0) return true;
    const idx: usize = @intCast(stream_id & 0xff);
    if (idx >= max_streams) return true;
    const cur = stream_slots[idx].id.load(.acquire);
    if (cur != stream_id) return true;
    return stream_slots[idx].completed.load(.acquire) >= epoch;
}

pub const Commands = struct {
    dev: *const Device,
    pool: c.VkCommandPool,
    cmd: c.VkCommandBuffer,
    fence: c.VkFence,
    /// A command buffer is begun and holds the dispatches and copies recorded since the last submission.
    recording: bool = false,
    /// Dispatches in the open command buffer; Pipeline.run submits when it reaches half a batch.
    pending: u32 = 0,
    /// Ranges the open command buffer's dispatches read or wrote since the last barrier; empty after a submission.
    hazards: Hazards = .{},
    /// Set by the first successful submit, never cleared: a later begin records a fence barrier, even after a discard.
    submitted_before: bool = false,
    /// Set by a state-corrupting failure (signaled fence, invalid buffer, failed submit or wait): begin, submit refuse.
    poison: ?Error = null,
    /// Lazily claimed registry ID and monotonic recording epoch for fence-tied descriptor set leases.
    stream_id: u64 = 0,
    epoch: u64 = 1,

    /// Stable non-zero stream ID for descriptor-set leasing; claimed lazily so test structs need no init call.
    pub fn streamId(self: *Commands) Error!u64 {
        if (self.stream_id == 0) self.stream_id = try claimStreamSlot();
        return self.stream_id;
    }

    fn finishEpoch(self: *Commands) void {
        if (self.stream_id != 0) {
            const idx: usize = @intCast(self.stream_id & 0xff);
            stream_slots[idx].completed.store(self.epoch, .release);
        }
        self.epoch += 1;
    }

    pub fn init(dev: *const Device) Error!Commands {
        const api = &dev.api;
        const pool_info: c.VkCommandPoolCreateInfo = .{
            .sType = c.VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            .flags = c.VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
            .queueFamilyIndex = dev.queue_family,
        };
        var pool: c.VkCommandPool = null;
        try check(api.vkCreateCommandPool(dev.handle, &pool_info, null, &pool));
        errdefer api.vkDestroyCommandPool(dev.handle, pool, null);
        const alloc: c.VkCommandBufferAllocateInfo = .{
            .sType = c.VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool = pool,
            .level = c.VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            .commandBufferCount = 1,
        };
        var cmd: c.VkCommandBuffer = null;
        try check(api.vkAllocateCommandBuffers(dev.handle, &alloc, &cmd));
        const fence_info: c.VkFenceCreateInfo = .{ .sType = c.VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
        var fence: c.VkFence = null;
        try check(api.vkCreateFence(dev.handle, &fence_info, null, &fence));
        return .{ .dev = dev, .pool = pool, .cmd = cmd, .fence = fence };
    }

    /// Frees the pool, its command buffer and the fence after the last submit; dispatches never submitted are dropped.
    pub fn deinit(self: *Commands) void {
        if (self.stream_id != 0 and self.poison == null) {
            const idx: usize = @intCast(self.stream_id & 0xff);
            stream_slots[idx].id.store(0, .release);
        }
        self.dev.api.vkDestroyFence(self.dev.handle, self.fence, null);
        self.dev.api.vkDestroyCommandPool(self.dev.handle, self.pool, null);
        self.* = undefined;
    }

    /// Drops unsubmitted records unrun. Call before freeing any buffer an open command buffer may reference.
    pub fn discard(self: *Commands) void {
        if (!self.recording) return;
        _ = self.dev.api.vkResetCommandBuffer(self.cmd, 0);
        self.recording = false;
        self.pending = 0;
        self.hazards.clear();
        if (self.poison == null) self.finishEpoch();
    }

    /// The open command buffer; begun (and reset) only when nothing recorded earlier still waits for a submission.
    pub fn begin(self: *Commands) Error!c.VkCommandBuffer {
        if (self.poison) |p| return p;
        if (self.recording) return self.cmd;
        self.hazards.clear();
        try check(self.dev.api.vkResetCommandBuffer(self.cmd, 0));
        const info: c.VkCommandBufferBeginInfo = .{
            .sType = c.VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = c.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        };
        try check(self.dev.api.vkBeginCommandBuffer(self.cmd, &info));
        if (self.submitted_before) dispatchBarrier(self.dev, self.cmd);
        self.recording = true;
        return self.cmd;
    }

    /// The open command buffer after a barrier that fences every dispatch run since the last one; for direct recorders.
    pub fn sync(self: *Commands) Error!c.VkCommandBuffer {
        const cmd = try self.begin();
        if (!self.hazards.empty()) {
            dispatchBarrier(self.dev, cmd);
            self.hazards.clear();
        }
        return cmd;
    }

    /// Submits what is recorded (nothing if none); timeout_ns covers the whole batch; Timeout and InFlight need orExit.
    pub fn submit(self: *Commands, timeout_ns: u64) Error!void {
        if (self.poison) |p| return p;
        if (!self.recording) return;
        const api = &self.dev.api;
        const ended = api.vkEndCommandBuffer(self.cmd);
        if (ended != c.VK_SUCCESS) {
            // Invalid after a failed end: poison the stream so no recording begin reuses it.
            self.poison = error.CommandBufferInvalid;
            self.recording = false;
            if (!builtin.is_test) std.log.err("vulkan: vkEndCommandBuffer returned {d}; the command stream is poisoned", .{ended});
            return error.CommandBufferInvalid;
        }
        self.recording = false;
        self.pending = 0;
        const info: c.VkSubmitInfo = .{
            .sType = c.VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers = &self.cmd,
        };
        const queued = api.vkQueueSubmit(self.dev.queue, 1, &info, self.fence);
        submitted(queued) catch |e| {
            // Submit refused with a buffer pending on this stream: poison, so no begin resets it under the driver.
            if (!builtin.is_test) std.log.err("vulkan: vkQueueSubmit returned {d}", .{queued});
            self.poison = e;
            return e;
        };
        self.submitted_before = true;
        const waited_on = api.vkWaitForFences(self.dev.handle, 1, &self.fence, 1, timeout_ns);
        waited(waited_on) catch |e| {
            // The wait failed after a live submission: the fence may signal later, so poison, not reset.
            if (!builtin.is_test) std.log.err("vulkan: vkWaitForFences returned {d} within {d} ns of a submission", .{ waited_on, timeout_ns });
            self.poison = e;
            return e;
        };
        const reset_done = api.vkResetFences(self.dev.handle, 1, &self.fence);
        if (reset_done != c.VK_SUCCESS) {
            // The fence stays signaled after a good wait: poison the stream; orExit ends the process.
            self.poison = error.FencePoisoned;
            if (!builtin.is_test) std.log.err("vulkan: vkResetFences returned {d} after a signaled wait; the command stream is poisoned", .{reset_done});
            return error.FencePoisoned;
        }
        self.finishEpoch();
    }
};

/// Any failed submit may leave work in flight; terminate conservatively instead of freeing its resources.
fn submitted(result: c.VkResult) Error!void {
    return switch (result) {
        c.VK_SUCCESS => {},
        else => error.InFlight,
    };
}

/// After a submit, only a signalled fence proves the GPU is done with the submission's resources.
fn waited(result: c.VkResult) Error!void {
    return switch (result) {
        c.VK_SUCCESS => {},
        c.VK_TIMEOUT => error.Timeout,
        else => error.InFlight,
    };
}

/// Work of unknown completion leaves the GPU owning its resources: exit now (124 timeout, 1 otherwise), free nothing.
pub fn orExit(result: anytype) @TypeOf(result) {
    _ = result catch |e| {
        if (e == error.Timeout) std.process.exit(124);
        if (e == error.InFlight) std.process.exit(1);
        if (e == error.FencePoisoned) std.process.exit(1);
        if (e == error.CommandBufferInvalid) std.process.exit(1);
        return e;
    };
    return result;
}

/// One global memory dependency: `src_access` by `src_stage` made visible to `dst_access` by `dst_stage`.
pub fn barrier(dev: *const Device, cmd: c.VkCommandBuffer, src_stage: u32, src_access: u32, dst_stage: u32, dst_access: u32) void {
    const b: c.VkMemoryBarrier = .{
        .sType = c.VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = src_access,
        .dstAccessMask = dst_access,
    };
    dev.api.vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 1, &b, 0, null, 0, null);
}

/// The barrier after a dispatch: its shader writes are visible to a later dispatch or copy.
pub fn dispatchBarrier(dev: *const Device, cmd: c.VkCommandBuffer) void {
    const reads = c.VK_ACCESS_SHADER_READ_BIT | c.VK_ACCESS_SHADER_WRITE_BIT | c.VK_ACCESS_TRANSFER_READ_BIT | c.VK_ACCESS_TRANSFER_WRITE_BIT;
    const stages = c.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | c.VK_PIPELINE_STAGE_TRANSFER_BIT;
    barrier(dev, cmd, c.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, c.VK_ACCESS_SHADER_WRITE_BIT, stages, reads);
}

// Fill geometry requires nonzero 4-byte-aligned offset/length within the buffer; host-tested.
pub fn fillRange(buf_len: u64, offset: u64, len: u64) Error!void {
    if (len == 0 or len % 4 != 0 or offset % 4 != 0) return error.Misaligned;
    try memory.span(buf_len, offset, len);
}

// Record a 4-byte little-endian fill in a caller-begun command buffer; dst must be a device buffer from dev.
pub fn recordFill(dev: *const Device, cmd: c.VkCommandBuffer, dst: Buffer, offset: u64, len: u64, value: u32) Error!void {
    if (dst.dev != dev or dst.kind != .device) return error.Invalid;
    try fillRange(dst.len, offset, len);
    dev.api.vkCmdFillBuffer(cmd, dst.handle, offset, len, value);
}

/// Fills `len` bytes of `dst` at `offset` with `value` inside the open command buffer, with transfer barriers.
pub fn fillInBatch(cmds: *Commands, dst: Buffer, offset: u64, len: u64, value: u32) Error!void {
    if (dst.dev != cmds.dev or dst.kind != .device) return error.Invalid;
    try fillRange(dst.len, offset, len);
    const cmd = try cmds.begin();
    const range = [_]@import("hazard.zig").Range{.{ .buffer = @intFromPtr(dst.handle), .start = offset, .end = offset + len }};
    if (cmds.hazards.conflicts(&.{}, &range)) {
        barrier(cmds.dev, cmd, gpu_stages, gpu_writes, gpu_stages, gpu_access);
        cmds.hazards.clear();
    }
    cmds.dev.api.vkCmdFillBuffer(cmd, dst.handle, offset, len, value);
    barrier(cmds.dev, cmd, transfer, transfer_write, gpu_stages, gpu_access);
}

/// Vulkan guarantees vkCmdUpdateBuffer inline copies up to 64 KiB, 4-byte aligned.
pub const max_inline_update: u64 = 65536;

/// Copies `bytes` inline into `dst` at `offset` inside the open command buffer without staging or submitting.
pub fn updateInBatch(cmds: *Commands, dst: Buffer, offset: u64, bytes: []const u8) Error!void {
    if (dst.dev != cmds.dev or dst.kind != .device) return error.Invalid;
    if (bytes.len > max_inline_update) return error.Invalid;
    try fillRange(dst.len, offset, bytes.len);
    const cmd = try cmds.begin();
    const range = [_]@import("hazard.zig").Range{.{ .buffer = @intFromPtr(dst.handle), .start = offset, .end = offset + bytes.len }};
    if (cmds.hazards.conflicts(&.{}, &range)) {
        barrier(cmds.dev, cmd, gpu_stages, gpu_writes, gpu_stages, gpu_access);
        cmds.hazards.clear();
    }
    cmds.dev.api.vkCmdUpdateBuffer(cmd, dst.handle, offset, bytes.len, bytes.ptr);
    barrier(cmds.dev, cmd, transfer, transfer_write, gpu_stages, gpu_access);
}

fn deviceCopySpan(dst: Buffer, dst_offset: u64, src: Buffer, src_offset: u64, len: u64) Error!void {
    if (len == 0) return error.Invalid;
    try memory.span(dst.len, dst_offset, len);
    try memory.span(src.len, src_offset, len);
    if (dst.handle == src.handle and dst_offset < src_offset + len and src_offset < dst_offset + len)
        return error.Invalid;
}

/// Same-stream copies, including disjoint spans of the shared Qwen4 state buffer.
pub fn copyInBatch(cmds: *Commands, dst: Buffer, dst_offset: u64, src: Buffer, src_offset: u64, len: u64) Error!void {
    if (dst.dev != cmds.dev or src.dev != cmds.dev or dst.kind != .device or src.kind != .device)
        return error.Invalid;
    try deviceCopySpan(dst, dst_offset, src, src_offset, len);
    const cmd = try cmds.begin();
    const reads = [_]@import("hazard.zig").Range{.{ .buffer = @intFromPtr(src.handle), .start = src_offset, .end = src_offset + len }};
    const writes = [_]@import("hazard.zig").Range{.{ .buffer = @intFromPtr(dst.handle), .start = dst_offset, .end = dst_offset + len }};
    if (cmds.hazards.conflicts(&reads, &writes)) {
        barrier(cmds.dev, cmd, gpu_stages, gpu_writes, transfer, transfer_read | transfer_write);
        cmds.hazards.clear();
    }
    const region: c.VkBufferCopy = .{ .srcOffset = src_offset, .dstOffset = dst_offset, .size = len };
    cmds.dev.api.vkCmdCopyBuffer(cmd, src.handle, dst.handle, 1, &region);
    barrier(cmds.dev, cmd, transfer, transfer_write, gpu_stages, gpu_access);
}

test "native Vulkan state copying accepts disjoint byte spans and refuses overlap and overrun" {
    const b: Buffer = .{ .dev = undefined, .handle = null, .memory = null, .len = 64, .kind = .device, .mapped = null, .coherent = false };
    try deviceCopySpan(b, 2, b, 16, 2);
    try std.testing.expectError(error.Invalid, deviceCopySpan(b, 8, b, 10, 8));
    try std.testing.expectError(error.OutOfRange, deviceCopySpan(b, 62, b, 10, 4));
}

/// Zeroes every device buffer in `buffers` on-GPU in a single submission.
pub fn zeroBuffers(cmds: *Commands, buffers: []const *Buffer, timeout_ns: u64) Error!void {
    for (buffers) |ptr| {
        if (ptr.dev != cmds.dev or ptr.kind != .device) return error.Invalid;
        try fillRange(ptr.len, 0, ptr.len);
    }
    if (buffers.len == 0) return;
    const cmd = try cmds.begin();
    barrier(cmds.dev, cmd, gpu_stages, gpu_writes, gpu_stages, gpu_access);
    cmds.hazards.clear();
    for (buffers) |ptr| cmds.dev.api.vkCmdFillBuffer(cmd, ptr.handle, 0, ptr.len, 0);
    barrier(cmds.dev, cmd, transfer, transfer_write, gpu_stages, gpu_access);
    try cmds.submit(timeout_ns);
}

/// Fills `len` bytes of buffer `dst` at `offset` with `value`, after earlier dispatches and copies; submits the batch.
pub fn fill(cmds: *Commands, dst: Buffer, offset: u64, len: u64, value: u32, timeout_ns: u64) Error!void {
    if (dst.dev != cmds.dev or dst.kind != .device) return error.Invalid;
    try fillRange(dst.len, offset, len);
    const cmd = try cmds.begin();
    barrier(cmds.dev, cmd, gpu_stages, gpu_writes, transfer, transfer_write);
    cmds.dev.api.vkCmdFillBuffer(cmd, dst.handle, offset, len, value);
    barrier(cmds.dev, cmd, transfer, transfer_write, gpu_stages, gpu_access);
    try cmds.submit(timeout_ns);
}

/// fill(..., value = 0): the real device-side zero every family state uses.
pub fn zero(cmds: *Commands, dst: Buffer, offset: u64, len: u64, timeout_ns: u64) Error!void {
    try fill(cmds, dst, offset, len, 0, timeout_ns);
}

const gpu_stages: u32 = c.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | c.VK_PIPELINE_STAGE_TRANSFER_BIT;
const gpu_writes: u32 = c.VK_ACCESS_SHADER_WRITE_BIT | c.VK_ACCESS_TRANSFER_WRITE_BIT;
const gpu_access: u32 = gpu_writes | c.VK_ACCESS_SHADER_READ_BIT | c.VK_ACCESS_TRANSFER_READ_BIT;
const transfer: u32 = c.VK_PIPELINE_STAGE_TRANSFER_BIT;
const transfer_write: u32 = c.VK_ACCESS_TRANSFER_WRITE_BIT;
const transfer_read: u32 = c.VK_ACCESS_TRANSFER_READ_BIT;

/// Both on `dev`, `buf` a device buffer, `staging` a separate staging buffer, and the range inside `buf`.
pub fn operands(dev: *const Device, buf: Buffer, staging: Buffer, offset: u64, n: u64) Error!void {
    if (buf.dev != dev or staging.dev != dev or buf.kind != .device or staging.kind != .staging) return error.Invalid;
    if (buf.handle == staging.handle or staging.mapped == null or staging.len == 0) return error.Invalid;
    try memory.span(buf.len, offset, n);
}

/// `bytes` into `dst` at `offset` through `staging`, a chunk a submission; later dispatches and copies see them.
pub fn upload(cmds: *Commands, dst: Buffer, offset: u64, staging: Buffer, bytes: []const u8, timeout_ns: u64) Error!void {
    try operands(cmds.dev, dst, staging, offset, bytes.len);
    const host = try staging.bytes();
    var done: usize = 0;
    while (done < bytes.len) {
        const n = @min(host.len, bytes.len - done);
        @memcpy(host[0..n], bytes[done..][0..n]);
        try staging.flush();
        const cmd = try cmds.begin();
        barrier(cmds.dev, cmd, gpu_stages, gpu_writes, transfer, transfer_write);
        const region: c.VkBufferCopy = .{ .srcOffset = 0, .dstOffset = offset + @as(u64, done), .size = n };
        cmds.dev.api.vkCmdCopyBuffer(cmd, staging.handle, dst.handle, 1, &region);
        barrier(cmds.dev, cmd, transfer, transfer_write, gpu_stages, gpu_access);
        try cmds.submit(timeout_ns);
        done += n;
    }
}

/// `out.len` bytes of `src` from `offset` through `staging`, after every earlier dispatch or copy that wrote them.
pub fn download(cmds: *Commands, src: Buffer, offset: u64, staging: Buffer, out: []u8, timeout_ns: u64) Error!void {
    try operands(cmds.dev, src, staging, offset, out.len);
    const host = try staging.bytes();
    var done: usize = 0;
    while (done < out.len) {
        const n = @min(host.len, out.len - done);
        const cmd = try cmds.begin();
        barrier(cmds.dev, cmd, gpu_stages, gpu_writes, transfer, transfer_read | transfer_write);
        const region: c.VkBufferCopy = .{ .srcOffset = offset + @as(u64, done), .dstOffset = 0, .size = n };
        cmds.dev.api.vkCmdCopyBuffer(cmd, src.handle, staging.handle, 1, &region);
        barrier(cmds.dev, cmd, transfer, transfer_write, c.VK_PIPELINE_STAGE_HOST_BIT, c.VK_ACCESS_HOST_READ_BIT);
        try cmds.submit(timeout_ns);
        try staging.invalidate();
        @memcpy(out[done..][0..n], host[0..n]);
        done += n;
    }
}

test "only a successful submit and a signalled fence let the caller free a submission's resources" {
    try submitted(c.VK_SUCCESS);
    try std.testing.expectError(error.InFlight, submitted(c.VK_ERROR_OUT_OF_HOST_MEMORY));
    try std.testing.expectError(error.InFlight, submitted(c.VK_ERROR_OUT_OF_DEVICE_MEMORY));
    try std.testing.expectError(error.InFlight, submitted(c.VK_ERROR_DEVICE_LOST));
    try std.testing.expectError(error.InFlight, submitted(c.VK_ERROR_UNKNOWN));
    try waited(c.VK_SUCCESS);
    try std.testing.expectError(error.Timeout, waited(c.VK_TIMEOUT));
    try std.testing.expectError(error.InFlight, waited(c.VK_ERROR_OUT_OF_HOST_MEMORY));
    try std.testing.expectError(error.InFlight, waited(c.VK_ERROR_DEVICE_LOST));
    try std.testing.expectError(error.InFlight, waited(c.VK_NOT_READY));
}

test "discard drops the open command buffer's records and clears the batch state" {
    const Calls = struct {
        var resets: usize = 0;
        fn reset(_: c.VkCommandBuffer, _: c.VkCommandBufferResetFlags) callconv(.c) c.VkResult {
            resets += 1;
            return c.VK_SUCCESS;
        }
    };
    var api: @import("device.zig").DeviceApi = undefined;
    api.vkResetCommandBuffer = Calls.reset;
    var dev: Device = undefined;
    dev.api = api;
    var cmds: Commands = .{ .dev = &dev, .pool = undefined, .cmd = @ptrFromInt(0x1000), .fence = undefined, .recording = true, .pending = 7 };
    cmds.discard();
    try std.testing.expectEqual(@as(usize, 1), Calls.resets);
    try std.testing.expectEqual(false, cmds.recording);
    try std.testing.expectEqual(@as(u32, 0), cmds.pending);
    cmds.discard(); // nothing recording: no second reset call
    try std.testing.expectEqual(@as(usize, 1), Calls.resets);
}

test "a failed reset still clears the batch state, and reuse fails without recording or submitting" {
    const Calls = struct {
        var resets: usize = 0;
        var begins: usize = 0;
        var submits: usize = 0;
        fn reset(_: c.VkCommandBuffer, _: c.VkCommandBufferResetFlags) callconv(.c) c.VkResult {
            resets += 1;
            return c.VK_ERROR_OUT_OF_DEVICE_MEMORY;
        }
        fn begin(_: c.VkCommandBuffer, _: [*c]const c.VkCommandBufferBeginInfo) callconv(.c) c.VkResult {
            begins += 1;
            return c.VK_SUCCESS;
        }
        fn submit(_: c.VkQueue, _: c_uint, _: [*c]const c.VkSubmitInfo, _: c.VkFence) callconv(.c) c.VkResult {
            submits += 1;
            return c.VK_SUCCESS;
        }
    };
    var api: @import("device.zig").DeviceApi = undefined;
    api.vkResetCommandBuffer = Calls.reset;
    api.vkBeginCommandBuffer = Calls.begin;
    api.vkQueueSubmit = Calls.submit;
    var dev: Device = undefined;
    dev.api = api;
    var cmds: Commands = .{ .dev = &dev, .pool = undefined, .cmd = @ptrFromInt(0x1000), .fence = undefined, .recording = true, .pending = 7 };
    // Discard ignores the reset result on purpose: nothing recorded was ever submitted.
    cmds.discard();
    try std.testing.expectEqual(@as(usize, 1), Calls.resets);
    try std.testing.expectEqual(false, cmds.recording);
    try std.testing.expectEqual(@as(u32, 0), cmds.pending);
    // Submit is a no-op while not recording, and a failed begin reset adds no record.
    try cmds.submit(0);
    try std.testing.expectEqual(@as(usize, 0), Calls.submits);
    try std.testing.expectError(error.OutOfMemory, cmds.begin());
    try std.testing.expectEqual(@as(usize, 2), Calls.resets);
    try std.testing.expectEqual(@as(usize, 0), Calls.begins);
    try std.testing.expectEqual(false, cmds.recording);
}

test "a vkResetFences failure after a signaled wait poisons the stream terminally" {
    const Calls = struct {
        var ends: usize = 0;
        var queues: usize = 0;
        var waits: usize = 0;
        var resets: usize = 0;
        fn end(_: c.VkCommandBuffer) callconv(.c) c.VkResult {
            ends += 1;
            return c.VK_SUCCESS;
        }
        fn queueSubmit(_: c.VkQueue, _: c_uint, _: [*c]const c.VkSubmitInfo, _: c.VkFence) callconv(.c) c.VkResult {
            queues += 1;
            return c.VK_SUCCESS;
        }
        fn wait(_: c.VkDevice, _: c_uint, _: [*c]const c.VkFence, _: c.VkBool32, _: c_ulonglong) callconv(.c) c.VkResult {
            waits += 1;
            return c.VK_SUCCESS;
        }
        fn reset(_: c.VkDevice, _: c_uint, _: [*c]const c.VkFence) callconv(.c) c.VkResult {
            resets += 1;
            return c.VK_ERROR_OUT_OF_DEVICE_MEMORY;
        }
    };
    var api: @import("device.zig").DeviceApi = undefined;
    api.vkEndCommandBuffer = Calls.end;
    api.vkQueueSubmit = Calls.queueSubmit;
    api.vkWaitForFences = Calls.wait;
    api.vkResetFences = Calls.reset;
    var dev: Device = undefined;
    dev.api = api;
    dev.handle = @ptrFromInt(0x2000);
    dev.queue = @ptrFromInt(0x3000);
    var cmds: Commands = .{ .dev = &dev, .pool = undefined, .cmd = @ptrFromInt(0x1000), .fence = @ptrFromInt(0x4000), .recording = true, .pending = 3 };
    std.testing.log_level = .err; // the poison path logs the reset failure, as it is meant to
    defer std.testing.log_level = .warn;
    // The fence is signaled after a good wait: a failed reset is terminal, and no submit may reuse it.
    try std.testing.expectError(error.FencePoisoned, cmds.submit(0));
    try std.testing.expectEqual(@as(usize, 1), Calls.queues);
    try std.testing.expectEqual(@as(usize, 1), Calls.waits);
    try std.testing.expectEqual(@as(usize, 1), Calls.resets);
    try std.testing.expectEqual(false, cmds.recording);
    cmds.pending = 3; // pretend records arrived after the poisoning
    try std.testing.expectError(error.FencePoisoned, cmds.submit(0));
    try std.testing.expectEqual(@as(usize, 1), Calls.queues); // no second submission ever reached the queue
}

test "a failed vkEndCommandBuffer poisons the stream: a caught error cannot reach a recording begin" {
    const Calls = struct {
        var ends: usize = 0;
        var begins: usize = 0;
        var queues: usize = 0;
        fn end(_: c.VkCommandBuffer) callconv(.c) c.VkResult {
            ends += 1;
            return c.VK_ERROR_OUT_OF_DEVICE_MEMORY;
        }
        fn begin(_: c.VkCommandBuffer, _: [*c]const c.VkCommandBufferBeginInfo) callconv(.c) c.VkResult {
            begins += 1;
            return c.VK_SUCCESS;
        }
        fn queueSubmit(_: c.VkQueue, _: c_uint, _: [*c]const c.VkSubmitInfo, _: c.VkFence) callconv(.c) c.VkResult {
            queues += 1;
            return c.VK_SUCCESS;
        }
    };
    var api: @import("device.zig").DeviceApi = undefined;
    api.vkEndCommandBuffer = Calls.end;
    api.vkBeginCommandBuffer = Calls.begin;
    api.vkQueueSubmit = Calls.queueSubmit;
    var dev: Device = undefined;
    dev.api = api;
    dev.handle = @ptrFromInt(0x2000);
    dev.queue = @ptrFromInt(0x3000);
    var cmds: Commands = .{ .dev = &dev, .pool = undefined, .cmd = @ptrFromInt(0x1000), .fence = @ptrFromInt(0x4000), .recording = true, .pending = 5 };
    std.testing.log_level = .err; // the poison path logs the end failure, as it is meant to
    defer std.testing.log_level = .warn;
    // A gate wrapper catches this and continues: the buffer is invalid and must never be handed out again.
    try std.testing.expectError(error.CommandBufferInvalid, cmds.submit(0));
    try std.testing.expectEqual(@as(usize, 1), Calls.ends);
    try std.testing.expectEqual(@as(usize, 0), Calls.queues);
    try std.testing.expectEqual(false, cmds.recording);
    // The caught-and-continued path: begin must refuse, not return the invalid open buffer.
    try std.testing.expectError(error.CommandBufferInvalid, cmds.begin());
    try std.testing.expectEqual(@as(usize, 0), Calls.begins);
    // And submit refuses without queueing the poisoned records.
    try std.testing.expectError(error.CommandBufferInvalid, cmds.submit(0));
    try std.testing.expectEqual(@as(usize, 0), Calls.queues);
}

test "fill geometry refuses torn, empty and out-of-range fills" {
    try fillRange(4096, 0, 4096);
    try fillRange(4096, 12, 1024);
    try std.testing.expectError(error.Misaligned, fillRange(4096, 0, 0)); // empty
    try std.testing.expectError(error.Misaligned, fillRange(4096, 2, 1024));
    try std.testing.expectError(error.Misaligned, fillRange(4096, 0, 6));
    try std.testing.expectError(error.OutOfRange, fillRange(4096, 8, 4096));
    try std.testing.expectError(error.OutOfRange, fillRange(0, 0, 4));
}

test "staged transfers refuse foreign devices, wrong kinds, aliasing and ranges past the buffer" {
    // operand identities only: nothing here is dereferenced or reaches Vulkan
    const dev: *const Device = @ptrFromInt(0x1000);
    const other: *const Device = @ptrFromInt(0x2000);
    const host: [*]u8 = @ptrFromInt(0x3000);
    const buf: Buffer = .{ .dev = dev, .handle = @ptrFromInt(0x10), .memory = @ptrFromInt(0x20), .len = 4096, .kind = .device, .mapped = null, .coherent = false };
    const staging: Buffer = .{ .dev = dev, .handle = @ptrFromInt(0x30), .memory = @ptrFromInt(0x40), .len = 1027, .kind = .staging, .mapped = host, .coherent = true };
    try operands(dev, buf, staging, 0, 4096);
    try operands(dev, buf, staging, 13, 4083);
    try std.testing.expectError(error.OutOfRange, operands(dev, buf, staging, 13, 4084));
    try std.testing.expectError(error.OutOfRange, operands(dev, buf, staging, 4097, 0));
    try std.testing.expectError(error.Invalid, operands(other, buf, staging, 0, 4));
    var foreign = staging;
    foreign.dev = other;
    try std.testing.expectError(error.Invalid, operands(dev, buf, foreign, 0, 4));
    try std.testing.expectError(error.Invalid, operands(dev, staging, staging, 0, 4));
    try std.testing.expectError(error.Invalid, operands(dev, buf, buf, 0, 4));
    var same = staging;
    same.handle = buf.handle;
    try std.testing.expectError(error.Invalid, operands(dev, buf, same, 0, 4));
    var unmapped = staging;
    unmapped.mapped = null;
    try std.testing.expectError(error.Invalid, operands(dev, buf, unmapped, 0, 4));
    var empty = staging;
    empty.len = 0;
    try std.testing.expectError(error.Invalid, operands(dev, buf, empty, 0, 4));
}
