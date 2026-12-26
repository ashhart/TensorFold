//! Command queues, command buffers and compute encoders (serial or concurrent), on Metal 3 or Metal 4 (metal4.zig).
const std = @import("std");
const objc = @import("objc.zig");
const types = @import("types.zig");
const Buffer = @import("device.zig").Buffer;
const Pipeline = @import("library.zig").Pipeline;
const SharedEvent = @import("sync.zig").SharedEvent;
const Event = @import("sync.zig").Event;
const IndirectCommandBuffer = @import("icb.zig").IndirectCommandBuffer;
const ResidencySet = @import("residency.zig").ResidencySet;
const metal4 = @import("metal4.zig");
const sys = @import("sys");

/// The host's wait for one command buffer: ten minutes, far past any healthy pass, then it fails by name.
pub const wait_ms: u64 = 600_000;

/// The wait bound's clock: awake time only. macOS's CLOCK_MONOTONIC runs on while the Mac sleeps.
fn awakeMs() u64 {
    const id = if (@import("builtin").os.tag.isDarwin()) sys.c.CLOCK.UPTIME_RAW else sys.c.CLOCK.MONOTONIC;
    var t: sys.c.timespec = undefined;
    _ = sys.c.clock_gettime(id, &t);
    return @as(u64, @intCast(t.sec)) * 1000 + @as(u64, @intCast(t.nsec)) / 1_000_000;
}

const Id = objc.Id;
const Size = types.Size;

pub const Queue = struct {
    id: Id,
    m4: ?*metal4.State = null,

    /// The Metal 4 queue, a compile-time null where Metal 4 is not compiled in.
    inline fn state(self: Queue) ?*metal4.State {
        return if (comptime metal4.enabled) self.m4 else null;
    }

    pub fn traceKey(self: Queue) usize {
        return if (self.state()) |s| @intFromPtr(s) else @intFromPtr(self.id);
    }

    pub fn deviceId(self: Queue) Id {
        return objc.msg(Id, self.id, "device", .{});
    }

    /// A command buffer that retains what it references (autoreleased: keep a pool around it).
    pub fn commandBuffer(self: Queue) CommandBuffer {
        if (self.state()) |q| return CommandBuffer.of(q.acquire());
        return .{ .id = objc.msg(Id, self.id, "commandBuffer", .{}) };
    }

    /// A command buffer that does not retain its resources: the caller keeps them alive until it completes.
    pub fn commandBufferUnretained(self: Queue) CommandBuffer {
        if (self.state()) |q| return CommandBuffer.of(q.acquire());
        return .{ .id = objc.msg(Id, self.id, "commandBufferWithUnretainedReferences", .{}) };
    }

    /// Make `set` resident for every command buffer of this queue.
    pub fn addResidencySet(self: Queue, set: ResidencySet) void {
        objc.msg(void, self.id, "addResidencySet:", .{set.id});
    }

    pub fn removeResidencySet(self: Queue, set: ResidencySet) void {
        objc.msg(void, self.id, "removeResidencySet:", .{set.id});
    }

    pub fn deinit(self: Queue) void {
        if (self.state()) |q| return q.close();
        objc.release(self.id);
    }

    pub fn isMetal4(self: Queue) bool {
        return self.state() != null;
    }

    /// Names a round of work for the Metal 4 timeline (TF_METAL4_TIMELINE); nothing on Metal 3.
    pub fn roundBegin(self: Queue, name: []const u8) void {
        if (self.state()) |q| q.roundBegin(name);
    }

    /// After the round's last wait.
    pub fn roundEnd(self: Queue) void {
        if (self.state()) |q| q.roundEnd();
    }
};

pub const CommandBuffer = struct {
    id: Id,
    m4: ?*metal4.Slot = null,
    /// the slot's use this handle names
    use: u32 = 0,

    /// The Metal 4 slot, a compile-time null where Metal 4 is not compiled in.
    inline fn slot(self: CommandBuffer) ?*metal4.Slot {
        return if (comptime metal4.enabled) self.m4 else null;
    }

    /// The constants bytes this buffer has bound so far; 0 off Metal 4.
    pub fn constantsBytes(self: CommandBuffer) usize {
        if (comptime metal4.enabled) if (self.slot()) |s| return s.page * metal4.page_bytes + s.bump;
        return 0;
    }

    /// The constants bytes one command buffer may bind before metal4.pageAt panics; 0 off Metal 4.
    pub fn constantsBudget(self: CommandBuffer) usize {
        _ = self;
        if (comptime metal4.enabled) return metal4.max_pages * metal4.page_bytes;
        return 0;
    }

    fn of(s: *metal4.Slot) CommandBuffer {
        return .{ .id = s.cb, .m4 = s, .use = s.use };
    }

    pub fn traceKey(self: CommandBuffer) usize {
        return @intFromPtr(self.id);
    }
    pub fn traceQueue(self: CommandBuffer) usize {
        return if (self.slot()) |s| @intFromPtr(s.q) else @intFromPtr(objc.msg(Id, self.id, "commandQueue", .{}));
    }

    pub fn compute(self: CommandBuffer, dispatch: types.DispatchType) ComputeEncoder {
        if (self.slot()) |s| return .{ .id = s.compute(dispatch == .serial), .m4 = s };
        return .{ .id = objc.msg(Id, self.id, "computeCommandEncoderWithDispatchType:", .{@backingInt(dispatch)}) };
    }

    /// A blit encoder on this buffer, for copies between buffers on the GPU.
    pub fn blit(self: CommandBuffer) BlitEncoder {
        if (self.slot()) |s| return .{ .id = s.blitEncoder(), .m4 = s };
        return .{ .id = objc.msg(Id, self.id, "blitCommandEncoder", .{}) };
    }

    /// The GPU waits here until `event` reaches `value`.
    pub fn waitFor(self: CommandBuffer, event: SharedEvent, value: u64) void {
        if (self.slot()) |s| return s.waitEvent(event.id, value);
        objc.msg(void, self.id, "encodeWaitForEvent:value:", .{ event.id, value });
    }

    /// The GPU sets `event` to `value` once the work before this point completes.
    pub fn signal(self: CommandBuffer, event: SharedEvent, value: u64) void {
        if (self.slot()) |s| return s.signalEvent(event.id, value);
        objc.msg(void, self.id, "encodeSignalEvent:value:", .{ event.id, value });
    }

    /// waitFor and signal with a GPU-only event.
    pub fn waitForEvent(self: CommandBuffer, event: Event, value: u64) void {
        if (self.slot()) |s| return s.waitEvent(event.id, value);
        objc.msg(void, self.id, "encodeWaitForEvent:value:", .{ event.id, value });
    }

    pub fn signalEvent(self: CommandBuffer, event: Event, value: u64) void {
        if (self.slot()) |s| return s.signalEvent(event.id, value);
        objc.msg(void, self.id, "encodeSignalEvent:value:", .{ event.id, value });
    }

    pub fn useResidencySet(self: CommandBuffer, set: ResidencySet) void {
        objc.msg(void, self.id, "useResidencySet:", .{set.id});
    }

    pub fn commit(self: CommandBuffer) void {
        @import("phase_trace.zig").submitted(self);
        @import("pass_metrics.zig").commit();
        if (self.slot()) |s| return s.commit();
        objc.msg(void, self.id, "commit", .{});
    }

    /// Until the buffer completed or failed; a GPU that never signals stops the process by name, never hangs a thread.
    pub fn wait(self: CommandBuffer) void {
        self.waitWithin(wait_ms) catch |err| std.debug.panic("{s}: a Metal command buffer did not complete within {d} s: the GPU stopped signalling; restart the process", .{ @errorName(err), wait_ms / 1000 });
    }

    /// Until the buffer completed or failed (then check `failure`), or `ms` ran out: error.MetalCommandTimeout.
    pub fn waitWithin(self: CommandBuffer, ms: u64) error{MetalCommandTimeout}!void {
        const metrics = @import("pass_metrics.zig");
        const start = metrics.time();
        if (self.slot()) |s| {
            if (!s.waitWithin(self.use, ms)) return error.MetalCommandTimeout;
        } else {
            const t0 = awakeMs();
            while (true) {
                const now = self.status();
                if (now == .completed or now == .@"error") break;
                if (awakeMs() -| t0 > ms) return error.MetalCommandTimeout;
                const t: sys.c.timespec = .{ .sec = 0, .nsec = 20_000 };
                _ = sys.c.nanosleep(&t, null);
            }
        }
        if (start != 0) metrics.wait(start, self.gpuSeconds());
        @import("phase_trace.zig").waited(self);
    }

    pub fn status(self: CommandBuffer) types.CommandBufferStatus {
        if (self.slot()) |s| return s.status(self.use);
        return @fromBackingInt(@intCast(objc.msg(usize, self.id, "status", .{})));
    }

    /// The error text when the command buffer failed, else null; on Metal 4, any failure on its queue not yet reported.
    pub fn failure(self: CommandBuffer) ?[*:0]const u8 {
        if (self.slot()) |s| {
            const text = s.failure(self.use);
            @import("phase_trace.zig").waited(self);
            return text;
        }
        if (self.status() != .@"error") return null;
        return objc.errorText(objc.msg(?Id, self.id, "error", .{}));
    }

    /// GPU execution span in seconds (host clock), valid once completed.
    pub fn gpuSeconds(self: CommandBuffer) f64 {
        return self.gpuEnd() - self.gpuStart();
    }

    pub fn gpuStart(self: CommandBuffer) f64 {
        if (self.slot()) |s| return if (s.times(self.use, true)) |t| t[0] else 0;
        return objc.msg(f64, self.id, "GPUStartTime", .{});
    }

    pub fn gpuEnd(self: CommandBuffer) f64 {
        if (self.slot()) |s| return if (s.times(self.use, true)) |t| t[1] else 0;
        return objc.msg(f64, self.id, "GPUEndTime", .{});
    }

    /// The GPU's start and end once reported, without waiting for the report (Metal 4), else null.
    pub fn gpuTimes(self: CommandBuffer) ?[2]f64 {
        if (self.slot()) |s| return s.times(self.use, false);
        return .{ self.gpuStart(), self.gpuEnd() };
    }

    /// Metal 4's command buffers belong to their queue's slots: retain and release do nothing there.
    pub fn retain(self: CommandBuffer) CommandBuffer {
        if (self.slot() != null) return self;
        return .{ .id = objc.retain(self.id) };
    }

    pub fn release(self: CommandBuffer) void {
        if (self.slot() == null) objc.release(self.id);
    }

    /// Abandon an uncommitted command buffer without submitting it (ends Metal 4 slot and clears unsent).
    pub fn discard(self: CommandBuffer) void {
        if (self.slot()) |s| return s.abandon(self.use);
        objc.release(self.id);
    }
};

/// Copies between buffers on the GPU.
pub const BlitEncoder = struct {
    id: Id,
    m4: ?*metal4.Slot = null,

    /// The Metal 4 slot, a compile-time null where Metal 4 is not compiled in.
    inline fn slot(self: BlitEncoder) ?*metal4.Slot {
        return if (comptime metal4.enabled) self.m4 else null;
    }

    pub fn copy(self: BlitEncoder, from: Buffer, from_offset: usize, to: Buffer, to_offset: usize, size: usize) void {
        if (self.slot()) |s| return s.copy(self.id, from.id, from_offset, to.id, to_offset, size);
        objc.msg(void, self.id, "copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:", .{ from.id, from_offset, to.id, to_offset, size });
    }

    pub fn waitForFence(self: BlitEncoder, fence: Id) void {
        self.waitForFenceWith(objc, fence);
    }

    fn waitForFenceWith(self: BlitEncoder, comptime runtime: type, fence: Id) void {
        if (self.slot() != null)
            return runtime.msg(void, self.id, "waitForFence:beforeEncoderStages:", .{ fence, metal4.stage_blit });
        runtime.msg(void, self.id, "waitForFence:", .{fence});
    }

    pub fn fill(self: BlitEncoder, buffer: Buffer, offset: usize, size: usize, value: u8) void {
        // A single large fill can silently leave bytes above 4 GiB untouched on Apple GPUs.
        var remaining: types.Range = .{ .location = offset, .length = size };
        while (nextFill(&remaining)) |part| {
            if (self.slot()) |s| {
                s.fill(self.id, buffer.id, part.location, part.length, value);
            } else {
                objc.msg(void, self.id, "fillBuffer:range:value:", .{ buffer.id, part, value });
            }
        }
    }

    fn nextFill(remaining: *types.Range) ?types.Range {
        if (remaining.length == 0) return null;
        const part: types.Range = .{ .location = remaining.location, .length = @min(remaining.length, 1 << 30) };
        remaining.location += part.length;
        remaining.length -= part.length;
        return part;
    }

    pub fn end(self: BlitEncoder) void {
        objc.msg(void, self.id, "endEncoding", .{});
    }
};

pub const ComputeEncoder = struct {
    id: Id,
    m4: ?*metal4.Slot = null,

    /// The Metal 4 slot, a compile-time null where Metal 4 is not compiled in.
    inline fn slot(self: ComputeEncoder) ?*metal4.Slot {
        return if (comptime metal4.enabled) self.m4 else null;
    }

    pub fn deviceId(self: ComputeEncoder) Id {
        if (self.slot()) |s| return s.q.device;
        return objc.msg(Id, self.id, "device", .{});
    }

    pub fn setPipeline(self: ComputeEncoder, pipeline: Pipeline) void {
        objc.msg(void, self.id, "setComputePipelineState:", .{pipeline.id});
        if (self.slot()) |s| s.pipeline(pipeline.id);
    }

    pub fn setBuffer(self: ComputeEncoder, buffer: Buffer, offset: usize, index: usize) void {
        if (self.slot()) |s| return s.bind(buffer.id, offset, index);
        objc.msg(void, self.id, "setBuffer:offset:atIndex:", .{ buffer.id, offset, index });
    }

    /// Small constants copied into the command stream (at most 4 KB); on Metal 4 into the slot's constants pages.
    pub fn setBytes(self: ComputeEncoder, bytes: []const u8, index: usize) void {
        if (self.slot()) |s| return s.bytes(bytes, index);
        objc.msg(void, self.id, "setBytes:length:atIndex:", .{ bytes.ptr, bytes.len, index });
    }

    pub fn setValue(self: ComputeEncoder, value: anytype, index: usize) void {
        self.setBytes(std.mem.asBytes(&value), index);
    }

    pub fn setThreadgroupMemory(self: ComputeEncoder, len: usize, index: usize) void {
        objc.msg(void, self.id, "setThreadgroupMemoryLength:atIndex:", .{ len, index });
    }

    /// Whole threadgroups: `groups` of `threads` each.
    pub fn dispatchGroups(self: ComputeEncoder, groups: Size, threads: Size) void {
        objc.msg(void, self.id, "dispatchThreadgroups:threadsPerThreadgroup:", .{ groups, threads });
        if (self.slot()) |s| s.dispatched(self.id);
    }

    /// Whole threadgroups of `threads` each, their counts (3 u32) read from `args` at `offset` when the dispatch runs.
    pub fn dispatchIndirect(self: ComputeEncoder, args: Buffer, offset: usize, threads: Size) void {
        if (self.slot()) |s| return s.dispatchIndirect(self.id, args.id, offset, threads);
        objc.msg(void, self.id, "dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:", .{ args.id, offset, threads });
    }

    /// A grid of `grid` threads in groups of `threads` (edge groups may be partial), as MLX dispatches.
    pub fn dispatchThreads(self: ComputeEncoder, grid: Size, threads: Size) void {
        objc.msg(void, self.id, "dispatchThreads:threadsPerThreadgroup:", .{ grid, threads });
        if (self.slot()) |s| s.dispatched(self.id);
    }

    pub fn updateFence(self: ComputeEncoder, fence: Id) void {
        if (self.slot() != null)
            return objc.msg(void, self.id, "updateFence:afterEncoderStages:", .{ fence, metal4.stage_dispatch });
        objc.msg(void, self.id, "updateFence:", .{fence});
    }

    pub fn waitForFence(self: ComputeEncoder, fence: Id) void {
        self.waitForFenceWith(objc, fence);
    }

    fn waitForFenceWith(self: ComputeEncoder, comptime runtime: type, fence: Id) void {
        if (self.slot() != null)
            return runtime.msg(void, self.id, "waitForFence:beforeEncoderStages:", .{ fence, metal4.stage_dispatch });
        runtime.msg(void, self.id, "waitForFence:", .{fence});
    }

    /// Later dispatches see every buffer write before this point (concurrent encoders).
    pub fn barrier(self: ComputeEncoder) void {
        self.barrierWith(objc);
    }

    fn barrierWith(self: ComputeEncoder, comptime runtime: type) void {
        if (self.slot()) |s| return s.barrierWith(runtime, self.id);
        runtime.msg(void, self.id, "memoryBarrierWithScope:", .{types.BarrierScope.buffers});
    }

    /// While on, independent dispatches may overlap between barriers; Metal 3 keeps its order.
    pub fn overlap(self: ComputeEncoder, on: bool) void {
        self.overlapWith(objc, on);
    }

    fn overlapWith(self: ComputeEncoder, comptime runtime: type, on: bool) void {
        const s = self.slot() orelse return self.barrierWith(runtime);
        s.held = false;
        s.barrierWith(runtime, self.id);
        s.held = on;
    }

    /// Declare a resource used through indirect commands or argument buffers (on Metal 4: it joins the residency set).
    pub fn useResource(self: ComputeEncoder, buffer: Buffer, usage: usize) void {
        if (self.slot()) |s| {
            _ = s.q.address(buffer.id);
            return;
        }
        objc.msg(void, self.id, "useResource:usage:", .{ buffer.id, usage });
    }

    /// Declare several resources in one call (useResources:count:usage:).
    pub fn useResources(self: ComputeEncoder, ids: []const objc.Id, usage: usize) void {
        if (ids.len == 0) return;
        if (self.slot()) |s| {
            for (ids) |id| _ = s.q.address(id);
            return;
        }
        objc.msg(void, self.id, "useResources:count:usage:", .{ ids.ptr, ids.len, usage });
    }

    pub fn execute(self: ComputeEncoder, icb: IndirectCommandBuffer, first: usize, count: usize) void {
        objc.msg(void, self.id, "executeCommandsInBuffer:withRange:", .{ icb.id, types.Range{ .location = first, .length = count } });
        if (self.slot()) |s| s.dispatched(self.id);
    }

    pub fn end(self: ComputeEncoder) void {
        if (self.slot()) |s| s.ending(self.id);
        objc.msg(void, self.id, "endEncoding", .{});
    }

    /// The command buffer this encoder was opened from, for the event ops a seam encodes BETWEEN encoders.
    pub fn commandBuffer(self: ComputeEncoder) CommandBuffer {
        if (self.slot()) |s| return CommandBuffer.of(s);
        return .{ .id = objc.msg(Id, self.id, "commandBuffer", .{}) };
    }

    /// Whether this encoder dispatches serially or concurrently: a seam reopens it in the same mode.
    pub fn dispatchType(self: ComputeEncoder) types.DispatchType {
        if (self.slot()) |s| return if (s.serial) .serial else .concurrent;
        return @fromBackingInt(@intCast(objc.msg(usize, self.id, "dispatchType", .{})));
    }
};

test "Metal submission: target and draft dispatches keep their order across fences" {
    try @import("command_recording_test.zig").check(ComputeEncoder, BlitEncoder);
}

test "Metal submission stages: Metal 4 compute waits before dispatch and blit waits before blit" {
    const Fake = struct {
        const Call = struct { target: usize, selector: []const u8, fence: usize, stages: ?usize };
        var calls: [4]Call = undefined;
        var len: usize = 0;

        fn msg(comptime Ret: type, target: anytype, comptime name: [:0]const u8, args: anytype) Ret {
            comptime std.debug.assert(Ret == void);
            calls[len] = .{
                .target = @intFromPtr(target),
                .selector = name,
                .fence = @intFromPtr(args[0]),
                .stages = if (args.len == 2) args[1] else null,
            };
            len += 1;
        }
    };
    var enc_obj: u8 = 0;
    var fence_obj: u8 = 0;
    const enc_id: Id = @ptrCast(&enc_obj);
    const fence_id: Id = @ptrCast(&fence_obj);
    var slot: metal4.Slot = undefined;
    Fake.len = 0;
    (ComputeEncoder{ .id = enc_id }).waitForFenceWith(Fake, fence_id);
    (BlitEncoder{ .id = enc_id }).waitForFenceWith(Fake, fence_id);
    (ComputeEncoder{ .id = enc_id, .m4 = &slot }).waitForFenceWith(Fake, fence_id);
    (BlitEncoder{ .id = enc_id, .m4 = &slot }).waitForFenceWith(Fake, fence_id);
    try std.testing.expectEqual(@as(usize, 4), Fake.len);
    for (Fake.calls[0..2]) |call| {
        try std.testing.expectEqual(@intFromPtr(enc_id), call.target);
        try std.testing.expectEqualStrings("waitForFence:", call.selector);
        try std.testing.expectEqual(@intFromPtr(fence_id), call.fence);
        try std.testing.expectEqual(@as(?usize, null), call.stages);
    }
    try std.testing.expectEqualStrings("waitForFence:beforeEncoderStages:", Fake.calls[2].selector);
    try std.testing.expectEqual(@as(?usize, metal4.stage_dispatch), Fake.calls[2].stages);
    try std.testing.expectEqualStrings("waitForFence:beforeEncoderStages:", Fake.calls[3].selector);
    try std.testing.expectEqual(@as(?usize, metal4.stage_blit), Fake.calls[3].stages);
}

test "Metal submission stages: overlap holds Metal 4 barriers and orders Metal 3" {
    const Fake = struct {
        var names: [8][]const u8 = undefined;
        var len: usize = 0;

        pub fn msg(comptime Ret: type, _: anytype, comptime name: [:0]const u8, _: anytype) Ret {
            comptime std.debug.assert(Ret == void);
            names[len] = name;
            len += 1;
        }
    };
    var enc_obj: u8 = 0;
    const enc_id: Id = @ptrCast(&enc_obj);
    var state: metal4.State = .{ .device = enc_id, .queue = enc_id, .event = enc_id, .residency = .{ .sets = @splat(enc_id) }, .table = undefined };
    var slot: metal4.Slot = .{ .q = &state, .cb = enc_id, .allocator = enc_id, .table = enc_id, .block = undefined };
    slot.serial = true;
    slot.dirty = true;
    const m4_enc: ComputeEncoder = .{ .id = enc_id, .m4 = &slot };
    Fake.len = 0;
    m4_enc.overlapWith(Fake, true);
    slot.dirty = true;
    m4_enc.barrierWith(Fake);
    try std.testing.expect(slot.held and slot.dirty);
    try std.testing.expectEqual(@as(usize, 1), Fake.len);
    m4_enc.overlapWith(Fake, false);
    try std.testing.expect(!slot.held and !slot.dirty);
    try std.testing.expectEqual(@as(usize, 2), Fake.len);
    for (Fake.names[0..2]) |n| try std.testing.expectEqualStrings("barrierAfterEncoderStages:beforeEncoderStages:visibilityOptions:", n);
    Fake.len = 0;
    (ComputeEncoder{ .id = enc_id }).overlapWith(Fake, true);
    (ComputeEncoder{ .id = enc_id }).overlapWith(Fake, false);
    try std.testing.expectEqual(@as(usize, 2), Fake.len);
    for (Fake.names[0..2]) |n| try std.testing.expectEqualStrings("memoryBarrierWithScope:", n);
}

test "Metal wait: the bound counts awake time, not time the Mac slept" {
    if (!@import("builtin").os.tag.isDarwin()) return error.SkipZigTest;
    // CLOCK_MONOTONIC would add every second this Mac slept since boot: a sleep mid-wait would read as a hung GPU.
    var t: sys.c.timespec = undefined;
    _ = sys.c.clock_gettime(sys.c.CLOCK.UPTIME_RAW, &t);
    const up = @as(u64, @intCast(t.sec)) * 1000 + @as(u64, @intCast(t.nsec)) / 1_000_000;
    const awake = awakeMs();
    try std.testing.expect(awake >= up and awake - up < 1000);
}

test "Metal blit fills cover long buffers and high offsets without wrapping" {
    const gib: usize = 1 << 30;
    const offset: usize = gib * 5 + 16;
    for ([_]usize{ 0, 1, gib - 1, gib, gib + 1, 25 * gib + 123456 }) |length| {
        var remaining: types.Range = .{ .location = offset, .length = length };
        var covered: usize = 0;
        while (BlitEncoder.nextFill(&remaining)) |part| {
            try std.testing.expectEqual(offset + covered, part.location);
            try std.testing.expect(part.length > 0 and part.length <= gib);
            covered += part.length;
        }
        try std.testing.expectEqual(length, covered);
    }
}

test "metal 4 command buffer: the constants budget is 32 pages of 256 KiB" {
    try std.testing.expectEqual(@as(usize, 256) << 10, metal4.page_bytes);
    try std.testing.expectEqual(@as(usize, 32), metal4.max_pages);
    try std.testing.expectEqual(@as(usize, 8192) << 10, metal4.max_pages * metal4.page_bytes);
}
