//! Direct CUDA IPC P2P all-gather and rank-order FP32 all-reduce for 2 or 4 single-host Volta (sm_70) GPUs.
const std = @import("std");
const builtin = @import("builtin");
const platform = @import("sys");
const abi = @import("abi.zig");
const Driver = @import("driver.zig").Driver;
const memory = @import("memory.zig");
const Module = @import("module.zig").Module;
const Function = @import("module.zig").Function;
const launch = @import("launch.zig");
const Stream = @import("stream.zig").Stream;
const kernels = @import("kernels.zig");

pub const max_world: usize = 4;
pub const max_blocks: u32 = 8;
pub const flag_stride: usize = 128;
pub const threads: u32 = 256;
pub const default_max_bytes: usize = 2 << 20; // 2 MiB per rank: 12 MiB inbox at TP=4

const ipc_lazy_peer: c_uint = 1; // CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS
const ctrl_words: usize = 8;

/// CUipcMemHandle: 64 opaque bytes.
pub const IpcHandle = extern struct { reserved: [64]u8 };

/// Matches tf_p2p::Args in zig/kernels/cuda/p2p_collective.cu.
pub const KernelArgs = extern struct {
    in: abi.DevicePtr,
    out: abi.DevicePtr,
    inbox: [max_world]abi.DevicePtr,
    state: abi.DevicePtr,
    ctrl: abi.DevicePtr,
    slot_bytes: u64,
    flags_off: u64,
    timeout_ns: u64,
    packs: u32,
    rank: u32,
    world: u32,
    pad: u32 = 0,
};

comptime {
    std.debug.assert(@sizeOf(KernelArgs) == 104);
    std.debug.assert(@offsetOf(KernelArgs, "inbox") == 16);
    std.debug.assert(@offsetOf(KernelArgs, "state") == 48);
    std.debug.assert(@offsetOf(KernelArgs, "slot_bytes") == 64);
    std.debug.assert(@offsetOf(KernelArgs, "packs") == 88);
}

const IpcApi = struct {
    lib: platform.DynLib,
    get: *const fn (*IpcHandle, abi.DevicePtr) callconv(.c) abi.Result,
    open: *const fn (*abi.DevicePtr, IpcHandle, c_uint) callconv(.c) abi.Result,
    close: *const fn (abi.DevicePtr) callconv(.c) abi.Result,

    fn load() ?IpcApi {
        if (builtin.os.tag == .windows) return null;
        var lib = platform.DynLib.open(platform.cuda_driver) catch return null;
        const get = lib.lookup(@FieldType(IpcApi, "get"), "cuIpcGetMemHandle") orelse {
            lib.close();
            return null;
        };
        const open = lib.lookup(@FieldType(IpcApi, "open"), "cuIpcOpenMemHandle_v2") orelse
            lib.lookup(@FieldType(IpcApi, "open"), "cuIpcOpenMemHandle") orelse {
            lib.close();
            return null;
        };
        const close = lib.lookup(@FieldType(IpcApi, "close"), "cuIpcCloseMemHandle") orelse {
            lib.close();
            return null;
        };
        return .{ .lib = lib, .get = get, .open = open, .close = close };
    }
};

const Blob = extern struct {
    ok: u32,
    pad: u32 = 0,
    slot_bytes: u64,
    handle: IpcHandle,
};

pub fn alignSlot(bytes: usize) usize {
    return (bytes + 255) & ~@as(usize, 255);
}

pub fn flagsOffset(world: usize, slot_bytes: usize) usize {
    return 2 * (world - 1) * slot_bytes;
}

pub fn inboxBytes(world: usize, slot_bytes: usize) usize {
    return flagsOffset(world, slot_bytes) + 2 * (world - 1) * @as(usize, max_blocks) * flag_stride;
}

/// Deterministic CTA grid for a `bytes` payload (identical on every rank).
pub fn blocksFor(bytes: usize) u32 {
    if (bytes <= 16 * 1024) return 1;
    if (bytes <= 64 * 1024) return 2;
    if (bytes <= 256 * 1024) return 4;
    return max_blocks;
}

/// Automatic CUDA IPC P2P is qualified only on single-host Volta (sm_70) TP=2/TP=4 topologies.
pub fn eligible(sm: u32, world: usize, rank: usize, max_bytes: usize) bool {
    return sm == 70 and (world == 2 or world == 4) and rank < world and max_bytes >= 64;
}

const LocalState = struct {
    ipc: ?IpcApi = null,
    mod: ?Module = null,
    own: ?memory.DeviceBuffer = null,
    state: ?memory.DeviceBuffer = null,
    ctrl: ?memory.HostBuffer = null,

    fn deinit(l: *LocalState) void {
        if (l.ctrl) |*b| {
            b.free();
            l.ctrl = null;
        }
        if (l.state) |*b| {
            b.free();
            l.state = null;
        }
        if (l.own) |*b| {
            b.free();
            l.own = null;
        }
        if (l.mod) |*m| {
            m.unload();
            l.mod = null;
        }
        if (l.ipc) |*i| {
            i.lib.close();
            l.ipc = null;
        }
    }
};

pub const Group = struct {
    gpa: std.mem.Allocator,
    d: *const Driver,
    ipc: IpcApi,
    module: Module,
    gather_fn: Function,
    sum_fn: Function,
    own_inbox: memory.DeviceBuffer,
    state: memory.DeviceBuffer,
    ctrl: memory.HostBuffer,
    ctrl_dev: abi.DevicePtr,
    inbox: [max_world]abi.DevicePtr = @splat(0),
    slot_bytes: usize,
    flags_off: usize,
    timeout_ns: u64,
    rank: u32,
    world: u32,

    /// Open Volta CUDA IPC P2P across `group` (sm_70, world 2 or 4); null if ineligible or a peer fails.
    pub fn initOver(
        gpa: std.mem.Allocator,
        d: *const Driver,
        sm: u32,
        group: anytype,
        stream: Stream,
        max_bytes: usize,
        timeout_ms: u64,
    ) !?*Group {
        const world: usize = group.world;
        const rank: usize = group.rank;
        if (try @import("peer_fabric_policy.zig").forceHost()) return null;
        if (!kernels.available or kernels.p2p_collective.len == 0 or !eligible(sm, world, rank, max_bytes)) {
            return null;
        }
        const slot_bytes = alignSlot(max_bytes);
        const foff = flagsOffset(world, slot_bytes);
        const total = inboxBytes(world, slot_bytes);

        var local: LocalState = .{};
        var owned = true;
        defer if (owned) local.deinit();

        var gather_fn: Function = undefined;
        var sum_fn: Function = undefined;
        var ctrl_dev: abi.DevicePtr = 0;

        var mine: Blob = std.mem.zeroes(Blob);
        const local_ok = blk: {
            local.ipc = IpcApi.load();
            const ipc = local.ipc orelse break :blk false;
            local.mod = Module.load(d, kernels.p2p_collective) catch break :blk false;
            gather_fn = local.mod.?.function("tf_p2p_gather") catch break :blk false;
            sum_fn = local.mod.?.function("tf_p2p_sum_f32") catch break :blk false;
            local.own = memory.DeviceBuffer.alloc(d, total) catch break :blk false;
            d.check(d.api.cuMemsetD8_v2(local.own.?.ptr, 0, total), "cuMemsetD8 (p2p inbox)") catch break :blk false;
            local.state = memory.DeviceBuffer.alloc(d, 16) catch break :blk false;
            d.check(d.api.cuMemsetD8_v2(local.state.?.ptr, 0, 16), "cuMemsetD8 (p2p state)") catch break :blk false;
            local.ctrl = memory.HostBuffer.allocMapped(d, ctrl_words * 4) catch break :blk false;
            @memset(local.ctrl.?.bytes, 0);
            d.check(d.api.cuMemHostGetDevicePointer_v2(&ctrl_dev, local.ctrl.?.bytes.ptr, 0), "cuMemHostGetDevicePointer") catch break :blk false;
            // Ensure inbox and state zeroes are globally visible before exporting the IPC handle.
            d.check(d.api.cuCtxSynchronize(), "cuCtxSynchronize") catch break :blk false;
            if (ipc.get(&mine.handle, local.own.?.ptr) != abi.success) break :blk false;
            mine.ok = 1;
            mine.slot_bytes = slot_bytes;
            break :blk true;
        };

        var all_blobs: [max_world]Blob = undefined;
        const blobs = all_blobs[0..world];
        try group.gatherHost(Blob, d, stream, mine, blobs);

        var every_local = local_ok;
        for (blobs) |b| if (b.ok == 0 or b.slot_bytes != slot_bytes) {
            every_local = false;
        };
        if (!every_local) return null;

        const g = try gpa.create(Group);
        g.* = .{
            .gpa = gpa,
            .d = d,
            .ipc = local.ipc.?,
            .module = local.mod.?,
            .gather_fn = gather_fn,
            .sum_fn = sum_fn,
            .own_inbox = local.own.?,
            .state = local.state.?,
            .ctrl = local.ctrl.?,
            .ctrl_dev = ctrl_dev,
            .slot_bytes = slot_bytes,
            .flags_off = foff,
            .timeout_ns = @as(u64, timeout_ms) * std.time.ns_per_ms,
            .rank = @intCast(rank),
            .world = @intCast(world),
        };
        owned = false;
        var keep_group = false;
        defer if (!keep_group) g.deinit();

        g.inbox[rank] = g.own_inbox.ptr;

        var opened_all = true;
        for (0..world) |r| {
            if (r == rank) continue;
            if (g.ipc.open(&g.inbox[r], blobs[r].handle, ipc_lazy_peer) != abi.success) {
                g.inbox[r] = 0;
                opened_all = false;
                break;
            }
        }
        var open_votes: [max_world]u32 = undefined;
        try group.gatherHost(u32, d, stream, @intFromBool(opened_all), open_votes[0..world]);
        if (!opened_all or std.mem.indexOfScalar(u32, open_votes[0..world], 0) != null) return null;

        // Verify gather and FP32 sum against live NCCL and ascending rank order before enabling P2P.
        const probe_ok: u32 = if (g.probe(group, stream)) 1 else 0;
        var probe_votes: [max_world]u32 = undefined;
        try group.gatherHost(u32, d, stream, probe_ok, probe_votes[0..world]);
        if (probe_ok == 0 or std.mem.indexOfScalar(u32, probe_votes[0..world], 0) != null) return null;

        keep_group = true;
        if (rank == 0) {
            std.log.info("flashnext: direct CUDA IPC P2P collective active ({d} ranks, up to {d} KiB/rank)", .{ world, slot_bytes >> 10 });
        }
        return g;
    }

    fn probe(g: *Group, group: anytype, stream: Stream) bool {
        const elems: usize = 16; // 64 bytes = 4 uint4 packs
        const shard_bytes: usize = elems * 4;
        var in_buf = memory.DeviceBuffer.alloc(g.d, shard_bytes) catch return false;
        defer in_buf.free();
        var p2p_out = memory.DeviceBuffer.alloc(g.d, shard_bytes * g.world) catch return false;
        defer p2p_out.free();
        var nccl_out = memory.DeviceBuffer.alloc(g.d, shard_bytes * g.world) catch return false;
        defer nccl_out.free();
        var nccl_sum = memory.DeviceBuffer.alloc(g.d, shard_bytes) catch return false;
        defer nccl_sum.free();

        // 1. Gather qualification: fractional and signed-zero payloads must match live NCCL byte-for-byte.
        var mine: [elems]f32 = undefined;
        for (&mine, 0..) |*v, i| {
            if (g.rank == 0 and i == 1) {
                v.* = -0.0;
            } else {
                const sign: f32 = if ((i & 1) == 0) 1.0 else -1.0;
                v.* = sign * (@as(f32, @floatFromInt((g.rank + 1) * 13 + i)) / 7.0);
            }
        }
        in_buf.uploadAsync(0, std.mem.sliceAsBytes(&mine), stream.handle) catch return false;
        g.gather(stream, in_buf.ptr, p2p_out.ptr, shard_bytes) catch return false;
        stream.synchronize() catch return false;
        g.check() catch return false;
        group.ncclGatherF32(stream, in_buf.ptr, nccl_out.ptr, elems) catch return false;
        var got_p2p: [max_world * elems]f32 = undefined;
        var got_nccl: [max_world * elems]f32 = undefined;
        const all_bytes = g.world * shard_bytes;
        p2p_out.download(0, std.mem.sliceAsBytes(&got_p2p)[0..all_bytes]) catch return false;
        nccl_out.download(0, std.mem.sliceAsBytes(&got_nccl)[0..all_bytes]) catch return false;
        if (!std.mem.eql(u8, std.mem.sliceAsBytes(&got_p2p)[0..all_bytes], std.mem.sliceAsBytes(&got_nccl)[0..all_bytes])) return false;

        // 2. Disjoint-owner MoE sum qualification: one non-zero rank per element, peers +0.0f; must match NCCL.
        for (&mine, 0..) |*v, i| {
            if (i % g.world == g.rank) {
                const sign: f32 = if ((i & 2) == 0) 1.0 else -1.0;
                v.* = if (i == 0) -0.0 else sign * (@as(f32, @floatFromInt((g.rank + 1) * 29 + i * 3)) / 11.0);
            } else {
                v.* = 0.0;
            }
        }
        in_buf.uploadAsync(0, std.mem.sliceAsBytes(&mine), stream.handle) catch return false;
        nccl_sum.uploadAsync(0, std.mem.sliceAsBytes(&mine), stream.handle) catch return false;
        g.sumF32(stream, in_buf.ptr, shard_bytes) catch return false;
        stream.synchronize() catch return false;
        g.check() catch return false;
        group.ncclSumF32(stream, nccl_sum.ptr, elems) catch return false;
        var sum_p2p: [elems]f32 = undefined;
        var sum_nccl: [elems]f32 = undefined;
        in_buf.download(0, std.mem.sliceAsBytes(&sum_p2p)) catch return false;
        nccl_sum.download(0, std.mem.sliceAsBytes(&sum_nccl)) catch return false;
        if (!std.mem.eql(u8, std.mem.sliceAsBytes(&sum_p2p), std.mem.sliceAsBytes(&sum_nccl))) return false;

        // 3. Non-associative dense FP32 check: ascending rank order r0 + r1 + ... (and exact NCCL at TP=2).
        const order_vals = [max_world]f32{ 1.0, 1.0e-7, -1.0, 3.0e-7 };
        const stress_vals = [max_world]f32{ 1048576.0, -1047552.0, 0.5, 0.25 };
        for (&mine, 0..) |*v, i| v.* = if (i < 8) order_vals[g.rank] else stress_vals[g.rank];
        in_buf.uploadAsync(0, std.mem.sliceAsBytes(&mine), stream.handle) catch return false;
        if (g.world == 2) nccl_sum.uploadAsync(0, std.mem.sliceAsBytes(&mine), stream.handle) catch return false;
        g.sumF32(stream, in_buf.ptr, shard_bytes) catch return false;
        stream.synchronize() catch return false;
        g.check() catch return false;
        in_buf.download(0, std.mem.sliceAsBytes(&sum_p2p)) catch return false;
        for (0..elems) |i| {
            const src = if (i < 8) &order_vals else &stress_vals;
            var want: f32 = src[0];
            for (1..g.world) |r| want += src[r];
            if (@as(u32, @bitCast(sum_p2p[i])) != @as(u32, @bitCast(want))) return false;
        }
        if (g.world == 2) {
            group.ncclSumF32(stream, nccl_sum.ptr, elems) catch return false;
            nccl_sum.download(0, std.mem.sliceAsBytes(&sum_nccl)) catch return false;
            if (!std.mem.eql(u8, std.mem.sliceAsBytes(&sum_p2p), std.mem.sliceAsBytes(&sum_nccl))) return false;
        }
        return true;
    }

    pub fn fits(g: *const Group, bytes: usize) bool {
        return bytes > 0 and bytes <= g.slot_bytes and bytes % 16 == 0;
    }

    /// Signal GPU waiters to abort immediately if the peer link drops.
    pub fn abort(g: *Group) void {
        const words: [*]volatile u32 = @ptrCast(@alignCast(g.ctrl.bytes.ptr));
        words[0] = 1;
    }

    /// Host-visible check called from Collective.finish() after stream completion.
    pub fn check(g: *const Group) !void {
        const words: [*]const volatile u32 = @ptrCast(@alignCast(g.ctrl.bytes.ptr));
        if (words[1] != 0) {
            return if (words[5] == 1) error.RankDisconnected else error.RankTimeout;
        }
    }

    pub fn gather(g: *const Group, stream: Stream, local: u64, out: u64, bytes: usize) !void {
        if (!g.fits(bytes) or local % 16 != 0 or out % 16 != 0) return error.Misaligned;
        const ka = g.makeArgs(local, out, bytes);
        var a: launch.Args = .{};
        a.add(ka);
        try launch.launch(g.gather_fn, .{
            .grid = .{ .x = blocksFor(bytes), .y = 1, .z = 1 },
            .block = .{ .x = threads, .y = 1, .z = 1 },
        }, stream, &a);
    }

    pub fn sumF32(g: *const Group, stream: Stream, values: u64, bytes: usize) !void {
        if (!g.fits(bytes) or values % 16 != 0) return error.Misaligned;
        const ka = g.makeArgs(values, values, bytes);
        var a: launch.Args = .{};
        a.add(ka);
        try launch.launch(g.sum_fn, .{
            .grid = .{ .x = blocksFor(bytes), .y = 1, .z = 1 },
            .block = .{ .x = threads, .y = 1, .z = 1 },
        }, stream, &a);
    }

    fn makeArgs(g: *const Group, in_ptr: u64, out_ptr: u64, bytes: usize) KernelArgs {
        return .{
            .in = in_ptr,
            .out = out_ptr,
            .inbox = g.inbox,
            .state = g.state.ptr,
            .ctrl = g.ctrl_dev,
            .slot_bytes = g.slot_bytes,
            .flags_off = g.flags_off,
            .timeout_ns = g.timeout_ns,
            .packs = @intCast(bytes / 16),
            .rank = g.rank,
            .world = g.world,
        };
    }

    pub fn deinit(g: *Group) void {
        g.abort();
        _ = g.d.api.cuCtxSynchronize();
        for (&g.inbox, 0..) |*ptr, r| {
            if (r != g.rank and ptr.* != 0) {
                _ = g.ipc.close(ptr.*);
                ptr.* = 0;
            }
        }
        g.own_inbox.free();
        g.state.free();
        g.ctrl.free();
        g.module.unload();
        g.ipc.lib.close();
        g.gpa.destroy(g);
    }
};

test "p2p collective layout, grid sizing and ABI invariants" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 256), alignSlot(1));
    try t.expectEqual(@as(usize, 2 << 20), alignSlot(default_max_bytes));
    try t.expectEqual(@as(usize, 12 << 20), flagsOffset(4, 2 << 20));
    try t.expectEqual(@as(usize, (12 << 20) + 6 * 8 * 128), inboxBytes(4, 2 << 20));
    try t.expectEqual(@as(usize, 4 << 20), flagsOffset(2, 2 << 20));
    try t.expectEqual(@as(u32, 1), blocksFor(1280));
    try t.expectEqual(@as(u32, 1), blocksFor(16384));
    try t.expectEqual(@as(u32, 2), blocksFor(32768));
    try t.expectEqual(@as(u32, 4), blocksFor(112640));
    try t.expectEqual(@as(u32, 8), blocksFor(990000));
}

test "p2p collective restricts automatic IPC to Volta sm_70" {
    const t = std.testing;
    try t.expect(eligible(70, 2, 0, default_max_bytes));
    try t.expect(eligible(70, 4, 3, default_max_bytes));
    try t.expect(!eligible(70, 1, 0, default_max_bytes));
    try t.expect(!eligible(70, 3, 0, default_max_bytes));
    try t.expect(!eligible(70, 4, 4, default_max_bytes));
    try t.expect(!eligible(70, 2, 0, 32));
    for ([_]u32{ 80, 86, 89, 90, 120, 121 }) |sm| {
        try t.expect(!eligible(sm, 2, 0, default_max_bytes));
        try t.expect(!eligible(sm, 4, 0, default_max_bytes));
    }
    const DummyGroup = struct {
        world: usize = 4,
        rank: usize = 0,
        calls: usize = 0,
        pub fn gatherHost(self: *@This(), comptime _: type, _: *const Driver, _: Stream, _: anytype, _: anytype) !void {
            self.calls += 1;
        }
        pub fn ncclGatherF32(self: *@This(), _: Stream, _: u64, _: u64, _: usize) !void {
            self.calls += 1;
        }
        pub fn ncclSumF32(self: *@This(), _: Stream, _: u64, _: usize) !void {
            self.calls += 1;
        }
    };
    const env = @import("sys").env;
    defer _ = env.unsetenv("TF_CUDA_PEER_FORCE_HOST");
    _ = env.unsetenv("TF_CUDA_PEER_FORCE_HOST");
    var g: DummyGroup = .{};
    const fake_driver: *const Driver = @ptrFromInt(@alignOf(Driver));
    const fake_stream: Stream = .{ .d = fake_driver, .handle = null };
    for ([_]u32{ 80, 86, 89, 120, 121 }) |sm| {
        const res = try Group.initOver(t.allocator, fake_driver, sm, &g, fake_stream, default_max_bytes, 1000);
        try t.expect(res == null);
    }
    _ = env.setenv("TF_CUDA_PEER_FORCE_HOST", "1", 1);
    try t.expect((try Group.initOver(t.allocator, fake_driver, 70, &g, fake_stream, default_max_bytes, 1000)) == null);
    _ = env.setenv("TF_CUDA_PEER_FORCE_HOST", "invalid", 1);
    try t.expectError(error.InvalidEnvironment, Group.initOver(t.allocator, fake_driver, 70, &g, fake_stream, default_max_bytes, 1000));
    try t.expectEqual(@as(usize, 0), g.calls);
}

test "p2p collective LocalState deinit is safe on empty partial state" {
    var local: LocalState = .{};
    local.deinit();
    try std.testing.expect(local.ipc == null and local.mod == null and local.own == null and local.state == null and local.ctrl == null);
}
