//! Zero-RCCL lossless 2-rank intra-node HIP P2P IPC communicator (graph-capturable, exact native wire).

const std = @import("std");
const builtin = @import("builtin");
const abi = @import("../abi.zig");
const Args = @import("../args.zig").Args;
const collective = @import("../collective.zig");
const kernels = @import("../kernels.zig");
const link_mod = @import("link.zig");

pub const Error = error{ P2pUnavailable, P2pFailed };
pub const Dtype = collective.Dtype;

/// Size of one ping-pong receive slot (two slots allocated via finegrained device memory).
pub const slot_bytes: usize = 32 * 1024 * 1024;
/// Payload threshold below which collectives run in a single fused workgroup kernel.
pub const small_bytes: usize = 256 * 1024;
/// Uncached flag/epoch page size; offset 0 holds `local_flag`, offset 64 holds `dev_epoch`.
const flag_bytes: usize = 8192;
const epoch_offset: u64 = 64;

const hip_malloc_finegrained: c_uint = 0x1;
const hip_malloc_uncached: c_uint = 0x3;
const hip_ipc_lazy_peer: c_uint = 0x01;
const hip_err_peer_already_enabled: abi.Result = 704;

const IpcMemHandle = extern struct { reserved: [64]u8 };

const Offer = extern struct {
    magic: u32 = 0x50325031,
    ok: u32 = 0,
    device: i32 = -1,
    pad: u32 = 0,
    boot_id: [36]u8 = @splat(0),
    pci_bus_id: [32]u8 = @splat(0),
    recv_handle: IpcMemHandle = .{ .reserved = @splat(0) },
    flag_handle: IpcMemHandle = .{ .reserved = @splat(0) },
};

const Api = struct {
    hipGetDevice: *const fn (*c_int) callconv(.c) abi.Result,
    hipDeviceGetAttribute: *const fn (*c_int, c_int, c_int) callconv(.c) abi.Result,
    hipDeviceGetPCIBusId: *const fn ([*]u8, c_int, c_int) callconv(.c) abi.Result,
    hipDeviceCanAccessPeer: *const fn (*c_int, c_int, c_int) callconv(.c) abi.Result,
    hipDeviceEnablePeerAccess: *const fn (c_int, c_uint) callconv(.c) abi.Result,
    hipDeviceSynchronize: *const fn () callconv(.c) abi.Result,
    hipExtMallocWithFlags: *const fn (*abi.DevicePtr, usize, c_uint) callconv(.c) abi.Result,
    hipFree: *const fn (abi.DevicePtr) callconv(.c) abi.Result,
    hipMemset: *const fn (abi.DevicePtr, c_int, usize) callconv(.c) abi.Result,
    hipIpcGetMemHandle: *const fn (*IpcMemHandle, abi.DevicePtr) callconv(.c) abi.Result,
    hipIpcOpenMemHandle: *const fn (*abi.DevicePtr, IpcMemHandle, c_uint) callconv(.c) abi.Result,
    hipIpcCloseMemHandle: *const fn (abi.DevicePtr) callconv(.c) abi.Result,
    hipModuleLoadData: *const fn (*abi.Module, [*]const u8) callconv(.c) abi.Result,
    hipModuleUnload: *const fn (abi.Module) callconv(.c) abi.Result,
    hipModuleGetFunction: *const fn (*abi.Function, abi.Module, [*:0]const u8) callconv(.c) abi.Result,
    hipModuleLaunchKernel: *const fn (
        abi.Function,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        abi.Stream,
        ?[*]?*anyopaque,
        ?[*]?*anyopaque,
    ) callconv(.c) abi.Result,
};

const Fns = struct {
    allgather_small: abi.Function,
    allreduce_small: abi.Function,
    broadcast_small: abi.Function,
    push_bytes: abi.Function,
    sync_epoch: abi.Function,
    pull_bytes: abi.Function,
    reduce_large: abi.Function,
};

pub const Comm = struct {
    lib: @import("sys").DynLib,
    api: Api,
    mod: abi.Module,
    fns: Fns,
    local_recv: abi.DevicePtr,
    peer_recv: abi.DevicePtr,
    local_flag: abi.DevicePtr,
    peer_flag: abi.DevicePtr,
    rank: usize,
    world: usize,

    /// Open a 2-rank intra-node HIP P2P IPC communicator via symmetric two-phase agreement, or null for RCCL.
    pub fn tryOpen(link: *const link_mod.Link, rank: usize, world: usize) ?Comm {
        if (builtin.os.tag != .linux or world != 2 or rank >= world) return null;
        const img = kernels.images[@backingInt(kernels.Group.p2p_comm)];
        if (img.len == 0 or @intFromPtr(img.ptr) % 8 != 0) return null;

        var offer: Offer = .{};
        var state = prepareLocal(&offer);
        var peer: Offer = std.mem.zeroes(Offer);
        link.exchangeBytes(std.mem.asBytes(&offer), std.mem.asBytes(&peer)) catch {
            if (state) |*st| st.deinitLocal();
            return null;
        };

        var opened: ?Comm = null;
        if (state) |*st| {
            if (offer.ok == 1 and peer.ok == 1 and peer.magic == offer.magic and
                std.mem.eql(u8, &offer.boot_id, &peer.boot_id) and
                !std.mem.eql(u8, &offer.pci_bus_id, &peer.pci_bus_id))
            {
                opened = attachPeer(st, offer.device, peer, rank, img);
            }
            if (opened == null) st.deinitLocal();
        }

        const my_ready: u32 = if (opened != null) 1 else 0;
        var peer_ready: u32 = 0;
        link.exchangeBytes(std.mem.asBytes(&my_ready), std.mem.asBytes(&peer_ready)) catch {
            if (opened) |*c| c.deinit();
            return null;
        };
        if (my_ready == 1 and peer_ready == 1) {
            if (rank == 0) std.log.info(
                "hip: intra-node P2P IPC communicator active (world=2, lossless, graph-capturable)",
                .{},
            );
            return opened.?;
        }
        if (opened) |*c| c.deinit();
        return null;
    }

    fn releaseDevice(c: *Comm) void {
        _ = c.api.hipDeviceSynchronize();
        _ = c.api.hipIpcCloseMemHandle(c.peer_flag);
        _ = c.api.hipIpcCloseMemHandle(c.peer_recv);
        _ = c.api.hipModuleUnload(c.mod);
        _ = c.api.hipFree(c.local_flag);
        _ = c.api.hipFree(c.local_recv);
    }

    pub fn deinit(c: *Comm) void {
        c.releaseDevice();
        c.lib.close();
        c.* = undefined;
    }

    fn localRecvAddr(c: *const Comm) u64 {
        return @intFromPtr(c.local_recv);
    }

    fn peerRecvAddr(c: *const Comm) u64 {
        return @intFromPtr(c.peer_recv);
    }

    fn localFlagAddr(c: *const Comm) u64 {
        return @intFromPtr(c.local_flag);
    }

    fn peerFlagAddr(c: *const Comm) u64 {
        return @intFromPtr(c.peer_flag);
    }

    fn devEpochAddr(c: *const Comm) u64 {
        return @intFromPtr(c.local_flag) + epoch_offset;
    }

    fn launch(c: *const Comm, f: abi.Function, grid_x: u32, block_x: u32, stream: abi.Stream, args: *Args) Error!void {
        if (c.api.hipModuleLaunchKernel(f, grid_x, 1, 1, block_x, 1, 1, 0, stream, args.pointers(), null) != 0)
            return error.P2pFailed;
    }

    fn largeBlocks(bytes: usize) u32 {
        const blocks = (bytes + 4095) / 4096;
        return @intCast(@max(@as(usize, 1), @min(blocks, 64)));
    }

    fn pushBytes(c: *const Comm, send: u64, local_dst: u64, bytes: usize, stream: abi.Stream) Error!void {
        var a: Args = .{};
        a.add(send) catch return error.P2pFailed;
        a.add(c.peerRecvAddr()) catch return error.P2pFailed;
        a.add(local_dst) catch return error.P2pFailed;
        a.add(c.devEpochAddr()) catch return error.P2pFailed;
        a.add(slot_bytes) catch return error.P2pFailed;
        a.add(bytes) catch return error.P2pFailed;
        try c.launch(c.fns.push_bytes, largeBlocks(bytes), 256, stream, &a);
    }

    fn syncEpoch(c: *const Comm, stream: abi.Stream) Error!void {
        var a: Args = .{};
        a.add(c.peerFlagAddr()) catch return error.P2pFailed;
        a.add(c.localFlagAddr()) catch return error.P2pFailed;
        a.add(c.devEpochAddr()) catch return error.P2pFailed;
        try c.launch(c.fns.sync_epoch, 1, 32, stream, &a);
    }

    fn pullBytes(c: *const Comm, dst: u64, bytes: usize, stream: abi.Stream) Error!void {
        var a: Args = .{};
        a.add(c.localRecvAddr()) catch return error.P2pFailed;
        a.add(dst) catch return error.P2pFailed;
        a.add(c.devEpochAddr()) catch return error.P2pFailed;
        a.add(slot_bytes) catch return error.P2pFailed;
        a.add(bytes) catch return error.P2pFailed;
        try c.launch(c.fns.pull_bytes, largeBlocks(bytes), 256, stream, &a);
    }

    /// `recv` = the ranks' `send` summed in deterministic rank-0-first order, `n` elements of `dtype`.
    pub fn allReduce(c: *const Comm, send: u64, recv: u64, n: usize, dtype: Dtype, stream: abi.Stream) Error!void {
        if (stream == @import("../launches/util.zig").counting or n == 0) return;
        const eb = elemBytes(dtype);
        const total_bytes = std.math.mul(usize, n, eb) catch return error.P2pFailed;
        if (total_bytes <= small_bytes) {
            var a: Args = .{};
            a.add(send) catch return error.P2pFailed;
            a.add(recv) catch return error.P2pFailed;
            a.add(c.peerRecvAddr()) catch return error.P2pFailed;
            a.add(c.localRecvAddr()) catch return error.P2pFailed;
            a.add(c.peerFlagAddr()) catch return error.P2pFailed;
            a.add(c.localFlagAddr()) catch return error.P2pFailed;
            a.add(c.devEpochAddr()) catch return error.P2pFailed;
            a.add(@as(u32, @intCast(c.rank))) catch return error.P2pFailed;
            a.add(@as(c_int, @backingInt(dtype))) catch return error.P2pFailed;
            a.add(slot_bytes) catch return error.P2pFailed;
            a.add(n) catch return error.P2pFailed;
            a.add(total_bytes) catch return error.P2pFailed;
            return c.launch(c.fns.allreduce_small, 1, 256, stream, &a);
        }
        const chunk_elems = slot_bytes / eb;
        var off: usize = 0;
        while (off < n) {
            const cnt = @min(n - off, chunk_elems);
            const bytes = cnt * eb;
            const boff: u64 = @intCast(off * eb);
            try c.pushBytes(send + boff, 0, bytes, stream);
            try c.syncEpoch(stream);
            var a: Args = .{};
            a.add(send + boff) catch return error.P2pFailed;
            a.add(c.localRecvAddr()) catch return error.P2pFailed;
            a.add(recv + boff) catch return error.P2pFailed;
            a.add(c.devEpochAddr()) catch return error.P2pFailed;
            a.add(@as(u32, @intCast(c.rank))) catch return error.P2pFailed;
            a.add(@as(c_int, @backingInt(dtype))) catch return error.P2pFailed;
            a.add(slot_bytes) catch return error.P2pFailed;
            a.add(cnt) catch return error.P2pFailed;
            try c.launch(c.fns.reduce_large, largeBlocks(bytes), 256, stream, &a);
            off += cnt;
        }
    }

    /// `recv` (world * n values) = rank 0's `send` followed by rank 1's `send`.
    pub fn allGather(c: *const Comm, send: u64, recv: u64, n: usize, dtype: Dtype, stream: abi.Stream) Error!void {
        if (stream == @import("../launches/util.zig").counting or n == 0) return;
        const eb = elemBytes(dtype);
        const total_bytes = std.math.mul(usize, n, eb) catch return error.P2pFailed;
        if (total_bytes <= small_bytes) {
            var a: Args = .{};
            a.add(send) catch return error.P2pFailed;
            a.add(recv) catch return error.P2pFailed;
            a.add(c.peerRecvAddr()) catch return error.P2pFailed;
            a.add(c.localRecvAddr()) catch return error.P2pFailed;
            a.add(c.peerFlagAddr()) catch return error.P2pFailed;
            a.add(c.localFlagAddr()) catch return error.P2pFailed;
            a.add(c.devEpochAddr()) catch return error.P2pFailed;
            a.add(@as(u32, @intCast(c.rank))) catch return error.P2pFailed;
            a.add(slot_bytes) catch return error.P2pFailed;
            a.add(total_bytes) catch return error.P2pFailed;
            return c.launch(c.fns.allgather_small, 1, 256, stream, &a);
        }
        const my_base = recv + @as(u64, @intCast(c.rank)) * @as(u64, @intCast(total_bytes));
        const peer_base = recv + @as(u64, @intCast(1 - c.rank)) * @as(u64, @intCast(total_bytes));
        var off: usize = 0;
        while (off < total_bytes) {
            const bytes = @min(total_bytes - off, slot_bytes);
            const boff: u64 = @intCast(off);
            try c.pushBytes(send + boff, my_base + boff, bytes, stream);
            try c.syncEpoch(stream);
            try c.pullBytes(peer_base + boff, bytes, stream);
            off += bytes;
        }
    }

    /// `root`'s `send` into every rank's `recv`, `n` elements of `dtype`.
    pub fn broadcast(c: *const Comm, send: u64, recv: u64, n: usize, dtype: Dtype, root: usize, stream: abi.Stream) Error!void {
        if (stream == @import("../launches/util.zig").counting or n == 0) return;
        if (root >= c.world) return error.P2pFailed;
        const eb = elemBytes(dtype);
        const total_bytes = std.math.mul(usize, n, eb) catch return error.P2pFailed;
        if (total_bytes <= small_bytes) {
            var a: Args = .{};
            a.add(send) catch return error.P2pFailed;
            a.add(recv) catch return error.P2pFailed;
            a.add(c.peerRecvAddr()) catch return error.P2pFailed;
            a.add(c.localRecvAddr()) catch return error.P2pFailed;
            a.add(c.peerFlagAddr()) catch return error.P2pFailed;
            a.add(c.localFlagAddr()) catch return error.P2pFailed;
            a.add(c.devEpochAddr()) catch return error.P2pFailed;
            a.add(@as(u32, @intCast(c.rank))) catch return error.P2pFailed;
            a.add(@as(u32, @intCast(root))) catch return error.P2pFailed;
            a.add(slot_bytes) catch return error.P2pFailed;
            a.add(total_bytes) catch return error.P2pFailed;
            return c.launch(c.fns.broadcast_small, 1, 256, stream, &a);
        }
        var off: usize = 0;
        while (off < total_bytes) {
            const bytes = @min(total_bytes - off, slot_bytes);
            const boff: u64 = @intCast(off);
            if (c.rank == root) {
                try c.pushBytes(send + boff, recv + boff, bytes, stream);
                try c.syncEpoch(stream);
            } else {
                try c.syncEpoch(stream);
                try c.pullBytes(recv + boff, bytes, stream);
            }
            off += bytes;
        }
    }
};

const LocalState = struct {
    lib: @import("sys").DynLib,
    api: Api,
    local_recv: abi.DevicePtr,
    local_flag: abi.DevicePtr,

    fn deinitLocal(st: *LocalState) void {
        _ = st.api.hipFree(st.local_flag);
        _ = st.api.hipFree(st.local_recv);
        st.lib.close();
    }
};

fn openHipApi() ?struct { @import("sys").DynLib, Api } {
    var lib = @import("sys").DynLib.open("libamdhip64.so") catch return null;
    var api: Api = undefined;
    const info = @typeInfo(Api).@"struct";
    inline for (info.field_names, info.field_types) |name, T| {
        @field(api, name) = lib.lookup(T, name) orelse {
            lib.close();
            return null;
        };
    }
    return .{ lib, api };
}

fn readBootId(out: *[36]u8) bool {
    const posix = @import("sys").posix;
    const fd_rc = posix.system.open("/proc/sys/kernel/random/boot_id", .{ .ACCMODE = .RDONLY }, @as(posix.mode_t, 0));
    if (posix.errno(fd_rc) != .SUCCESS) return false;
    const fd: posix.fd_t = @intCast(fd_rc);
    defer _ = posix.system.close(fd);
    var at: usize = 0;
    while (at < out.len) {
        const rc = posix.system.read(fd, out[at..].ptr, out.len - at);
        if (posix.errno(rc) != .SUCCESS or rc <= 0) return false;
        at += @intCast(rc);
    }
    return true;
}

fn zeroAndExport(api: Api, local_recv: abi.DevicePtr, local_flag: abi.DevicePtr, offer: *Offer) bool {
    if (api.hipMemset(local_recv, 0, 2 * slot_bytes) != 0) return false;
    if (api.hipMemset(local_flag, 0, flag_bytes) != 0) return false;
    if (api.hipDeviceSynchronize() != 0) return false;
    return api.hipIpcGetMemHandle(&offer.recv_handle, local_recv) == 0 and
        api.hipIpcGetMemHandle(&offer.flag_handle, local_flag) == 0;
}

fn prepareLocal(offer: *Offer) ?LocalState {
    if (!readBootId(&offer.boot_id)) return null;
    var lib, const api = openHipApi() orelse return null;
    var dev: c_int = -1;
    if (api.hipGetDevice(&dev) != 0 or dev < 0) {
        lib.close();
        return null;
    }
    var warp: c_int = 0;
    if (api.hipDeviceGetAttribute(&warp, @backingInt(abi.DeviceAttribute.warp_size), dev) != 0 or warp != 32) {
        lib.close();
        return null;
    }
    if (api.hipDeviceGetPCIBusId(&offer.pci_bus_id, @intCast(offer.pci_bus_id.len), dev) != 0) {
        lib.close();
        return null;
    }
    var local_recv: abi.DevicePtr = null;
    if (api.hipExtMallocWithFlags(&local_recv, 2 * slot_bytes, hip_malloc_finegrained) != 0 or local_recv == null) {
        lib.close();
        return null;
    }
    var local_flag: abi.DevicePtr = null;
    if (api.hipExtMallocWithFlags(&local_flag, flag_bytes, hip_malloc_uncached) != 0 or local_flag == null) {
        _ = api.hipFree(local_recv);
        lib.close();
        return null;
    }
    if (!zeroAndExport(api, local_recv, local_flag, offer)) {
        _ = api.hipFree(local_flag);
        _ = api.hipFree(local_recv);
        lib.close();
        return null;
    }
    offer.device = @intCast(dev);
    offer.ok = 1;
    return .{ .lib = lib, .api = api, .local_recv = local_recv, .local_flag = local_flag };
}

fn attachPeer(st: *LocalState, my_dev: i32, peer: Offer, rank: usize, img: []const u8) ?Comm {
    if (peer.device >= 0 and peer.device != my_dev) {
        var can_peer: c_int = 0;
        if (st.api.hipDeviceCanAccessPeer(&can_peer, @intCast(my_dev), @intCast(peer.device)) != 0 or can_peer == 0)
            return null;
        const pe = st.api.hipDeviceEnablePeerAccess(@intCast(peer.device), 0);
        if (pe != 0 and pe != hip_err_peer_already_enabled) return null;
    }
    var mod: abi.Module = null;
    if (st.api.hipModuleLoadData(&mod, img.ptr) != 0 or mod == null) return null;
    var fns: Fns = undefined;
    const names = .{
        .{ "allgather_small", "tf_p2p_allgather_small" },
        .{ "allreduce_small", "tf_p2p_allreduce_small" },
        .{ "broadcast_small", "tf_p2p_broadcast_small" },
        .{ "push_bytes", "tf_p2p_push_bytes" },
        .{ "sync_epoch", "tf_p2p_sync_epoch" },
        .{ "pull_bytes", "tf_p2p_pull_bytes" },
        .{ "reduce_large", "tf_p2p_reduce_large" },
    };
    inline for (names) |pair| {
        var f: abi.Function = null;
        if (st.api.hipModuleGetFunction(&f, mod, pair[1]) != 0 or f == null) {
            _ = st.api.hipModuleUnload(mod);
            return null;
        }
        @field(fns, pair[0]) = f;
    }
    var peer_recv: abi.DevicePtr = null;
    if (st.api.hipIpcOpenMemHandle(&peer_recv, peer.recv_handle, hip_ipc_lazy_peer) != 0 or peer_recv == null) {
        _ = st.api.hipModuleUnload(mod);
        return null;
    }
    var peer_flag: abi.DevicePtr = null;
    if (st.api.hipIpcOpenMemHandle(&peer_flag, peer.flag_handle, hip_ipc_lazy_peer) != 0 or peer_flag == null) {
        _ = st.api.hipIpcCloseMemHandle(peer_recv);
        _ = st.api.hipModuleUnload(mod);
        return null;
    }
    return .{
        .lib = st.lib,
        .api = st.api,
        .mod = mod,
        .fns = fns,
        .local_recv = st.local_recv,
        .peer_recv = peer_recv,
        .local_flag = st.local_flag,
        .peer_flag = peer_flag,
        .rank = rank,
        .world = 2,
    };
}

pub fn elemBytes(dtype: Dtype) usize {
    return switch (dtype) {
        .u8 => 1,
        .f16, .bf16 => 2,
        .i32, .f32 => 4,
        .i64 => 8,
    };
}

test "p2p ipc handle layout and dtype sizes match HIP ABI" {
    try std.testing.expectEqual(@as(usize, 64), @sizeOf(IpcMemHandle));
    try std.testing.expectEqual(@as(usize, 1), elemBytes(.u8));
    try std.testing.expectEqual(@as(usize, 2), elemBytes(.bf16));
    try std.testing.expectEqual(@as(usize, 2), elemBytes(.f16));
    try std.testing.expectEqual(@as(usize, 4), elemBytes(.i32));
    try std.testing.expectEqual(@as(usize, 4), elemBytes(.f32));
    try std.testing.expectEqual(@as(usize, 8), elemBytes(.i64));
    try std.testing.expectEqual(@as(u32, 1), Comm.largeBlocks(1));
    try std.testing.expectEqual(@as(u32, 64), Comm.largeBlocks(slot_bytes));
}

test "p2p prepareLocal syncs after memset before IPC export and deinit drains before freeing" {
    const Mock = struct {
        var events: [16]u8 = @splat(0);
        var count: usize = 0;
        var sync_rc: abi.Result = 0;
        fn push(tag: u8) void {
            if (count < events.len) {
                events[count] = tag;
                count += 1;
            }
        }
        fn memset(_: abi.DevicePtr, _: c_int, _: usize) callconv(.c) abi.Result {
            push('m');
            return 0;
        }
        fn sync() callconv(.c) abi.Result {
            push('s');
            return sync_rc;
        }
        fn getHandle(_: *IpcMemHandle, _: abi.DevicePtr) callconv(.c) abi.Result {
            push('h');
            return 0;
        }
        fn closeHandle(_: abi.DevicePtr) callconv(.c) abi.Result {
            push('c');
            return 0;
        }
        fn unload(_: abi.Module) callconv(.c) abi.Result {
            push('u');
            return 0;
        }
        fn free(_: abi.DevicePtr) callconv(.c) abi.Result {
            push('f');
            return 0;
        }
    };
    var api: Api = undefined;
    api.hipMemset = Mock.memset;
    api.hipDeviceSynchronize = Mock.sync;
    api.hipIpcGetMemHandle = Mock.getHandle;
    api.hipIpcCloseMemHandle = Mock.closeHandle;
    api.hipModuleUnload = Mock.unload;
    api.hipFree = Mock.free;

    Mock.count = 0;
    Mock.sync_rc = 0;
    var offer: Offer = .{};
    try std.testing.expect(zeroAndExport(api, @ptrFromInt(0x1000), @ptrFromInt(0x2000), &offer));
    try std.testing.expectEqualStrings("mmshh", Mock.events[0..Mock.count]);

    Mock.count = 0;
    Mock.sync_rc = 1;
    try std.testing.expect(!zeroAndExport(api, @ptrFromInt(0x1000), @ptrFromInt(0x2000), &offer));
    try std.testing.expectEqualStrings("mms", Mock.events[0..Mock.count]);

    Mock.count = 0;
    Mock.sync_rc = 0;
    var comm: Comm = .{
        .lib = undefined,
        .api = api,
        .mod = @ptrFromInt(0x3000),
        .fns = undefined,
        .local_recv = @ptrFromInt(0x1000),
        .peer_recv = @ptrFromInt(0x4000),
        .local_flag = @ptrFromInt(0x2000),
        .peer_flag = @ptrFromInt(0x5000),
        .rank = 0,
        .world = 2,
    };
    comm.releaseDevice();
    try std.testing.expectEqualStrings("sccuff", Mock.events[0..Mock.count]);
}
