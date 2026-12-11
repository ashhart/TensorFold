// ! The mailbox backend: 2 to 8 ranks' exchanges in one kernel a call (host side). Two ranks launch mailbox.cu's ! `...
const std = @import("std");
pub const log = @import("log.zig");
pub const cuda = @import("cuda");
pub const collective = @import("collective.zig");
pub const bootstrap = @import("bootstrap.zig");
pub const Bootstrap = bootstrap.Bootstrap;
pub const sock = @import("sock.zig");
pub const layout = @import("mailbox_layout.zig");
pub const config = @import("config.zig");
const posix = std.posix;
pub const DevicePtr = collective.DevicePtr;
pub const DType = collective.DType;
pub const Error = collective.Error;
pub const Layout = layout.Layout;

pub const max_blocks = layout.max_blocks;
/// The most ranks a mailbox serves.
pub const max_world = layout.max_world;
pub const Inbox = config.Inbox;
pub const threads = 512;
pub const ctrl_abort = 0;
pub const ctrl_rank = 16;

/// mailbox.cu's Mode.
pub const Mode = enum(u32) { gather = 0, sum_f32 = 1, sum_bf16 = 2, exchange = 3, gather_rows = 4, pick = 5, sum_q16 = 6 };

/// kGatherRows' shape: rows of `row_bytes`, `pitch` apart in out, rank r's at out + r `rank_stride`.
pub const Rows = struct { row_bytes: u64 = 0, pitch: u64 = 0, rank_stride: u64 = 0 };

/// mailbox.cu's `MailArgs` (two ranks, `tp_mailbox`), field for field.
pub const MailArgs = extern struct {
    in: DevicePtr,
    out: DevicePtr,
    peer_slots: DevicePtr,
    peer_flags: DevicePtr,
    my_slots: DevicePtr,
    my_flags: DevicePtr,
    state: DevicePtr,
    ctrl: DevicePtr,
    nbytes: u64,
    slot_bytes: u64,
    timeout_ns: u64,
    rank: u32,
    mode: u32,
    row_bytes: u64 = 0,
    out_pitch: u64 = 0,
    rank_stride: u64 = 0,
};

/// mailbox.cu's `MailMoeArgs` (two ranks, `tp_mailbox_moe_sum`), field for field.
pub const MailMoeArgs = extern struct {
    y: DevicePtr,
    wts: DevicePtr,
    picks_ep: DevicePtr,
    shared_bf16: DevicePtr,
    out: DevicePtr,
    peer_slots: DevicePtr,
    peer_flags: DevicePtr,
    my_slots: DevicePtr,
    my_flags: DevicePtr,
    state: DevicePtr,
    ctrl: DevicePtr,
    slot_bytes: u64,
    timeout_ns: u64,
    rank: u32,
    rows: c_int,
    dims: c_int,
    slots: c_int,
    skip: c_int,
    has_shared: c_int,
};

/// mailbox.cu's `MailMoeWbArgs` (two ranks, `tp_mailbox_moe_wb`), field for field.
pub const MailMoeWbArgs = extern struct {
    y: DevicePtr,
    wts: DevicePtr,
    picks_ep: DevicePtr,
    shared_bf16: DevicePtr,
    out: DevicePtr,
    h: DevicePtr,
    pss: DevicePtr,
    inj: DevicePtr,
    peer_slots: DevicePtr,
    peer_flags: DevicePtr,
    my_slots: DevicePtr,
    my_flags: DevicePtr,
    state: DevicePtr,
    ctrl: DevicePtr,
    slot_bytes: u64,
    timeout_ns: u64,
    rank: u32,
    rows: c_int,
    dims: c_int,
    streams: c_int,
    slots: c_int,
    skip: c_int,
    has_shared: c_int,
    wire_mode: c_int = 0,
};

/// mailbox_n.cuh's `MailArgsN` (three ranks or more, `tp_mailbox_n`), field for field; tables are indexed by rank.
pub const MailArgsN = extern struct {
    in: DevicePtr,
    out: DevicePtr,
    state: DevicePtr,
    ctrl: DevicePtr,
    /// This rank's slot (parity 0) in rank r's inbox; 0 at this rank.
    out_slots: [max_world]DevicePtr,
    /// This rank's flag lines (parity 0, block 0) in rank r's inbox.
    out_flags: [max_world]DevicePtr,
    /// Rank r's slot (parity 0) in this rank's inbox.
    in_slots: [max_world]DevicePtr,
    /// Rank r's flag lines (parity 0, block 0) in this rank's inbox.
    in_flags: [max_world]DevicePtr,
    nbytes: u64,
    slot_bytes: u64,
    timeout_ns: u64,
    rank: u32,
    mode: u32,
    world: u32,
    pad: u32 = 0,
    row_bytes: u64 = 0,
    out_pitch: u64 = 0,
    rank_stride: u64 = 0,
};

/// Where the kernels find the control words and each rank's inbox, as this rank's GPU addresses them: one region (ho...
pub const Places = struct {
    ctrl: DevicePtr,
    inbox: [max_world]DevicePtr = @splat(0),

    /// Every inbox inside the region mapped at `dev`.
    pub fn region(l: Layout, dev: DevicePtr) Places {
        var p: Places = .{ .ctrl = dev };
        for (0..l.world) |r| p.inbox[r] = dev + l.inbox(@intCast(r));
        return p;
    }

    /// Byte `off` of the region layout (inside rank `dst`'s inbox) where this rank addresses it.
    fn at(p: Places, l: Layout, dst: u32, off: usize) DevicePtr {
        return p.inbox[dst] + (off - l.inbox(dst));
    }
};

/// The two-rank kernel's pointers for rank `me`.
pub fn pairArgs(l: Layout, p: Places, me: u32) MailArgs {
    std.debug.assert(l.world == 2);
    const peer = 1 - me;
    return .{
        .in = 0,
        .out = 0,
        .peer_slots = p.at(l, peer, l.slot(me, peer, 0)),
        .peer_flags = p.at(l, peer, l.flag(me, peer, 0, 0)),
        .my_slots = p.at(l, me, l.slot(peer, me, 0)),
        .my_flags = p.at(l, me, l.flag(peer, me, 0, 0)),
        .state = 0,
        .ctrl = p.ctrl,
        .nbytes = 0,
        .slot_bytes = l.slot_bytes,
        .timeout_ns = 0,
        .rank = me,
        .mode = 0,
    };
}

/// tp_mailbox_ll's pointers (same struct): the LL slots in place of the data slots, an LL slot's size; flags unused.
pub fn llArgs(a: *MailArgs, l: Layout, p: Places, me: u32) void {
    std.debug.assert(l.world == 2 and l.ll_bytes > 0);
    const peer = 1 - me;
    a.peer_slots = p.at(l, peer, l.llSlot(me, peer, 0));
    a.my_slots = p.at(l, me, l.llSlot(peer, me, 0));
    a.slot_bytes = l.ll_bytes;
}

/// The copy-engine kernels' pointers (same struct): the peer's and this rank's CE slot and CE flag page (data line a...
pub fn ceArgs(a: *MailArgs, l: Layout, p: Places, me: u32) void {
    std.debug.assert(l.world == 2 and l.ce_bytes > 0);
    const peer = 1 - me;
    a.peer_slots = p.at(l, peer, l.ceSlot(me, peer));
    a.peer_flags = p.at(l, peer, l.ceFlags(me, peer));
    a.my_slots = p.at(l, me, l.ceSlot(peer, me));
    a.my_flags = p.at(l, me, l.ceFlags(peer, me));
    a.slot_bytes = l.ce_bytes;
}

/// mailbox_ce.cuh's `MailCeMoePackArgs` (`tp_ce_moe_pack_q16`), field for field.
pub const MailCeMoePackArgs = extern struct {
    y: DevicePtr,
    wts: DevicePtr,
    picks_ep: DevicePtr,
    shared_bf16: DevicePtr,
    out_q16: DevicePtr,
    rows: c_int,
    dims: c_int,
    slots: c_int,
    skip: c_int,
    has_shared: c_int,
};

/// Full-SM grid for `tp_ce_consume_fast` (no per-block flags; 16 warps/block up to 148 CTAs = 2 CTAs/SM on 74 SMs).
pub fn ceBlocksFor(mode: Mode, n: usize, rows: Rows) u32 {
    const cap: usize = 148;
    const want: usize = switch (mode) {
        .sum_q16 => @max(1, ((n / 528) + 15) / 16),
        .gather_rows => if (rows.row_bytes > 0) @max(1, ((n / rows.row_bytes) + 15) / 16) else @max(1, (n + 16383) / 16384),
        else => @max(1, (n + 16383) / 16384),
    };
    return @intCast(@min(cap, want));
}

/// The copy-engine kernels of an image (mailbox.cu's tp_ce_*, marked by tp_mailbox_ce_abi).
pub const CeFns = struct {
    begin: cuda.Function,
    begin_pp: ?cuda.Function = null,
    flag: cuda.Function,
    consume: cuda.Function,
    consume_fast: ?cuda.Function = null,
    end: cuda.Function,
    end_pp: ?cuda.Function = null,

    pub fn load(module: *cuda.Module) ?CeFns {
        _ = module.function("tp_mailbox_ce_abi") catch return null;
        return .{
            .begin = module.function("tp_ce_begin") catch return null,
            .begin_pp = module.function("tp_ce_begin_pp") catch null,
            .flag = module.function("tp_ce_flag") catch return null,
            .consume = module.function("tp_ce_consume") catch return null,
            .consume_fast = module.function("tp_ce_consume_fast") catch null,
            .end = module.function("tp_ce_end") catch return null,
            .end_pp = module.function("tp_ce_end_pp") catch null,
        };
    }
};

/// Ping-pong CE sub-slot size (half of slot_bytes, 4 KiB aligned).
pub fn ceHalfBytes(slot_bytes: usize) usize {
    return (slot_bytes / 2) & ~@as(usize, 4095);
}

/// Apply 2-slot ping-pong sub-slot offsets to `a` when `need <= half` and ping-pong kernels are loaded.
pub fn cePickSubSlot(a: *MailArgs, ce: CeFns, slot_bytes: usize, need: usize, parity: *u1) bool {
    const half = ceHalfBytes(slot_bytes);
    if (ce.begin_pp == null or ce.end_pp == null or need > half) return false;
    const sub: u64 = parity.*;
    parity.* ^= 1;
    a.my_slots += sub * half;
    a.peer_slots += sub * half;
    a.my_flags += sub * 2 * layout.line_bytes;
    a.peer_flags += sub * 2 * layout.line_bytes;
    a.slot_bytes = sub;
    return true;
}

/// Copy-engine launch with 2-slot ping-pong and full-SM fast consume.
pub fn launchCe(d: *const cuda.Driver, ce: CeFns, lay: Layout, places: Places, me: u32, state: DevicePtr, timeout_ns: u64, slot_bytes: usize, parity: *u1, mode: Mode, in: DevicePtr, out: DevicePtr, n: usize, rows: Rows, stream: collective.Stream) Error!void {
    var a = pairArgs(lay, places, me);
    ceArgs(&a, lay, places, me);
    const pp = cePickSubSlot(&a, ce, slot_bytes, n, parity);
    a.in = in;
    a.out = out;
    a.state = state;
    a.nbytes = n;
    a.timeout_ns = timeout_ns;
    a.mode = @backingInt(mode);
    a.row_bytes = rows.row_bytes;
    a.out_pitch = rows.pitch;
    a.rank_stride = rows.rank_stride;
    var params = [1]?*anyopaque{@ptrCast(&a)};
    const beg = if (pp) ce.begin_pp.? else ce.begin;
    const end_fn = if (pp) ce.end_pp.? else ce.end;
    d.check(d.api.cuLaunchKernel(beg.handle, 1, 1, 1, 32, 1, 1, 0, stream, &params, null), "cuLaunchKernel tp_ce_begin") catch return error.BackendFailed;
    d.check(d.api.cuMemcpyDtoDAsync_v2(a.peer_slots, in, n, stream), "cuMemcpyDtoDAsync (mailbox CE slot)") catch return error.BackendFailed;
    d.check(d.api.cuLaunchKernel(ce.flag.handle, 1, 1, 1, 32, 1, 1, 0, stream, &params, null), "cuLaunchKernel tp_ce_flag") catch return error.BackendFailed;
    const consume_fn = ce.consume_fast orelse ce.consume;
    const consume_grid = if (ce.consume_fast != null) ceBlocksFor(mode, n, rows) else blocksFor(n);
    d.check(d.api.cuLaunchKernel(consume_fn.handle, consume_grid, 1, 1, threads, 1, 1, 0, stream, &params, null), "cuLaunchKernel tp_ce_consume") catch return error.BackendFailed;
    d.check(d.api.cuLaunchKernel(end_fn.handle, 1, 1, 1, 32, 1, 1, 0, stream, &params, null), "cuLaunchKernel tp_ce_end") catch return error.BackendFailed;
}

/// The N-rank kernel's pointer table for rank `me`.
pub fn tableArgs(l: Layout, p: Places, me: u32) MailArgsN {
    var a: MailArgsN = .{ .in = 0, .out = 0, .state = 0, .ctrl = p.ctrl, .out_slots = @splat(0), .out_flags = @splat(0), .in_slots = @splat(0), .in_flags = @splat(0), .nbytes = 0, .slot_bytes = l.slot_bytes, .timeout_ns = 0, .rank = me, .mode = 0, .world = l.world };
    for (0..l.world) |i| {
        const r: u32 = @intCast(i);
        if (r == me) continue;
        a.out_slots[r] = p.at(l, r, l.slot(me, r, 0));
        a.out_flags[r] = p.at(l, r, l.flag(me, r, 0, 0));
        a.in_slots[r] = p.at(l, me, l.slot(r, me, 0));
        a.in_flags[r] = p.at(l, me, l.flag(r, me, 0, 0));
    }
    return a;
}

/// Driver calls the runtime's table does not carry (page-locking memory this process mapped itself).
pub const HostRegister = struct {
    lib: std.DynLib,
    register: *const fn (?*anyopaque, usize, c_uint) callconv(.c) cuda.abi.Result,
    unregister: *const fn (?*anyopaque) callconv(.c) cuda.abi.Result,

    pub fn open() !HostRegister {
        var lib = std.DynLib.open("libcuda.so.1") catch return error.DriverUnavailable;
        errdefer lib.close();
        return .{
            .register = lib.lookup(@FieldType(HostRegister, "register"), "cuMemHostRegister_v2") orelse return error.MissingSymbol,
            .unregister = lib.lookup(@FieldType(HostRegister, "unregister"), "cuMemHostUnregister") orelse return error.MissingSymbol,
            .lib = lib,
        };
    }
};

/// CUipcMemHandle: 64 opaque bytes.
pub const IpcHandle = extern struct { reserved: [64]u8 };
/// CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS: opening a peer's allocation enables peer access as cuCtxEnablePeerAccess would.
const ipc_lazy_peer = 1;

/// CUDA IPC (the runtime's table does not carry it): one rank's device allocation mapped into another process.
pub const Ipc = struct {
    lib: std.DynLib,
    get: *const fn (*IpcHandle, DevicePtr) callconv(.c) cuda.abi.Result,
    open: *const fn (*DevicePtr, IpcHandle, c_uint) callconv(.c) cuda.abi.Result,
    close: *const fn (DevicePtr) callconv(.c) cuda.abi.Result,

    pub fn load() !Ipc {
        var lib = std.DynLib.open("libcuda.so.1") catch return error.DriverUnavailable;
        errdefer lib.close();
        return .{
            .get = lib.lookup(@FieldType(Ipc, "get"), "cuIpcGetMemHandle") orelse return error.MissingSymbol,
            .open = lib.lookup(@FieldType(Ipc, "open"), "cuIpcOpenMemHandle_v2") orelse lib.lookup(@FieldType(Ipc, "open"), "cuIpcOpenMemHandle") orelse return error.MissingSymbol,
            .close = lib.lookup(@FieldType(Ipc, "close"), "cuIpcCloseMemHandle") orelse return error.MissingSymbol,
            .lib = lib,
        };
    }
};

/// Grid for `n` bytes a rank (mailbox_layout.blocksFor): every rank picks the same.
pub const blocksFor = layout.blocksFor;

/// How the ranks reach each other while a mailbox opens: an all-gather of equal-length blobs in rank order (the fabr...
pub const Peers = struct {
    ctx: *anyopaque,
    rank: u32,
    world: u32,
    /// Every rank's `mine` (the same length on every rank) into `out` [world * mine.len] in rank order.
    gather: *const fn (ctx: *anyopaque, mine: []const u8, out: []u8) anyerror!void,

    pub fn ofBootstrap(b: *Bootstrap) Peers {
        return .{ .ctx = b, .rank = b.rank, .world = b.world, .gather = bootGather };
    }

    fn bootGather(ctx: *anyopaque, mine: []const u8, out: []u8) anyerror!void {
        const b: *Bootstrap = @ptrCast(@alignCast(ctx));
        var blobs: [bootstrap.max_ranks][]const u8 = undefined;
        var buf: [max_world * 128]u8 = undefined;
        const all = try b.allGather(mine, &buf, &blobs);
        for (all, 0..) |x, i| {
            if (x.len != mine.len) return error.Protocol;
            @memcpy(out[i * mine.len ..][0..mine.len], x);
        }
    }

    fn swap(p: Peers, mine: []const u8, out: []u8) !void {
        std.debug.assert(mine.len <= 128 and out.len == p.world * mine.len);
        try p.gather(p.ctx, mine, out);
    }

    /// Whether `ok` holds on every rank.
    pub fn every(p: Peers, ok: bool) !bool {
        var out: [max_world]u8 = undefined;
        try p.swap(&.{@intFromBool(ok)}, out[0..p.world]);
        for (out[0..p.world]) |x| if (x != 1) return false;
        return true;
    }

    /// Every rank's `bytes` must be equal; `what` names them.
    pub fn same(p: Peers, bytes: []const u8, what: []const u8) !void {
        var out: [max_world * 128]u8 = undefined;
        try p.swap(bytes, out[0 .. p.world * bytes.len]);
        for (0..p.world) |r| if (!std.mem.eql(u8, out[r * bytes.len ..][0..bytes.len], bytes)) {
            log.warn("tp mailbox: rank {d}'s {s} differs from rank {d}'s; the mailbox does not open", .{ r, what, p.rank });
            return error.Mismatch;
        };
    }

    /// Rank 0's `bytes` into `bytes` on every rank.
    pub fn broadcast(p: Peers, bytes: []u8) !void {
        var out: [max_world * 128]u8 = undefined;
        try p.swap(bytes, out[0 .. p.world * bytes.len]);
        @memcpy(bytes, out[0..bytes.len]);
    }
};

/// Whether every rank of `b` can share one mailbox: 2 to `most` ranks (at most `max_world`), one host, every rank ho...
pub fn possible(b: *Bootstrap, image: []const u8, most: u32) !bool {
    if (b.world < 2 or b.world > @min(most, max_world)) return false;
    var id_buf: [64]u8 = undefined;
    const id = sock.hostId(&id_buf);
    var mine: [65]u8 = @splat(0);
    mine[0] = @intFromBool(image.len > 0);
    @memcpy(mine[1..][0..id.len], id);
    var blobs: [bootstrap.max_ranks][]const u8 = undefined;
    var buf: [max_world * 65]u8 = undefined;
    const all = try b.allGather(&mine, &buf, &blobs);
    for (all) |x| if (x[0] != 1 or !std.mem.eql(u8, all[0], x)) return false;
    return true;
}

pub const Options = struct {
    /// The largest shard a rank sends in one launch (a slot; longer calls run as several launches).
    max_bytes: usize,
    timeout_ns: u64,
    inbox: Inbox = .host,
    /// The probe's waits give up after this long (a lost write must not hold the load for the serving timeout).
    probe_timeout_ns: u64 = 10 * std.time.ns_per_s,
    /// Tests only: rank 0's probe patterns go out with one byte flipped, as a link that corrupts writes delivers the...
    plant_probe_fault: bool = false,
    /// Two ranks' calls of at most this many bytes a rank (multiples of 8) take the LL kernel (tp_mailbox_ll) when t...
    ll_max_bytes: usize = 0,
    /// Two ranks' calls of at least this many bytes a rank (and at most a slot) go through the copy engines (tp_ce_*...
    ce_min_bytes: usize = 0, // the config passes TF_TP_MAILBOX_CE_KB (default 1 MiB) for Flash Next only; GLM and the generic TP route leave it 0
};

/// A /dev/shm region every rank maps and the GPU addresses it at.
pub const Region = struct {
    mem: []align(std.heap.page_size_min) u8,
    dev: DevicePtr,

    /// Rank 0 creates and sizes the file before anyone learns its name, the others open it, then rank 0 unlinks it.
    pub fn map(d: *const cuda.Driver, hr: *const HostRegister, peers: Peers, len: usize) !Region {
        var name: [64]u8 = @splat(0);
        var fd: std.c.fd_t = -1;
        defer if (fd >= 0) {
            _ = std.c.close(fd);
        };
        if (peers.rank == 0) blk: {
            const s = std.fmt.bufPrint(name[1..63], "/dev/shm/tf-tp-{d}-{x}", .{ std.c.getpid(), sock.nowNs() }) catch break :blk;
            name[1 + s.len] = 0;
            fd = std.c.open(name[1 .. 1 + s.len :0], .{ .ACCMODE = .RDWR, .CREAT = true, .EXCL = true, .CLOEXEC = true }, @as(std.c.mode_t, 0o600));
            if (fd >= 0 and std.c.ftruncate(fd, @intCast(len)) == 0) name[0] = @intCast(s.len);
        }
        // an empty name tells the other ranks that rank 0 failed (they must not wait for a name that never comes)
        try peers.broadcast(&name);
        const n = name[0];
        if (n == 0) return error.SharedMemoryUnavailable;
        const path = name[1 .. 1 + n :0];
        if (peers.rank != 0) {
            fd = std.c.open(path, .{ .ACCMODE = .RDWR, .CLOEXEC = true }, @as(std.c.mode_t, 0));
        }
        if (!try peers.every(fd >= 0)) return error.SharedMemoryUnavailable;
        const mem = try posix.mmap(null, len, .{ .READ = true, .WRITE = true }, .{ .TYPE = .SHARED }, fd, 0);
        errdefer posix.munmap(mem);
        try peers.same("mapped", "mailbox mapping");
        if (peers.rank == 0) _ = std.c.unlink(path);
        try d.check(hr.register(mem.ptr, len, 1 | 2), "cuMemHostRegister"); // PORTABLE | DEVICEMAP
        errdefer _ = hr.unregister(mem.ptr);
        var dev: DevicePtr = 0;
        try d.check(d.api.cuMemHostGetDevicePointer_v2(&dev, mem.ptr, 0), "cuMemHostGetDevicePointer");
        return .{ .mem = mem, .dev = dev };
    }

    pub fn unmap(r: Region, hr: *const HostRegister) void {
        _ = hr.unregister(r.mem.ptr);
        posix.munmap(r.mem);
    }
};

/// Device inboxes: this rank's own (cuMemAlloc, exported) and every peer's, opened here.
pub const Direct = struct {
    ipc: ?Ipc = null,
    own: DevicePtr = 0,
    opened: [max_world]DevicePtr = @splat(0),

    /// This rank's inbox allocated and zeroed, every rank's handle swapped, the peers' opened. Every rank takes part...
    pub fn open(d: *const cuda.Driver, peers: Peers, l: Layout) !Direct {
        var x: Direct = .{};
        errdefer x.close(d, peers.rank);
        var mine: [65]u8 = @splat(0);
        const made: anyerror!void = blk: {
            x.ipc = Ipc.load() catch |e| break :blk e;
            d.check(d.api.cuMemAlloc_v2(&x.own, l.inboxBytes()), "cuMemAlloc (mailbox inbox)") catch |e| break :blk e;
            d.check(d.api.cuMemsetD8_v2(x.own, 0, l.inboxBytes()), "cuMemsetD8 (mailbox inbox)") catch |e| break :blk e;
            d.check(d.api.cuCtxSynchronize(), "cuCtxSynchronize") catch |e| break :blk e; // zeroed before any peer writes
            var h: IpcHandle = undefined;
            d.check(x.ipc.?.get(&h, x.own), "cuIpcGetMemHandle") catch |e| break :blk e;
            @memcpy(mine[1..], &h.reserved);
            mine[0] = 1;
        };
        var all: [max_world * 65]u8 = undefined;
        try peers.swap(&mine, all[0 .. peers.world * 65]);
        try made;
        for (0..peers.world) |r| {
            if (r == peers.rank) continue;
            const blob = all[r * 65 ..][0..65];
            if (blob[0] != 1) return error.PeerInboxUnavailable;
            var h: IpcHandle = undefined;
            @memcpy(&h.reserved, blob[1..]);
            try d.check(x.ipc.?.open(&x.opened[r], h, ipc_lazy_peer), "cuIpcOpenMemHandle (peer's mailbox inbox)");
        }
        return x;
    }

    pub fn places(x: Direct, ctrl: DevicePtr, world: u32, me: u32) Places {
        var p: Places = .{ .ctrl = ctrl };
        for (0..world) |r| p.inbox[r] = if (r == me) x.own else x.opened[r];
        return p;
    }

    /// The peers' inboxes closed and this rank's freed; the caller made sure no launch still writes them.
    pub fn close(x: *Direct, d: *const cuda.Driver, me: u32) void {
        if (x.ipc) |*ipc| {
            for (&x.opened, 0..) |*p, r| if (r != me and p.* != 0) {
                _ = ipc.close(p.*);
                p.* = 0;
            };
            ipc.lib.close();
        }
        x.ipc = null;
        if (x.own != 0) _ = d.api.cuMemFree_v2(x.own);
        x.own = 0;
    }
};

/// A call of `total` bytes a rank in launches of at most `slot` bytes, each a whole number of `unit`s (rows, or 16 b...
pub const Parts = struct {
    total: usize,
    unit: usize,
    slot: usize,
    at: usize = 0,

    pub const Part = struct { at: usize, len: usize };

    pub fn next(p: *Parts) ?Part {
        if (p.at >= p.total) return null;
        const most = @max(p.unit, p.slot / p.unit * p.unit);
        const len = @min(most, p.total - p.at);
        defer p.at += len;
        return .{ .at = p.at, .len = len };
    }
};
