//! A tensor-parallel group over NCCL (NCCL_COMM_ID; rows in rank order); small gathers by RoCE where asked (roce.zig).
const std = @import("std");
const nccl = @import("nccl.zig");
const driver = @import("driver.zig");
const stream_ = @import("stream.zig");
const memory = @import("memory.zig");
const roce = @import("roce.zig");
const p2p_report = @import("p2p_report.zig");
const p2p_gather = @import("p2p_gather.zig");
const Function = @import("module.zig").Function;
const abi = @import("abi.zig");

const Stream = stream_.Stream;

/// Borrowed wire for small all-gathers (multirank RoCE or one-host mailbox); larger gathers stay on NCCL.
pub const Multi = struct {
    ctx: *anyopaque,
    fits: *const fn (ctx: *anyopaque, bytes: usize) bool,
    gather: *const fn (ctx: *anyopaque, s: abi.Stream, mine: abi.DevicePtr, all: abi.DevicePtr, bytes: usize) anyerror!void,
    check: *const fn (ctx: *anyopaque) anyerror!void, // a failed gather's error, as Group.check reports it
    abort: *const fn (ctx: *anyopaque) void, // its device waits give up, as NCCL's do on Group.abort
    deinit: *const fn (ctx: *anyopaque) void,
    name: []const u8 = "RoCE", // the wire as the startup line names it
};

pub const Group = struct {
    lib: nccl.Library,
    comm: nccl.Comm,
    rank: usize,
    world: usize,
    aborted: std.atomic.Value(bool) = .init(false),
    fast: ?*roce.Gather = null, // the ranks' small all-gathers by RoCE writes (openRoce), when every rank brought it up
    p2p: ?*p2p_gather.Gather = null, // two ranks on one host: one stream's small all-gathers by peer stores (openP2p)
    multi: ?Multi = null, // a borrowed wire for small all-gathers (Multi), set once every rank's probe agreed

    /// Rank `rank` of `world` (NCCL opened at run time; NCCL_COMM_ID names rank 0's address, every rank the same).
    pub fn open(d: *const driver.Driver, rank: usize, world: usize) !Group {
        if (std.c.getenv("NCCL_COMM_ID") == null) return error.NoCommId;
        var lib = try nccl.Library.open();
        errdefer lib.close();
        try lib.requireSupportedVersion();
        var diag = p2p_report.begin(rank, world);
        defer diag.end();
        var id: nccl.UniqueId = undefined;
        try lib.check(lib.api.ncclGetUniqueId(&id), "ncclGetUniqueId");
        var comm: nccl.Comm = null;
        try lib.check(lib.api.ncclCommInitRank(&comm, @intCast(world), id, @intCast(rank)), "ncclCommInitRank");
        _ = try @import("peer_fabric_nccl.zig").verify(d, &lib, comm, rank, world);
        p2p_report.afterInit(&diag, .{ .lib = &lib, .comm = comm, .d = d, .later = true });
        return .{ .lib = lib, .comm = comm, .rank = rank, .world = world };
    }

    pub fn close(g: *Group) void {
        p2p_report.ready(); // a transport line still owed is reported before the communicator goes
        g.closeWires();
        g.destroyComm();
        g.lib.close();
        g.* = undefined;
    }

    /// The RoCE wires beside NCCL: two ranks' gathers, or a borrowed one.
    fn closeWires(g: *Group) void {
        if (g.fast) |f| f.deinit();
        g.fast = null;
        if (g.multi) |m| m.deinit(m.ctx);
        g.multi = null;
        if (g.p2p) |p| p.unhook(g); // the peer stores' IPC mapping, region and status go with the wires
    }

    /// Once only, and never after an abort: an owner's unwind and its abort share `aborted`.
    pub fn destroyComm(g: *Group) void {
        if (!g.aborted.swap(true, .acq_rel)) _ = g.lib.api.ncclCommDestroy(g.comm);
    }

    pub fn abort(g: *Group) void {
        if (g.p2p) |p| p.abort(); // a peer-store gather still waiting gives up too
        if (g.multi) |m| m.abort(m.ctx);
        if (!g.aborted.swap(true, .acq_rel)) _ = g.lib.api.ncclCommAbort(g.comm);
    }

    /// Two ranks on one host: gathers on `s` up to `cap` bytes a rank go by peer stores if both ranks want and map it.
    pub fn openP2p(g: *Group, gpa: std.mem.Allocator, io: std.Io, d: *const driver.Driver, s: Stream, f: Function, wanted: bool, cap: usize, timeout_ns: u64) !void {
        if (g.world != 2 or g.p2p != null) return;
        g.p2p = try p2p_gather.Gather.open(gpa, io, d, g, s, f, wanted, cap, timeout_ns);
    }

    /// Gathers up to `max_bytes` a rank go by RoCE writes if every rank asks (roce.wanted) and reaches all; else NCCL.
    pub fn openRoce(g: *Group, gpa: std.mem.Allocator, io: std.Io, d: *const driver.Driver, s: Stream, max_bytes: usize) !void {
        if (g.world < 2 or g.fast != null or try @import("peer_fabric_policy.zig").forceHost()) return;
        if (g.world > roce.max_world) {
            if (g.rank == 0) std.log.info("RoCE all-gather: {d} ranks; this path carries at most {d}, NCCL carries every gather", .{ g.world, roce.max_world });
            return;
        }
        g.fast = try roce.Gather.init(gpa, io, d, g, s, roce.wanted(g.world), max_bytes);
        if (g.fast != null) try g.verifyWire(d);
    }

    pub fn verifyWire(g: *Group, d: *const driver.Driver) !void {
        const Call = struct {
            group: *Group,
            d: *const driver.Driver,
            fn post(raw: *anyopaque, stream: abi.Stream, mine: u64, all: u64, n: usize) !void {
                const c: *@This() = @ptrCast(@alignCast(raw));
                const group = c.group;
                try group.allGather(.{ .d = c.d, .handle = stream }, mine, all, n);
            }
            fn check(raw: *anyopaque) !void {
                const c: *@This() = @ptrCast(@alignCast(raw));
                const group = c.group;
                try group.check();
            }
            fn abort(raw: *anyopaque) void {
                const c: *@This() = @ptrCast(@alignCast(raw));
                const group = c.group;
                if (group.multi) |m| m.abort(m.ctx);
            }
        };
        var n = @import("peer_fabric.zig").bytes;
        while (n >= 16) : (n /= 2) {
            const fits = if (g.fast) |f| f.fits(n) else if (g.multi) |m| m.fits(m.ctx, n) else false;
            if (fits) break;
        }
        if (n < 16) return error.PeerFabricTopology;
        var probe: Call = .{ .group = g, .d = d };
        _ = try @import("peer_fabric_nccl.zig").verifyGather(d, &g.lib, g.comm, g.rank, g.world, .link, .{ .ctx = &probe, .gather = Call.post, .check = Call.check, .abort = Call.abort, .chunk_bytes = n });
    }

    /// A failed RoCE gather's error (its rows hold nothing valid): call it after a synchronize that reads a gather.
    pub fn check(g: *const Group) !void {
        if (g.p2p) |p| try p.check();
        if (g.fast) |f| try f.check();
        if (g.multi) |m| try m.check(m.ctx);
    }

    /// `bytes` at `mine` from every rank into `all` in rank order (world * bytes there), on `s`.
    pub fn allGather(g: *const Group, s: Stream, mine: u64, all: u64, bytes: usize) !void {
        if (g.p2p) |p| if (p.fits(s.handle, bytes)) return p.gather(s, mine, all, bytes);
        if (g.fast) |f| if (f.fits(bytes)) return f.gather(s.handle, mine, all, bytes);
        if (g.multi) |m| if (m.fits(m.ctx, bytes)) return m.gather(m.ctx, s.handle, mine, all, bytes);
        try g.call(g.lib.api.ncclAllGather(mine, all, bytes, .u8, g.comm, s.handle), "ncclAllGather");
    }

    /// A call's result: once the group is aborted, a failure ends as Aborted, not at lib.check's fatal stop.
    fn call(g: *const Group, res: nccl.Result, what: []const u8) !void {
        if (res != 0 and g.aborted.load(.acquire)) return error.Aborted;
        try g.lib.check(res, what);
    }

    /// `bytes` at `ptr` to rank `peer`, on `s` (its matching recv takes the same count).
    pub fn send(g: *const Group, s: Stream, ptr: u64, bytes: usize, peer: usize) !void {
        try g.call(g.lib.api.ncclSend(ptr, bytes, .u8, @intCast(peer), g.comm, s.handle), "ncclSend");
    }

    /// `bytes` from rank `peer` into `ptr`, on `s`.
    pub fn recv(g: *const Group, s: Stream, ptr: u64, bytes: usize, peer: usize) !void {
        try g.call(g.lib.api.ncclRecv(ptr, bytes, .u8, @intCast(peer), g.comm, s.handle), "ncclRecv");
    }

    /// Rank 0 and rank `peer` connect both ways with one small exchange (`ptr`: 128 bytes, 64 out and 64 in).
    pub fn connect(g: *const Group, s: Stream, ptr: u64, peer: usize) !void {
        try g.lib.check(g.lib.api.ncclGroupStart(), "ncclGroupStart");
        const posted: anyerror!void = post: {
            g.send(s, ptr, 64, peer) catch |err| break :post err;
            g.recv(s, ptr + 64, 64, peer) catch |err| break :post err;
            break :post {};
        };
        try g.lib.check(g.lib.api.ncclGroupEnd(), "ncclGroupEnd"); // the group closes on every path
        try posted;
        try s.synchronize();
    }

    pub fn benchmarkShape(g: *const Group) !nccl.Shape {
        const actual = try g.lib.shape(g.comm);
        if (actual.world != g.world or actual.rank != g.rank) return error.BadWorld;
        return actual;
    }
    pub const benchmarkGather = gather;

    /// Every rank's `mine` in rank order into `out` (world of them), waited for.
    pub fn gather(g: *const Group, comptime T: type, d: *const driver.Driver, s: Stream, mine: T, out: []T) !void {
        if (out.len != g.world) return error.BadWorld;
        const size = @sizeOf(T);
        var dev = try memory.DeviceBuffer.alloc(d, size * g.world);
        defer dev.free();
        try dev.uploadAsync(g.rank * size, std.mem.asBytes(&mine), s.handle);
        try g.allGather(s, dev.ptr + g.rank * size, dev.ptr, size);
        try s.synchronize();
        try g.check();
        try dev.download(0, std.mem.sliceAsBytes(out));
    }
};

test "three ranks send a gather the borrowed wire fits down it and the rest to NCCL; its check, abort and close follow" {
    const Fake = struct {
        var gathers: usize = 0;
        var nccl_gathers: usize = 0;
        var checks: usize = 0;
        var aborts: usize = 0;
        var deinits: usize = 0;
        var failing = false;
        fn fits(_: *anyopaque, bytes: usize) bool {
            return bytes <= 8192;
        }
        fn gather(_: *anyopaque, _: abi.Stream, _: abi.DevicePtr, _: abi.DevicePtr, _: usize) anyerror!void {
            gathers += 1;
        }
        fn check(_: *anyopaque) anyerror!void {
            checks += 1;
            if (failing) return error.PeerFailed;
        }
        fn abort(_: *anyopaque) void {
            aborts += 1;
        }
        fn deinit(_: *anyopaque) void {
            deinits += 1;
        }
        fn allGather(_: abi.DevicePtr, _: abi.DevicePtr, _: usize, _: nccl.DataType, _: nccl.Comm, _: abi.Stream) callconv(.c) nccl.Result {
            nccl_gathers += 1;
            return 0;
        }
        fn commAbort(_: nccl.Comm) callconv(.c) nccl.Result {
            return 0;
        }
    };
    var ctx: u8 = 0;
    var group: Group = .{ .lib = undefined, .comm = null, .rank = 0, .world = 3, .multi = .{ .ctx = &ctx, .fits = Fake.fits, .gather = Fake.gather, .check = Fake.check, .abort = Fake.abort, .deinit = Fake.deinit } };
    group.lib.api.ncclAllGather = Fake.allGather;
    group.lib.api.ncclCommAbort = Fake.commAbort;
    const s: Stream = .{ .d = undefined, .handle = null };
    try group.allGather(s, 0, 0, 8192);
    try group.allGather(s, 0, 0, 8193);
    try std.testing.expectEqual(@as(usize, 1), Fake.gathers);
    try std.testing.expectEqual(@as(usize, 1), Fake.nccl_gathers);
    try group.check();
    Fake.failing = true;
    try std.testing.expectError(error.PeerFailed, group.check());
    group.abort();
    try std.testing.expectEqual(@as(usize, 1), Fake.aborts);
    group.closeWires();
    try std.testing.expectEqual(@as(usize, 1), Fake.deinits);
    try std.testing.expect(group.multi == null);
}

test "an aborted two-rank communicator is not destroyed a second time" {
    const Fake = struct {
        var aborts: usize = 0;
        var destroys: usize = 0;
        fn abort(_: nccl.Comm) callconv(.c) nccl.Result {
            aborts += 1;
            return 0;
        }
        fn destroy(_: nccl.Comm) callconv(.c) nccl.Result {
            destroys += 1;
            return 0;
        }
    };
    var group: Group = .{ .lib = undefined, .comm = null, .rank = 0, .world = 2 };
    group.lib.api.ncclCommAbort = Fake.abort;
    group.lib.api.ncclCommDestroy = Fake.destroy;
    group.abort();
    group.abort();
    group.destroyComm();
    try std.testing.expectEqual(@as(usize, 1), Fake.aborts);
    try std.testing.expectEqual(@as(usize, 0), Fake.destroys);
}

test "benchmark group: communicator count and rank refuse stored placement hints that disagree" {
    const Fake = struct {
        var fail_count = false;
        fn count(_: nccl.Comm, out: *c_int) callconv(.c) nccl.Result {
            if (fail_count) return 1;
            out.* = 4;
            return 0;
        }
        fn rank(_: nccl.Comm, out: *c_int) callconv(.c) nccl.Result {
            out.* = 2;
            return 0;
        }
    };
    var g: Group = .{ .lib = undefined, .comm = null, .rank = 2, .world = 4 };
    g.lib.api.ncclCommCount = Fake.count;
    g.lib.api.ncclCommUserRank = Fake.rank;
    try std.testing.expectEqual(nccl.Shape{ .world = 4, .rank = 2 }, try g.benchmarkShape());
    g.world = 8;
    try std.testing.expectError(error.BadWorld, g.benchmarkShape());
    g.world = 4;
    g.rank = 0;
    try std.testing.expectError(error.BadWorld, g.benchmarkShape());
    g.rank = 2;
    Fake.fail_count = true;
    defer Fake.fail_count = false;
    try std.testing.expectError(error.NcclFailed, g.benchmarkShape());
}
