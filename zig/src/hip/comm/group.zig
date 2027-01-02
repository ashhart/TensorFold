//! A tensor-parallel group over RCCL: the TCP link that carries rank 0's steps and RCCL's id, behind collective.zig.

const std = @import("std");
const collective = @import("../collective.zig");
const rccl_mod = @import("rccl.zig");
const p2p_mod = @import("p2p.zig");
const link_mod = @import("link.zig");
const Policy = @import("../policy.zig").Policy;
const Device = @import("../device.zig").Device;
const Caps = @import("../caps.zig").Caps;
const identity = @import("identity.zig");

const Backend = union(enum) {
    rccl: rccl_mod.Comm,
    p2p: p2p_mod.Comm,
};

/// RCCL's library stays loaded until the group is closed (its bootstrap thread starts at the id).
const Joined = struct {
    rccl: rccl_mod.Rccl,
    link: link_mod.Link,
    id: rccl_mod.UniqueId,
    rank: usize,
    world: usize,
    comm: ?Backend = null,
};

/// Every rank's world, GPU, RCCL, executable and checkpoint must match rank 0's before RCCL starts (else all refuse).
pub fn join(gpa: std.mem.Allocator, io: std.Io, j: collective.Join) collective.JoinError!collective.Group {
    const g = try gpa.create(Joined);
    errdefer gpa.destroy(g);
    g.rccl = rccl_mod.Rccl.open(j.policy.rccl_lib.slice()) catch return error.NoRccl;
    errdefer g.rccl.close();
    const version = g.rccl.version() catch return error.NoRccl;
    const mine: rccl_mod.UniqueId = if (j.rank == 0) g.rccl.uniqueId() catch return error.NoId else undefined;
    const host = if (std.mem.eql(u8, j.master, "localhost")) "127.0.0.1" else j.master;
    const hello: link_mod.Hello = .{
        .rank = j.rank,
        .world = j.world,
        .gpu = Device.groupId(j.caps),
        .rccl = version,
        .ident = j.ident,
    };
    const secret = try @import("sys").rank_auth.Secret.fromEnv(); // TF_RANK_SECRET_FILE: the key every rank proves
    g.link, g.id, const words = try link_mod.Link.open(io, host, j.port, mine, hello, j.policy.words(), j.fault, &secret);
    g.rank = j.rank;
    g.world = j.world;
    g.comm = null;
    if (j.rank != 0) j.policy.* = Policy.fromWords(words, j.policy.*);
    return .{ .ptr = g, .vtable = &group_vtable, .rank = j.rank, .world = j.world };
}

/// A check program's join, its executable and the checkpoint in `dir` what it runs; a differing rank is printed.
pub fn joinRun(
    gpa: std.mem.Allocator,
    io: std.Io,
    rank: u32,
    world: u32,
    master: []const u8,
    port: u16,
    caps: Caps,
    policy: *Policy,
    dir: []const u8,
) !collective.Group {
    var fault: collective.Fault = .{};
    const ident = try identity.ofThis(gpa, io, dir);
    const j: collective.Join = .{
        .rank = rank,
        .world = world,
        .master = master,
        .port = port,
        .caps = caps,
        .policy = policy,
        .ident = ident,
        .fault = &fault,
    };
    return join(gpa, io, j) catch |err| {
        if (err == error.RanksDiffer) std.debug.print(
            "REFUSE: rank {d}'s {s} differs from rank 0's\n",
            .{ fault.rank, fault.field.what() },
        );
        return err;
    };
}

fn of(ptr: *anyopaque) *Joined {
    return @ptrCast(@alignCast(ptr));
}

const group_vtable: collective.Group.VTable = .{ .link = linkOf, .open = open, .close = close };
const link_vtable: collective.Link.VTable = .{ .send = send, .recv = recv, .agree = agree };
const comm_vtable: collective.Comm.VTable = .{ .all_reduce = allReduce, .all_gather = allGather, .broadcast = broadcast, .close = closeComm };
const p2p_vtable: collective.Comm.VTable = .{ .all_reduce = p2pAllReduce, .all_gather = p2pAllGather, .broadcast = p2pBroadcast, .close = closeComm };

fn linkOf(ptr: *anyopaque) collective.Link {
    return linkOver(&of(ptr).link);
}

/// The collective.Link of a joined rank's TCP link (its group's, or a loopback test's).
pub fn linkOver(l: *link_mod.Link) collective.Link {
    return .{ .ptr = l, .vtable = &link_vtable };
}

/// The rank's communicator, opened once: prefers intra-node P2P IPC for world=2, else falls back to RCCL.
fn open(ptr: *anyopaque) collective.Error!collective.Comm {
    const g = of(ptr);
    if (g.comm == null) {
        if (p2p_mod.Comm.tryOpen(&g.link, g.rank, g.world)) |p| {
            g.comm = .{ .p2p = p };
        } else {
            const c = rccl_mod.Comm.init(&g.rccl, g.id, g.rank, g.world) catch return error.CollectiveFailed;
            g.comm = .{ .rccl = c };
        }
    }
    return switch (g.comm.?) {
        .p2p => .{ .ptr = &g.comm.?.p2p, .vtable = &p2p_vtable, .rank = g.rank, .world = g.world, .graph_capturable = true },
        .rccl => .{ .ptr = &g.comm.?.rccl, .vtable = &comm_vtable, .rank = g.rank, .world = g.world, .graph_capturable = false },
    };
}

fn close(ptr: *anyopaque, gpa: std.mem.Allocator) void {
    const g = of(ptr);
    if (g.comm) |*b| switch (b.*) {
        .p2p => |*p| p.deinit(),
        .rccl => |*c| c.deinit(),
    };
    g.link.close();
    g.rccl.close();
    gpa.destroy(g);
}

fn send(ptr: *anyopaque, words: []const u32) collective.LinkError!void {
    const l: *const link_mod.Link = @ptrCast(@alignCast(ptr));
    l.send(words) catch return error.LinkFailed;
}

fn recv(ptr: *anyopaque, gpa: std.mem.Allocator, out: *std.ArrayList(u32)) collective.LinkError!void {
    const l: *const link_mod.Link = @ptrCast(@alignCast(ptr));
    l.recv(gpa, out) catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else error.LinkFailed;
}

fn agree(ptr: *anyopaque, mine: collective.Step, how: collective.How) collective.LinkError!collective.Verdict {
    const l: *const link_mod.Link = @ptrCast(@alignCast(ptr));
    return l.agree(mine, how) catch error.LinkFailed;
}

fn comm(ptr: *anyopaque) *rccl_mod.Comm {
    return @ptrCast(@alignCast(ptr));
}

fn allReduce(ptr: *anyopaque, s: u64, r: u64, n: usize, dtype: collective.Dtype, stream: @import("../abi.zig").Stream) collective.Error!void {
    comm(ptr).allReduce(s, r, n, dtype, stream) catch return error.CollectiveFailed;
}

fn allGather(ptr: *anyopaque, s: u64, r: u64, n: usize, dtype: collective.Dtype, stream: @import("../abi.zig").Stream) collective.Error!void {
    comm(ptr).allGather(s, r, n, dtype, stream) catch return error.CollectiveFailed;
}

fn broadcast(ptr: *anyopaque, s: u64, r: u64, n: usize, dtype: collective.Dtype, root: usize, stream: @import("../abi.zig").Stream) collective.Error!void {
    comm(ptr).broadcast(s, r, n, dtype, root, stream) catch return error.CollectiveFailed;
}

fn p2pComm(ptr: *anyopaque) *p2p_mod.Comm {
    return @ptrCast(@alignCast(ptr));
}

fn p2pAllReduce(ptr: *anyopaque, s: u64, r: u64, n: usize, dtype: collective.Dtype, stream: @import("../abi.zig").Stream) collective.Error!void {
    p2pComm(ptr).allReduce(s, r, n, dtype, stream) catch return error.CollectiveFailed;
}

fn p2pAllGather(ptr: *anyopaque, s: u64, r: u64, n: usize, dtype: collective.Dtype, stream: @import("../abi.zig").Stream) collective.Error!void {
    p2pComm(ptr).allGather(s, r, n, dtype, stream) catch return error.CollectiveFailed;
}

fn p2pBroadcast(ptr: *anyopaque, s: u64, r: u64, n: usize, dtype: collective.Dtype, root: usize, stream: @import("../abi.zig").Stream) collective.Error!void {
    p2pComm(ptr).broadcast(s, r, n, dtype, root, stream) catch return error.CollectiveFailed;
}

/// The communicator lives with the group; the group's close destroys it.
fn closeComm(_: *anyopaque) void {}
