//! GLM's check tools meet their ranks as the server does: TF_RANK_SECRET_FILE's key proven, then NCCL's id.
const std = @import("std");
const cuda = @import("cuda");

/// `world` ranks' communicator, met as cuda_start.open meets them: the key proof, then rank 0's NCCL id, then NCCL.
pub fn open(io: std.Io, d: *const cuda.Driver, lib: *const cuda.nccl.Library, rank: usize, world: usize) !cuda.nccl.Comm {
    return meet(cuda.nccl.Comm, io, rank, world, Nccl{ .io = io, .d = d, .lib = lib, .rank = rank, .world = world }, Nccl.open);
}

/// The serving start's rank key proof, then `opener(ctx)`: nothing of NCCL is reached before the proof passes.
pub fn meet(comptime T: type, io: std.Io, rank: usize, world: usize, ctx: anytype, comptime opener: fn (@TypeOf(ctx)) anyerror!T) !T {
    try cuda.tp_watch.start(io, rank, world);
    cuda.tp_watch.ended(); // a check run, not a server: a rank that finishes first closing its line stops no other
    return opener(ctx);
}

const Nccl = struct {
    io: std.Io,
    d: *const cuda.Driver,
    lib: *const cuda.nccl.Library,
    rank: usize,
    world: usize,

    /// As GLM's serving open (cuda_native.zig): rank 0 makes the id and sends it on its lines, the others take it.
    fn open(n: Nccl) anyerror!cuda.nccl.Comm {
        var id: cuda.nccl.UniqueId = undefined;
        if (n.rank == 0) {
            try n.lib.check(n.lib.api.ncclGetUniqueId(&id), "ncclGetUniqueId");
            cuda.tp_watch.sendId(&id.internal);
        } else id.internal = try cuda.tp_watch.takeId(n.io);
        var comm: cuda.nccl.Comm = null;
        try n.lib.check(n.lib.api.ncclCommInitRank(&comm, @intCast(n.world), id, @intCast(n.rank)), "ncclCommInitRank");
        _ = try cuda.peer_fabric_nccl.verify(n.d, n.lib, comm, n.rank, n.world);
        return comm;
    }
};

const sys = @import("sys");
const posix = sys.posix;
const auth = sys.rank_auth;

/// Rank 0 on a loopback port: it takes one connection and proves its key there, as tp_line.gather does.
const Peer = struct {
    fd: posix.socket_t,
    port: u16,
    secret: auth.Secret,
    line: ?posix.socket_t = null,

    fn listen(secret: auth.Secret) !Peer {
        const rc = posix.system.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
        if (posix.errno(rc) != .SUCCESS) return error.SocketFailed;
        const fd: posix.socket_t = @intCast(rc);
        errdefer _ = posix.system.close(fd);
        var addr: posix.sockaddr.in = .{ .port = 0, .addr = std.mem.nativeToBig(u32, 0x7f000001) };
        var len: posix.socklen_t = @sizeOf(posix.sockaddr.in);
        if (posix.errno(posix.system.bind(fd, @ptrCast(&addr), len)) != .SUCCESS) return error.BindFailed;
        if (posix.errno(posix.system.listen(fd, 4)) != .SUCCESS) return error.BindFailed;
        if (posix.errno(posix.system.getsockname(fd, @ptrCast(&addr), &len)) != .SUCCESS) return error.BindFailed;
        return .{ .fd = fd, .port = std.mem.bigToNative(u16, addr.port), .secret = secret };
    }

    fn serve(p: *Peer) void {
        var fds = [_]posix.pollfd{.{ .fd = p.fd, .events = posix.POLL.IN, .revents = 0 }};
        if ((posix.poll(&fds, 10_000) catch 0) == 0) return; // no rank came: a meet that skipped the proof
        const rc = posix.system.accept(p.fd, null, null);
        if (posix.errno(rc) != .SUCCESS) return;
        const fd: posix.socket_t = @intCast(rc);
        _ = auth.accept(fd, &p.secret, &.{.liveness}, 5_000) catch {
            _ = posix.system.close(fd);
            return;
        };
        p.line = fd; // held open until the test is done: a line closing early would stop the rank under test
    }

    fn close(p: *Peer) void {
        if (p.line) |fd| _ = posix.system.close(fd);
        _ = posix.system.close(p.fd);
    }
};

/// What the tool's communicator setup would be: here it only counts that it was reached.
fn countOpen(opened: *usize) anyerror!usize {
    opened.* += 1;
    return opened.*;
}

/// This process as rank 1 of 2 with `mine` (null: TF_RANK_SECRET_FILE unset) against rank 0 holding `theirs`.
fn meetAsRankOne(mine: ?[:0]const u8, theirs: auth.Secret, opened: *usize) !usize {
    var peer = try Peer.listen(theirs);
    defer peer.close();
    var id_buf: [32]u8 = undefined;
    const id = try std.fmt.bufPrintSentinel(&id_buf, "127.0.0.1:{d}", .{peer.port - 1}, 0); // the line is port + 1
    try std.testing.expectEqual(@as(c_int, 0), sys.env.setenv("NCCL_COMM_ID", id, 1));
    defer _ = sys.env.unsetenv("NCCL_COMM_ID");
    if (mine) |path| {
        try std.testing.expectEqual(@as(c_int, 0), sys.env.setenv(auth.env_name, path, 1));
    } else _ = sys.env.unsetenv(auth.env_name);
    defer _ = sys.env.unsetenv(auth.env_name);
    const t = try std.Thread.spawn(.{}, Peer.serve, .{&peer});
    defer t.join();
    return meet(usize, std.testing.io, 1, 2, opened, countOpen);
}

test "GLM graphs: glm-graph-check's ranks refuse a missing or different rank key before the communicator opens" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    for ([_][]const u8{ "ours.key", "theirs.key" }, [_][]const u8{ "a fictional group key of 32 bytes!", "another fictional key of 32 bytes!" }) |name, text| {
        const file = try tmp.dir.createFile(io, name, .{ .permissions = .fromMode(0o600) });
        file.close(io);
        try tmp.dir.writeFile(io, .{ .sub_path = name, .data = text });
    }
    const ours = try a.dupeSentinel(u8, try tmp.dir.realPathFileAlloc(io, "ours.key", a), 0);
    const theirs = try auth.Secret.fromFile(try a.dupeSentinel(u8, try tmp.dir.realPathFileAlloc(io, "theirs.key", a), 0));
    // the rank with no key file makes its account's own key: that stays inside the fixture folder
    const before = if (std.c.getenv("HOME")) |v| try a.dupeSentinel(u8, std.mem.span(v), 0) else null;
    try std.testing.expectEqual(@as(c_int, 0), sys.env.setenv("HOME", try a.dupeSentinel(u8, std.fs.path.dirname(ours).?, 0), 1));
    defer if (before) |v| {
        _ = sys.env.setenv("HOME", v, 1);
    } else {
        _ = sys.env.unsetenv("HOME");
    };
    var opened: usize = 0;
    // a different key, then none at all: rank 1 is refused on the line, and NCCL's setup is never reached
    try std.testing.expectError(error.RankAuthWrongKey, meetAsRankOne(ours, theirs, &opened));
    try std.testing.expectError(error.RankAuthPeerHasKey, meetAsRankOne(null, theirs, &opened));
    try std.testing.expectEqual(@as(usize, 0), opened);
    // the same key on both ranks meets, and only then opens the communicator, once
    const same = try auth.Secret.fromFile(ours);
    try std.testing.expectEqual(@as(usize, 1), try meetAsRankOne(ours, same, &opened));
}
