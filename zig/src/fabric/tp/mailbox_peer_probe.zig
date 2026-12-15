//! Mailbox admission exercises the selected inbox and copy engine, including the return leg.
const cuda = @import("cuda");
const mailbox = @import("mailbox.zig");
const Context = struct {
    m: *mailbox.Mailbox,
    peers: mailbox.Peers,
    fn gather(raw: *anyopaque, stream: cuda.abi.Stream, mine: u64, all: u64, n: usize) !void {
        const c: *@This() = @ptrCast(@alignCast(raw));
        try c.m.allGatherBytes(mine, all, n, stream);
    }
    fn check(raw: *anyopaque) !void {
        const c: *@This() = @ptrCast(@alignCast(raw));
        try c.m.check();
    }
    fn abort(raw: *anyopaque) void {
        const c: *@This() = @ptrCast(@alignCast(raw));
        c.m.abort();
    }
    fn agree(raw: *anyopaque) !void {
        const c: *@This() = @ptrCast(@alignCast(raw));
        try c.peers.same("peer-fabric verified", "round-trip admission");
    }
};
pub fn verify(m: *mailbox.Mailbox, peers: mailbox.Peers) !void {
    if (m.world < 2) return;
    var c: Context = .{ .m = m, .peers = peers };
    const link: cuda.peer_fabric_nccl.Link = .{ .ctx = &c, .gather = Context.gather, .check = Context.check, .abort = Context.abort, .agree = Context.agree, .chunk_bytes = m.slot_bytes };
    const route: cuda.peer_fabric.Route = if (m.isDirect()) .ipc else .host;
    _ = try cuda.peer_fabric_nccl.verifyGather(m.d, null, null, m.me, m.world, route, link);
    if (m.copyEngine() and m.ce_min <= m.slot_bytes) {
        if (m.ce_min > cuda.peer_fabric.bytes) return error.PeerFabricTopology;
        m.setCopyEngineScope(true);
        defer m.setCopyEngineScope(false);
        _ = try cuda.peer_fabric_nccl.verifyGather(m.d, null, null, m.me, m.world, route, link);
    }
}

pub fn legacy(m: *mailbox.Mailbox, opts: mailbox.Options, comptime probe: anytype) !bool {
    const Work = struct {
        box: *mailbox.Mailbox,
        options: mailbox.Options,
        good: bool = false,
        fn run(w: *@This()) !void {
            w.good = try probe(w.box, w.options);
        }
    };
    var work: Work = .{ .box = m, .options = opts };
    try cuda.peer_fabric_deadline.run(cuda.peer_fabric_deadline.Clock{}, try cuda.peer_fabric_policy.timeoutMs(), cuda.peer_fabric_deadline.Stop{ .rank = m.me, .world = m.world }, &work, Work.run);
    return work.good;
}
