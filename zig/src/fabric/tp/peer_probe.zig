//! Admission for the selected fabric collective, using NCCL only for the final agreement.
const cuda = @import("cuda");
const Collective = @import("collective.zig").Collective;
const Context = struct {
    comm: Collective,
    small: @import("hybrid.zig").Small,
    fn gather(raw: *anyopaque, stream: cuda.abi.Stream, mine: u64, all: u64, n: usize) !void {
        const c: *@This() = @ptrCast(@alignCast(raw));
        try c.comm.allGather(mine, all, n, .u8, stream);
    }
    fn check(raw: *anyopaque) !void {
        const c: *@This() = @ptrCast(@alignCast(raw));
        try c.comm.check();
    }
    fn abort(raw: *anyopaque) void {
        const c: *@This() = @ptrCast(@alignCast(raw));
        switch (c.small) {
            inline else => |p| p.abort(),
        }
    }
};
pub fn verify(s: anytype, d: *const cuda.Driver) !void {
    var c: Context = .{ .comm = s.route.iface(), .small = s.route.small };
    var n = @min(s.cfg.mailbox_max_bytes, cuda.peer_fabric.bytes);
    if (s.roce_multi) |r| if (r.relay) {
        n = @min(n, r.relay_max_bytes);
    };
    n -= n % 16;
    if (n == 0) return error.PeerFabricTopology;
    _ = try cuda.peer_fabric_nccl.verifyGather(d, &s.lib, s.nccl.comm, s.cfg.rank, s.cfg.world, .link, .{ .ctx = &c, .gather = Context.gather, .check = Context.check, .abort = Context.abort, .chunk_bytes = n });
}
