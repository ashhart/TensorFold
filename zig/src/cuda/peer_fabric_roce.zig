//! Direct RoCE gathers use the same echo admission as CUDA IPC and NCCL.
const driver = @import("driver.zig");
const nccl = @import("nccl.zig");
const roce = @import("roce.zig");
const abi = @import("abi.zig");
pub fn verify(d: *const driver.Driver, lib: *const nccl.Library, comm: nccl.Comm, rank: usize, world: usize, r: *roce.Gather) !void {
    const Call = struct {
        fn gather(raw: *anyopaque, stream: abi.Stream, mine: u64, all: u64, n: usize) !void {
            const wire: *roce.Gather = @ptrCast(@alignCast(raw));
            try wire.gather(stream, mine, all, n);
        }
        fn check(raw: *anyopaque) !void {
            const wire: *roce.Gather = @ptrCast(@alignCast(raw));
            try wire.check();
        }
        fn abort(_: *anyopaque) void {}
    };
    const n = @min(r.max_bytes, @import("peer_fabric.zig").bytes) / 16 * 16;
    if (n == 0) return error.PeerFabricTopology;
    _ = try @import("peer_fabric_nccl.zig").verifyGather(d, lib, comm, rank, world, .link, .{ .ctx = r, .gather = Call.gather, .check = Call.check, .abort = Call.abort, .chunk_bytes = n });
}
