//! Gate 5 launch records for lossless 2-rank intra-node HIP P2P IPC collective kernels (p2p_comm.hip).
const limits = @import("limits.zig");
const Record = @import("hip_records.zig").Record;

const U = limits.HipUsage;

fn p2p(comptime symbol: []const u8, threads: u32, lds: u32, u: [limits.rdna.len][2]u32) Record {
    var usage: [limits.rdna.len]U = undefined;
    for (&usage, u) |*x, v| x.* = .{ .vgprs = v[0], .sgprs = v[1], .lds = lds, .private = 0, .bound = threads, .wave = 32 };
    return .{
        .launch = .{ .name = "p2p_comm " ++ symbol, .symbol = symbol, .image = "p2p_comm", .threads = threads },
        .usage = usage,
    };
}

pub const records = [_]Record{
    p2p("tf_p2p_allgather_small", 256, 4, .{ .{ 15, 29 }, .{ 15, 29 }, .{ 15, 29 }, .{ 15, 29 } }),
    p2p("tf_p2p_allreduce_small", 256, 4, .{ .{ 15, 28 }, .{ 15, 28 }, .{ 15, 28 }, .{ 15, 27 } }),
    p2p("tf_p2p_broadcast_small", 256, 4, .{ .{ 13, 27 }, .{ 13, 27 }, .{ 13, 27 }, .{ 13, 26 } }),
    p2p("tf_p2p_push_bytes", 256, 0, .{ .{ 12, 19 }, .{ 12, 22 }, .{ 12, 19 }, .{ 12, 19 } }),
    p2p("tf_p2p_sync_epoch", 32, 0, .{ .{ 2, 11 }, .{ 2, 10 }, .{ 2, 10 }, .{ 2, 10 } }),
    p2p("tf_p2p_pull_bytes", 256, 0, .{ .{ 10, 19 }, .{ 10, 19 }, .{ 10, 18 }, .{ 10, 15 } }),
    p2p("tf_p2p_reduce_large", 256, 0, .{ .{ 16, 27 }, .{ 16, 27 }, .{ 16, 27 }, .{ 16, 27 } }),
};
