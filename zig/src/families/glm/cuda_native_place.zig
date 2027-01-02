//! A GLM rank's place from its resolved launch (native/cuda_launch.zig), its weight share and NCCL's rendezvous.
const std = @import("std");
const config = @import("config.zig");
const shard = @import("cuda_shard.zig");
const ranks = @import("cuda_ranks.zig");

pub const Place = struct { rank: usize, world: usize };

/// This rank's place: `o.rank` of `o.tp`, as the launch resolved them (an empty `launch_from`: none was given).
pub fn place(o: anytype) !Place {
    if (o.launch_from.len == 0) return error.NoRank;
    return checked(.{ .rank = o.rank, .world = o.tp });
}

/// A place the family serves: a rank inside its world, and at most `ranks.max_world` ranks.
pub fn checked(p: Place) !Place {
    if (p.world < 1 or p.rank >= p.world) return error.NoRank;
    if (p.world > ranks.max_world) return error.TooManyRanks;
    return p;
}

/// Bytes `layers` layers of o_proj's shards put on a rank: a cut for each share it holds, and all of sv with each.
fn heldShards(c: *const config.Config, p: Place, layers: u64) !u64 {
    const held = try @import("cuda_engine_shares.zig").held(c, p.rank, p.world);
    var layer: u64 = 0;
    for (held.first..held.first + held.count) |q| {
        const cut = try shard.Share.of(c, q, held.total);
        layer = try std.math.add(u64, layer, @import("cuda_oproj.zig").layerBytes(c.hidden, cut.mla.len() * c.v_dim));
    }
    return std.math.mul(u64, layer, layers);
}

/// Bytes this rank's weights take at most: its largest share of the tensors read, and o_proj's shards as it holds them.
pub fn weightShare(a: std.mem.Allocator, io: std.Io, dir: []const u8, total: u64, drafts: bool, rank: u32, world: u32) u64 {
    const p = checked(.{ .rank = rank, .world = world }) catch return total;
    const path = std.fs.path.join(a, &.{ dir, "config.json" }) catch return total;
    const text = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(64 << 20)) catch return total;
    const c = @import("config_dsa.zig").of(a, text) catch return total;
    const s = shard.Share.of(&c, p.rank, p.world) catch return total;
    const f = s.part(&c);
    const shards = c.dsa and @import("cuda_tfq6.zig").has(a, io, dir, &c) and (@import("cuda_oproj.zig").wanted(io, dir, &c, true) catch false);
    const thin = @import("cuda_thin_bytes.zig");
    const setting = ranks.environment("TF_GLM_LAYERS");
    const whole = thin.count(a, io, dir, total, setting, .{ .prefix = @import("cuda_weights.zig").prefixOf(&c), .layers = c.layers, .mtp = drafts and @import("cuda_mtp_load.zig").local(&c, @import("cuda_tfq3.zig").isTfq3(a, io, dir)), .oproj = !shards });
    const own = if (shards) heldShards(&c, p, thin.kept(setting, c.layers) orelse c.layers) catch |err|
        return if (err == error.Overflow) std.math.maxInt(u64) else total else 0; // a world its shares do not fit is refused by the load
    return std.math.cast(u64, @as(u128, whole) * f[0] / f[1] + own) orelse std.math.maxInt(u64);
}

test "a place inside its world of at most 16 ranks serves; a larger world is refused by name" {
    try std.testing.expectEqual(Place{ .rank = 15, .world = 16 }, try checked(.{ .rank = 15, .world = 16 }));
    try std.testing.expectError(error.TooManyRanks, checked(.{ .rank = 0, .world = 17 }));
    try std.testing.expectError(error.NoRank, checked(.{ .rank = 2, .world = 2 }));
    try std.testing.expectEqual(Place{ .rank = 1, .world = 3 }, try place(.{ .rank = @as(u32, 1), .tp = @as(u32, 3), .launch_from = "--tp" }));
    try std.testing.expectError(error.NoRank, place(.{ .rank = @as(u32, 0), .tp = @as(u32, 1), .launch_from = "" }));
}
