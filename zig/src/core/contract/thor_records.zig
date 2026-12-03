//! AGX Thor (sm_110) kernel launches: launched on compute capability 11.0 alone (only_sm = 110).
//! On sm_80/86/89/120/121 they are not launched (N/A); on sm_110 limits are checked against the compiled cubins.
const std = @import("std");
const limits = @import("limits.zig");
const registry = @import("registry.zig");
const CudaRecord = registry.CudaRecord;

/// A prompt QSA selection config (cuda_thor_select.zig): threads, no dynamic shared bytes.
fn sel(comptime symbol: []const u8, threads: u32) CudaRecord {
    return .{
        .launch = .{ .name = "thor_select " ++ symbol, .symbol = symbol, .image = "thor_select", .threads = threads, .only_sm = 110 },
        .usage = registry.none,
    };
}

pub const cuda = [_]CudaRecord{
    sel("tf_thor_select_128_8", 128),
    sel("tf_thor_select_128_16", 128),
    sel("tf_thor_select_256_16", 256),
    sel("tf_thor_select_256_32", 256),
    sel("tf_thor_select_512_32", 512),
    sel("tf_thor_select_512_64", 512),
};

test "Thor launches count on sm_110 alone and are not launched on release SMs" {
    for (cuda) |r| {
        for (limits.sms, r.usage) |t, u| {
            try std.testing.expectEqual(registry.TargetDecision.not_launched, registry.targetDecision(r, t, u));
        }
        try std.testing.expectEqual(registry.TargetDecision.applicable, registry.targetDecision(r, limits.thor, .{ .regs = 64, .static = 8248, .bound = r.launch.threads }));
    }
    try std.testing.expectEqual(@as(usize, 0), try registry.checkCuda(std.testing.allocator, &cuda, true));
}
