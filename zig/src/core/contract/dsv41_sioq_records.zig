//! DeepSeek-V4.1 SiOQ Round 2/3 CTA-tiled CUDA launches (`dsv41_sioq_cpt.cu`, sm_121a only). Covers the 4 Round 2/3
const registry = @import("registry.zig");
const U = @import("limits.zig").Usage;
const off: U = .{ .regs = 0, .static = 0, .bound = 0 };

fn on121(regs: u32, static: u32, bound: u32) [5]U {
    return .{ off, off, off, off, .{ .regs = regs, .static = static, .bound = bound } };
}

fn launch(comptime symbol: []const u8, threads: u32, dynamic: u32) @import("limits.zig").CudaLaunch {
    return .{
        .name = "dsv41_sioq_cpt " ++ symbol,
        .symbol = symbol,
        .image = "dsv41_sioq_cpt",
        .threads = threads,
        .dynamic = dynamic,
        .opt_in = dynamic > 48 * 1024,
        .min_sm = 121,
    };
}

pub const cuda = [_]registry.CudaRecord{
    .{ .launch = launch("tf_dsv41_sioq_hot_gateup_cta", 32, 26368), .usage = on121(128, 0, 32) },
    .{ .launch = launch("tf_dsv41_sioq_hot_down_cta", 32, 17664), .usage = on121(75, 0, 32) },
    .{ .launch = launch("tf_dsv41_sioq_cpt_gateup_cta", 256, 0), .usage = on121(128, 40960, 256) },
    .{ .launch = launch("tf_dsv41_sioq_cpt_down_cta", 256, 0), .usage = on121(128, 40960, 256) },
};

test "dsv41 sioq Round 2/3 CTA launches: sm_121 only, registered in all_cuda, and pass Gate 5 limits" {
    const std = @import("std");
    const t = std.testing;
    const limits = @import("limits.zig");
    for (cuda) |r| {
        var found: usize = 0;
        for (registry.all_cuda) |active| {
            if (std.mem.eql(u8, active.launch.image, r.launch.image) and
                std.mem.eql(u8, active.launch.symbol, r.launch.symbol))
            {
                found += 1;
            }
        }
        try t.expectEqual(@as(usize, 1), found);
        for (limits.sms, r.usage) |sm, u| {
            try t.expectEqual(sm.sm == 121, registry.targetDecision(r, sm, u) == .applicable);
            try t.expectEqual(sm.sm == 121, u.bound > 0);
        }
    }
    try t.expectEqual(@as(usize, 0), try registry.checkCuda(t.allocator, &cuda, true));
}
