//! NemoChonk SM12.1 Pixtral vision encoder CUDA launches (nc_vision.cu): sm_121 images only.
const std = @import("std");
const registry = @import("registry.zig");
const limits = @import("limits.zig");

const U = limits.Usage;
const off: U = .{ .regs = 0, .static = 0, .bound = 0 };

fn on121(regs: u32, static: u32, bound: u32) [limits.sms.len]U {
    return .{ off, off, off, off, .{ .regs = regs, .static = static, .bound = bound } };
}

fn launch(comptime symbol: []const u8, threads: u32) limits.CudaLaunch {
    return .{
        .name = "nc_vision " ++ symbol,
        .symbol = symbol,
        .image = "nc_vision",
        .threads = threads,
        .min_sm = 121,
        .max_sm = 121,
    };
}

/// nvcc 13.0.88 and 13.2.86 compiled usage on sm_121 (exact measurements from cuobjdump / kernel-contract-limits).
pub const cuda = [_]registry.CudaRecord{
    .{ .launch = launch("nc_scatter_vis_wide", 256), .usage = on121(16, 0, 256) },
    .{ .launch = launch("nc_vis_rmsnorm", 256), .usage = on121(40, 32, 256) },
    .{ .launch = launch("nc_vis_add_rmsnorm", 256), .usage = on121(40, 32, 256) },
    .{ .launch = launch("nc_vis_add_inplace", 256), .usage = on121(15, 0, 256) },
    .{ .launch = launch("nc_vis_rope2d_pack", 64), .usage = on121(26, 0, 64) },
    .{ .launch = launch("nc_vis_attn", 128), .usage = on121(29, 0, 128) },
    .{ .launch = launch("nc_vis_swiglu", 256), .usage = on121(22, 0, 256) },
    .{ .launch = launch("nc_vis_patch_merge", 256), .usage = on121(12, 0, 256) },
    .{ .launch = launch("nc_vis_gelu_tanh", 256), .usage = on121(26, 0, 256) },
};

/// nvcc 13.2.86 overrides on sm_121 where compiled usage differs from nvcc 13.0.
pub const cuda_132 = [_]registry.Override{};

test "nemochonk vision launches: sm_121 only, all 9 kernels fit" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 9), cuda.len);
    for (cuda) |r| for (limits.sms, r.usage) |sm, u| {
        try t.expectEqual(sm.sm == 121, registry.targetDecision(r, sm, u) == .applicable);
        try t.expectEqual(sm.sm == 121, u.bound > 0);
    };
    try t.expectEqual(@as(usize, 0), try registry.checkCuda(t.allocator, &cuda, true));
    for (cuda_132) |o| {
        const r = for (cuda) |x| {
            if (std.mem.eql(u8, x.launch.name, o.name)) break x;
        } else return error.UnregisteredOverride;
        try t.expectEqual(r.usage[4].bound, o.usage[4].bound);
    }
}
