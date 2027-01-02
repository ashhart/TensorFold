//! NemoChonk EXL3 (6/4/3 mcg dense, 4/3 mcg + 3.5/2.5 mul1 MoE) CUDA launches for gate 5.
const std = @import("std");
const registry = @import("registry.zig");
const limits = @import("limits.zig");

const R = registry.CudaRecord;
const pending: [limits.sms.len]limits.Usage = @splat(.{ .regs = 0, .static = 0, .bound = 0 });

fn rec(comptime img: []const u8, comptime sym: [:0]const u8, threads: u32) R {
    return .{
        .launch = .{ .name = img ++ " " ++ sym, .symbol = sym, .image = img, .threads = threads, .min_sm = 80 },
        .usage = pending,
        .later_pending = true,
    };
}

/// Usage zero for nvcc 13.0/13.2 (pending); nvcc 13.3 five-SM receipts live in measurements/pending_133.zig.
pub const records = [_]R{
    // nc_exl3_dense
    rec("nc_exl3_dense", "nc_exl3_rot_in", 128),
    rec("nc_exl3_dense", "nc_exl3_rot_out", 128),
    rec("nc_exl3_dense", "nc_exl3_rot_out_relu2_rot_in", 128),
    rec("nc_exl3_dense", "nc_exl3_k6_small_m4", 128),
    rec("nc_exl3_dense", "nc_exl3_k6_small_m8", 128),
    rec("nc_exl3_dense", "nc_exl3_k6_small", 128),
    rec("nc_exl3_dense", "nc_exl3_k4_small_m4", 128),
    rec("nc_exl3_dense", "nc_exl3_k4_small_m8", 128),
    rec("nc_exl3_dense", "nc_exl3_k4_small", 128),
    rec("nc_exl3_dense", "nc_exl3_k3_small_m4", 128),
    rec("nc_exl3_dense", "nc_exl3_k3_small_m8", 128),
    rec("nc_exl3_dense", "nc_exl3_k3_small", 128),
    rec("nc_exl3_dense", "nc_exl3_k6_p64", 256),
    rec("nc_exl3_dense", "nc_exl3_k4_p64", 256),
    rec("nc_exl3_dense", "nc_exl3_k3_p64", 256),
    // nc_exl3_moe_dec
    rec("nc_exl3_moe_dec", "nc_xp_exl3_bucket", 256),
    rec("nc_exl3_moe_dec", "nc_xp_exl3_gather_x", 128),
    rec("nc_exl3_moe_dec", "nc_xp_exl3_act_rot_in", 128),
    rec("nc_exl3_moe_dec", "nc_xp_exl3_w2_out", 128),
    rec("nc_exl3_moe_dec", "nc_xp_exl3_combine_local", 256),
    rec("nc_exl3_moe_dec", "nc_xp_exl3_w2_out_combine", 32),
    rec("nc_exl3_moe_dec", "nc_xp_exl3_w1_m4", 256),
    rec("nc_exl3_moe_dec", "nc_xp_exl3_w1_m8", 256),
    rec("nc_exl3_moe_dec", "nc_xp_exl3_w1_m16", 256),
    rec("nc_exl3_moe_dec", "nc_xp_exl3_w2_m4", 256),
    rec("nc_exl3_moe_dec", "nc_xp_exl3_w2_m8", 256),
    rec("nc_exl3_moe_dec", "nc_xp_exl3_w2_m16", 256),
    rec("nc_exl3_moe_dec", "nc_xp_exl3_k3p5_w1_m4", 256),
    rec("nc_exl3_moe_dec", "nc_xp_exl3_k3p5_w1_m8", 256),
    rec("nc_exl3_moe_dec", "nc_xp_exl3_k3p5_w1_m16", 256),
    rec("nc_exl3_moe_dec", "nc_xp_exl3_k3p5_w2_m4", 256),
    rec("nc_exl3_moe_dec", "nc_xp_exl3_k3p5_w2_m8", 256),
    rec("nc_exl3_moe_dec", "nc_xp_exl3_k3p5_w2_m16", 256),
    rec("nc_exl3_moe_dec", "nc_xp_exl3_k3_w1_m4", 256),
    rec("nc_exl3_moe_dec", "nc_xp_exl3_k3_w1_m8", 256),
    rec("nc_exl3_moe_dec", "nc_xp_exl3_k3_w1_m16", 256),
    rec("nc_exl3_moe_dec", "nc_xp_exl3_k3_w2_m4", 256),
    rec("nc_exl3_moe_dec", "nc_xp_exl3_k3_w2_m8", 256),
    rec("nc_exl3_moe_dec", "nc_xp_exl3_k3_w2_m16", 256),
    rec("nc_exl3_moe_dec", "nc_xp_exl3_k2p5_w1_m4", 256),
    rec("nc_exl3_moe_dec", "nc_xp_exl3_k2p5_w1_m8", 256),
    rec("nc_exl3_moe_dec", "nc_xp_exl3_k2p5_w1_m16", 256),
    rec("nc_exl3_moe_dec", "nc_xp_exl3_k2p5_w2_m4", 256),
    rec("nc_exl3_moe_dec", "nc_xp_exl3_k2p5_w2_m8", 256),
    rec("nc_exl3_moe_dec", "nc_xp_exl3_k2p5_w2_m16", 256),
    rec("nc_exl3_moe_dec", "nc_rms_norm_f32_to_bf16", 256),
    // nc_exl3_moe_prefill
    rec("nc_exl3_moe_prefill", "nc_xp_exl3_w1_p64", 256),
    rec("nc_exl3_moe_prefill", "nc_xp_exl3_w2_p64", 256),
    rec("nc_exl3_moe_prefill", "nc_xp_exl3_k3p5_w1_p64", 256),
    rec("nc_exl3_moe_prefill", "nc_xp_exl3_k3p5_w2_p64", 256),
    rec("nc_exl3_moe_prefill", "nc_xp_exl3_k3_w1_p64", 256),
    rec("nc_exl3_moe_prefill", "nc_xp_exl3_k3_w2_p64", 256),
    rec("nc_exl3_moe_prefill", "nc_xp_exl3_k2p5_w1_p64", 256),
    rec("nc_exl3_moe_prefill", "nc_xp_exl3_k2p5_w2_p64", 256),
};

test "NemoChonk EXL3 CUDA: every launch is unique, registered once, and fits every SM on nvcc 13.3" {
    for (records, 0..) |r, i| {
        for (records[i + 1 ..]) |t| try std.testing.expect(!std.mem.eql(u8, r.launch.symbol, t.launch.symbol));
        var found: usize = 0;
        for (registry.all_cuda) |active| found += @intFromBool(std.mem.eql(u8, active.launch.name, r.launch.name));
        try std.testing.expectEqual(@as(usize, 1), found);
        const usage_133 = registry.usageFor(r, .{ .major = 13, .minor = 3 });
        for (usage_133) |u| try std.testing.expect(u.regs > 0);
        try std.testing.expectEqual(@as(usize, 0), try registry.checkCuda(std.testing.allocator, &.{.{ .launch = r.launch, .usage = usage_133 }}, true));
    }
}
