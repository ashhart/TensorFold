//! SiOQ v0.9.8 CUDA launches across the 8 fatbins; usage holds nvcc 13.0 5-SM counts (0 B spills).
const std = @import("std");
const registry = @import("registry.zig");
const limits = @import("limits.zig");

const R = registry.CudaRecord;
const U = limits.Usage;

fn rec(comptime img: []const u8, comptime sym: [:0]const u8, threads: u32, dynamic: u32, min_sm: u32, usage: [limits.sms.len]U) R {
    return .{
        .launch = .{ .name = img ++ " " ++ sym, .symbol = sym, .image = img, .threads = threads, .dynamic = dynamic, .opt_in = false, .min_sm = min_sm },
        .usage = usage,
    };
}

pub const cuda = [_]R{
    rec("sioq_hi6_decode", "tf_sioq_hi6_lut64_decode_m1", 128, 0, 80, .{ .{ .regs = 32, .static = 0, .bound = 128 }, .{ .regs = 37, .static = 0, .bound = 128 }, .{ .regs = 37, .static = 0, .bound = 128 }, .{ .regs = 39, .static = 0, .bound = 128 }, .{ .regs = 40, .static = 0, .bound = 128 } }),
    rec("sioq_hi6_decode", "tf_sioq_hi6_lut64_decode_m4", 128, 0, 80, .{ .{ .regs = 32, .static = 0, .bound = 128 }, .{ .regs = 35, .static = 0, .bound = 128 }, .{ .regs = 35, .static = 0, .bound = 128 }, .{ .regs = 40, .static = 0, .bound = 128 }, .{ .regs = 40, .static = 0, .bound = 128 } }),
    rec("sioq_hi6_decode", "tf_sioq_hi6_lut64_decode_m8", 128, 0, 80, .{ .{ .regs = 32, .static = 0, .bound = 128 }, .{ .regs = 37, .static = 0, .bound = 128 }, .{ .regs = 37, .static = 0, .bound = 128 }, .{ .regs = 40, .static = 0, .bound = 128 }, .{ .regs = 40, .static = 0, .bound = 128 } }),
    rec("sioq_hi6_decode", "tf_sioq_hi6_lut64_q4_decode_m1", 128, 0, 80, .{ .{ .regs = 32, .static = 0, .bound = 128 }, .{ .regs = 34, .static = 0, .bound = 128 }, .{ .regs = 34, .static = 0, .bound = 128 }, .{ .regs = 34, .static = 0, .bound = 128 }, .{ .regs = 39, .static = 0, .bound = 128 } }),
    rec("sioq_hi6_decode", "tf_sioq_hi6_lut64_q4_decode_m4", 128, 0, 80, .{ .{ .regs = 32, .static = 0, .bound = 128 }, .{ .regs = 35, .static = 0, .bound = 128 }, .{ .regs = 35, .static = 0, .bound = 128 }, .{ .regs = 40, .static = 0, .bound = 128 }, .{ .regs = 40, .static = 0, .bound = 128 } }),
    rec("sioq_hi6_decode", "tf_sioq_hi6_lut64_q4_decode_m8", 128, 0, 80, .{ .{ .regs = 32, .static = 0, .bound = 128 }, .{ .regs = 39, .static = 0, .bound = 128 }, .{ .regs = 39, .static = 0, .bound = 128 }, .{ .regs = 40, .static = 0, .bound = 128 }, .{ .regs = 40, .static = 0, .bound = 128 } }),
    rec("sioq_hi6_decode", "tf_sioq_hi6_unif_decode_m1", 128, 0, 80, .{ .{ .regs = 32, .static = 0, .bound = 128 }, .{ .regs = 35, .static = 0, .bound = 128 }, .{ .regs = 35, .static = 0, .bound = 128 }, .{ .regs = 38, .static = 0, .bound = 128 }, .{ .regs = 37, .static = 0, .bound = 128 } }),
    rec("sioq_hi6_decode", "tf_sioq_hi6_unif_decode_m4", 128, 0, 80, .{ .{ .regs = 32, .static = 0, .bound = 128 }, .{ .regs = 33, .static = 0, .bound = 128 }, .{ .regs = 33, .static = 0, .bound = 128 }, .{ .regs = 35, .static = 0, .bound = 128 }, .{ .regs = 37, .static = 0, .bound = 128 } }),
    rec("sioq_hi6_decode", "tf_sioq_hi6_unif_decode_m8", 128, 0, 80, .{ .{ .regs = 32, .static = 0, .bound = 128 }, .{ .regs = 35, .static = 0, .bound = 128 }, .{ .regs = 35, .static = 0, .bound = 128 }, .{ .regs = 38, .static = 0, .bound = 128 }, .{ .regs = 38, .static = 0, .bound = 128 } }),
    rec("sioq_hi6_decode", "tf_sioq_hi6_unif_q4_decode_m1", 128, 0, 80, .{ .{ .regs = 30, .static = 0, .bound = 128 }, .{ .regs = 31, .static = 0, .bound = 128 }, .{ .regs = 31, .static = 0, .bound = 128 }, .{ .regs = 32, .static = 0, .bound = 128 }, .{ .regs = 35, .static = 0, .bound = 128 } }),
    rec("sioq_hi6_decode", "tf_sioq_hi6_unif_q4_decode_m4", 128, 0, 80, .{ .{ .regs = 32, .static = 0, .bound = 128 }, .{ .regs = 34, .static = 0, .bound = 128 }, .{ .regs = 34, .static = 0, .bound = 128 }, .{ .regs = 35, .static = 0, .bound = 128 }, .{ .regs = 35, .static = 0, .bound = 128 } }),
    rec("sioq_hi6_decode", "tf_sioq_hi6_unif_q4_decode_m8", 128, 0, 80, .{ .{ .regs = 32, .static = 0, .bound = 128 }, .{ .regs = 36, .static = 0, .bound = 128 }, .{ .regs = 36, .static = 0, .bound = 128 }, .{ .regs = 37, .static = 0, .bound = 128 }, .{ .regs = 37, .static = 0, .bound = 128 } }),
    rec("sioq_hi6_prefill", "tf_sioq_bf16_tc_prefill", 256, 0, 80, .{ .{ .regs = 64, .static = 30720, .bound = 256 }, .{ .regs = 78, .static = 30720, .bound = 256 }, .{ .regs = 78, .static = 30720, .bound = 256 }, .{ .regs = 70, .static = 30720, .bound = 256 }, .{ .regs = 70, .static = 30720, .bound = 256 } }),
    rec("sioq_hi6_prefill", "tf_sioq_hi6_lut64_prefill", 256, 0, 80, .{ .{ .regs = 160, .static = 30784, .bound = 256 }, .{ .regs = 160, .static = 30784, .bound = 256 }, .{ .regs = 160, .static = 30784, .bound = 256 }, .{ .regs = 128, .static = 30784, .bound = 256 }, .{ .regs = 128, .static = 30784, .bound = 256 } }),
    rec("sioq_hi6_prefill", "tf_sioq_hi6_lut64_q4_prefill", 256, 0, 80, .{ .{ .regs = 136, .static = 30784, .bound = 256 }, .{ .regs = 136, .static = 30784, .bound = 256 }, .{ .regs = 136, .static = 30784, .bound = 256 }, .{ .regs = 122, .static = 30784, .bound = 256 }, .{ .regs = 122, .static = 30784, .bound = 256 } }),
    rec("sioq_hi6_prefill", "tf_sioq_hi6_unif_prefill", 256, 0, 80, .{ .{ .regs = 160, .static = 30720, .bound = 256 }, .{ .regs = 160, .static = 30720, .bound = 256 }, .{ .regs = 160, .static = 30720, .bound = 256 }, .{ .regs = 127, .static = 30720, .bound = 256 }, .{ .regs = 127, .static = 30720, .bound = 256 } }),
    rec("sioq_hi6_prefill", "tf_sioq_hi6_unif_q4_prefill", 256, 0, 80, .{ .{ .regs = 162, .static = 30720, .bound = 256 }, .{ .regs = 162, .static = 30720, .bound = 256 }, .{ .regs = 162, .static = 30720, .bound = 256 }, .{ .regs = 152, .static = 30720, .bound = 256 }, .{ .regs = 152, .static = 30720, .bound = 256 } }),
    rec("sioq_hi6_quant", "tf_sioq_fwht128_quant_i8_blk128", 128, 0, 80, .{ .{ .regs = 29, .static = 0, .bound = 128 }, .{ .regs = 30, .static = 0, .bound = 128 }, .{ .regs = 30, .static = 0, .bound = 128 }, .{ .regs = 40, .static = 0, .bound = 128 }, .{ .regs = 40, .static = 0, .bound = 128 } }),
    rec("sioq_hi6_quant", "tf_sioq_fwht128_quant_i8_row", 128, 0, 80, .{ .{ .regs = 30, .static = 16, .bound = 128 }, .{ .regs = 33, .static = 16, .bound = 128 }, .{ .regs = 33, .static = 16, .bound = 128 }, .{ .regs = 40, .static = 16, .bound = 128 }, .{ .regs = 40, .static = 16, .bound = 128 } }),
    rec("sioq_hi6_quant", "tf_sioq_rmsnorm_fwht128_quant_i8_blk128", 128, 0, 80, .{ .{ .regs = 32, .static = 16, .bound = 128 }, .{ .regs = 42, .static = 16, .bound = 128 }, .{ .regs = 42, .static = 16, .bound = 128 }, .{ .regs = 40, .static = 16, .bound = 128 }, .{ .regs = 40, .static = 16, .bound = 128 } }),
    rec("sioq_hi6_reset", "tf_sioq_reset_nvfp4r_decode_m1", 128, 0, 80, .{ .{ .regs = 32, .static = 0, .bound = 128 }, .{ .regs = 40, .static = 0, .bound = 128 }, .{ .regs = 40, .static = 0, .bound = 128 }, .{ .regs = 40, .static = 0, .bound = 128 }, .{ .regs = 40, .static = 0, .bound = 128 } }),
    rec("sioq_hi6_reset", "tf_sioq_reset_nvfp4r_decode_m2", 128, 0, 80, .{ .{ .regs = 48, .static = 0, .bound = 128 }, .{ .regs = 48, .static = 0, .bound = 128 }, .{ .regs = 48, .static = 0, .bound = 128 }, .{ .regs = 46, .static = 0, .bound = 128 }, .{ .regs = 46, .static = 0, .bound = 128 } }),
    rec("sioq_hi6_reset", "tf_sioq_reset_nvfp4r_decode_m4", 128, 0, 80, .{ .{ .regs = 56, .static = 0, .bound = 128 }, .{ .regs = 54, .static = 0, .bound = 128 }, .{ .regs = 54, .static = 0, .bound = 128 }, .{ .regs = 56, .static = 0, .bound = 128 }, .{ .regs = 56, .static = 0, .bound = 128 } }),
    rec("sioq_hi6_reset", "tf_sioq_reset_nvfp4r_decode_m8", 128, 0, 80, .{ .{ .regs = 56, .static = 0, .bound = 128 }, .{ .regs = 55, .static = 0, .bound = 128 }, .{ .regs = 55, .static = 0, .bound = 128 }, .{ .regs = 52, .static = 0, .bound = 128 }, .{ .regs = 52, .static = 0, .bound = 128 } }),
    rec("sioq_hsq4_decode", "tf_sioq_hsq4_g16_decode_m1_blk128", 128, 0, 80, .{ .{ .regs = 32, .static = 256, .bound = 128 }, .{ .regs = 40, .static = 256, .bound = 128 }, .{ .regs = 40, .static = 256, .bound = 128 }, .{ .regs = 40, .static = 256, .bound = 128 }, .{ .regs = 40, .static = 256, .bound = 128 } }),
    rec("sioq_hsq4_decode", "tf_sioq_hsq4_g16_decode_m1_rot", 128, 0, 80, .{ .{ .regs = 32, .static = 256, .bound = 128 }, .{ .regs = 37, .static = 256, .bound = 128 }, .{ .regs = 37, .static = 256, .bound = 128 }, .{ .regs = 40, .static = 256, .bound = 128 }, .{ .regs = 39, .static = 256, .bound = 128 } }),
    rec("sioq_hsq4_decode", "tf_sioq_hsq4_g16_decode_m4_blk128", 128, 0, 80, .{ .{ .regs = 32, .static = 256, .bound = 128 }, .{ .regs = 36, .static = 256, .bound = 128 }, .{ .regs = 36, .static = 256, .bound = 128 }, .{ .regs = 35, .static = 256, .bound = 128 }, .{ .regs = 40, .static = 256, .bound = 128 } }),
    rec("sioq_hsq4_decode", "tf_sioq_hsq4_g16_decode_m4_rot", 128, 0, 80, .{ .{ .regs = 28, .static = 256, .bound = 128 }, .{ .regs = 29, .static = 256, .bound = 128 }, .{ .regs = 29, .static = 256, .bound = 128 }, .{ .regs = 33, .static = 256, .bound = 128 }, .{ .regs = 36, .static = 256, .bound = 128 } }),
    rec("sioq_hsq4_decode", "tf_sioq_hsq4_g16_decode_m8_blk128", 128, 0, 80, .{ .{ .regs = 32, .static = 256, .bound = 128 }, .{ .regs = 40, .static = 256, .bound = 128 }, .{ .regs = 40, .static = 256, .bound = 128 }, .{ .regs = 40, .static = 256, .bound = 128 }, .{ .regs = 40, .static = 256, .bound = 128 } }),
    rec("sioq_hsq4_decode", "tf_sioq_hsq4_g16_decode_m8_rot", 128, 0, 80, .{ .{ .regs = 32, .static = 256, .bound = 128 }, .{ .regs = 38, .static = 256, .bound = 128 }, .{ .regs = 38, .static = 256, .bound = 128 }, .{ .regs = 37, .static = 256, .bound = 128 }, .{ .regs = 38, .static = 256, .bound = 128 } }),
    rec("sioq_hsq4_moe", "tf_sioq_hsq4_moe_down", 128, 0, 80, .{ .{ .regs = 47, .static = 128, .bound = 128 }, .{ .regs = 48, .static = 128, .bound = 128 }, .{ .regs = 48, .static = 128, .bound = 128 }, .{ .regs = 48, .static = 128, .bound = 128 }, .{ .regs = 48, .static = 128, .bound = 128 } }),
    rec("sioq_hsq4_moe", "tf_sioq_hsq4_moe_gate_up_swiglu", 128, 0, 80, .{ .{ .regs = 50, .static = 128, .bound = 128 }, .{ .regs = 48, .static = 128, .bound = 128 }, .{ .regs = 48, .static = 128, .bound = 128 }, .{ .regs = 50, .static = 128, .bound = 128 }, .{ .regs = 50, .static = 128, .bound = 128 } }),
    rec("sioq_hsq4_prefill", "tf_sioq_hsq4_g16_prefill_blk128", 256, 0, 80, .{ .{ .regs = 96, .static = 30976, .bound = 256 }, .{ .regs = 94, .static = 30976, .bound = 256 }, .{ .regs = 94, .static = 30976, .bound = 256 }, .{ .regs = 126, .static = 30976, .bound = 256 }, .{ .regs = 126, .static = 30976, .bound = 256 } }),
    rec("sioq_hsq4_prefill", "tf_sioq_hsq4_g16_prefill_rot", 256, 0, 80, .{ .{ .regs = 64, .static = 30976, .bound = 256 }, .{ .regs = 80, .static = 30976, .bound = 256 }, .{ .regs = 80, .static = 30976, .bound = 256 }, .{ .regs = 76, .static = 30976, .bound = 256 }, .{ .regs = 76, .static = 30976, .bound = 256 } }),
    rec("sioq_hsq4_quant", "tf_sioq_bcast_row_scales", 256, 0, 80, .{ .{ .regs = 8, .static = 0, .bound = 256 }, .{ .regs = 8, .static = 0, .bound = 256 }, .{ .regs = 8, .static = 0, .bound = 256 }, .{ .regs = 10, .static = 0, .bound = 256 }, .{ .regs = 10, .static = 0, .bound = 256 } }),
    rec("sioq_hsq4_quant", "tf_sioq_bf16_fwht_quant_i8", 128, 0, 80, .{ .{ .regs = 32, .static = 16, .bound = 128 }, .{ .regs = 35, .static = 16, .bound = 128 }, .{ .regs = 35, .static = 16, .bound = 128 }, .{ .regs = 37, .static = 16, .bound = 128 }, .{ .regs = 37, .static = 16, .bound = 128 } }),
    rec("sioq_hsq4_quant", "tf_sioq_f32_fwht_quant_i8", 128, 0, 80, .{ .{ .regs = 32, .static = 16, .bound = 128 }, .{ .regs = 44, .static = 16, .bound = 128 }, .{ .regs = 44, .static = 16, .bound = 128 }, .{ .regs = 39, .static = 16, .bound = 128 }, .{ .regs = 39, .static = 16, .bound = 128 } }),
    rec("sioq_hsq4_quant", "tf_sioq_f32_to_out", 256, 0, 80, .{ .{ .regs = 12, .static = 0, .bound = 256 }, .{ .regs = 12, .static = 0, .bound = 256 }, .{ .regs = 12, .static = 0, .bound = 256 }, .{ .regs = 10, .static = 0, .bound = 256 }, .{ .regs = 10, .static = 0, .bound = 256 } }),
};

test "sioq cuda records: every launch is unique, registered once, and fits every SM" {
    for (cuda, 0..) |r, i| {
        for (cuda[i + 1 ..]) |t| try std.testing.expect(!std.mem.eql(u8, r.launch.symbol, t.launch.symbol));
        var found: usize = 0;
        for (registry.all_cuda) |active| found += @intFromBool(std.mem.eql(u8, active.launch.name, r.launch.name));
        try std.testing.expectEqual(@as(usize, 1), found);
        try std.testing.expectEqual(@as(usize, 0), try registry.checkCuda(std.testing.allocator, &.{r}, true));
    }
}
