//! Qwen4 0-ULP M=1 GDN, fused HC norm/writeback-norm, embed broadcast, and argmax CUDA launch records (nvcc 13.3).
const registry = @import("registry.zig");
const limits = @import("limits.zig");

const R = registry.CudaRecord;
const O = registry.Override;
const U = limits.Usage;

fn rec(comptime img: []const u8, comptime sym: [:0]const u8, threads: u32) R {
    return .{
        .launch = .{ .name = img ++ " " ++ sym, .symbol = sym, .image = img, .threads = threads, .min_sm = 80 },
        .usage = registry.none,
        .later_pending = true,
    };
}

fn ov(comptime img: []const u8, comptime sym: []const u8, usage: [limits.sms.len]U) O {
    return .{ .name = img ++ " " ++ sym, .usage = usage };
}

pub const cuda = [_]R{
    rec("qwen4_gdn", "qwen4_gdn_m1_step", 128),
    rec("qwen4_gdn", "qwen4_gdn_m1_norm", 128),
    rec("qwen4_hc", "tf_qwen4_hc_norm_2048_4", 256),
    rec("qwen4_hc", "tf_qwen4_hc_writeback_norm_2048_4", 256),
    rec("qwen4_hc", "tf_qwen4_embed_broadcast", 256),
    rec("qwen4_hc", "tf_qwen4_argmax_bf16_part", 256),
    rec("qwen4_hc", "tf_qwen4_argmax_bf16_final", 128),
};

/// 0-ULP Qwen4 wide GDN (#8394), fused M=1 conv save, and HC launches; resources stay pending until measured per SM.
pub const pending = [_]R{
    rec("qwen4_gdn", "qwen4_gdn_m1_step_save", 128),
    rec("qwen4_gdn", "qwen4_gdn_prepare", 128),
    rec("qwen4_gdn", "qwen4_gdn_recur", 64),
    rec("qwen4_gdn", "qwen4_gdn_recur_fast", 128),
    rec("qwen4_gdn", "qwen4_gdn_finish", 128),
    rec("qwen4_hc", "tf_qwen4_hc_writeback_norm_2048_4_fast", 256),
    rec("qwen4_hc", "tf_qwen4_hc_pointwise_vec", 256),
};

pub const cuda_133 = [_]O{
    ov("qwen4_gdn", "qwen4_gdn_m1_step", .{ .{ .regs = 32, .static = 1096, .bound = 128 }, .{ .regs = 34, .static = 1096, .bound = 128 }, .{ .regs = 34, .static = 1096, .bound = 128 }, .{ .regs = 38, .static = 1096, .bound = 128 }, .{ .regs = 38, .static = 1096, .bound = 128 } }),
    ov("qwen4_gdn", "qwen4_gdn_m1_norm", .{ .{ .regs = 22, .static = 516, .bound = 128 }, .{ .regs = 21, .static = 516, .bound = 128 }, .{ .regs = 21, .static = 516, .bound = 128 }, .{ .regs = 21, .static = 516, .bound = 128 }, .{ .regs = 21, .static = 516, .bound = 128 } }),
    ov("qwen4_hc", "tf_qwen4_hc_norm_2048_4", .{ .{ .regs = 48, .static = 1040, .bound = 256 }, .{ .regs = 48, .static = 1040, .bound = 256 }, .{ .regs = 48, .static = 1040, .bound = 256 }, .{ .regs = 48, .static = 1040, .bound = 256 }, .{ .regs = 48, .static = 1040, .bound = 256 } }),
    ov("qwen4_hc", "tf_qwen4_hc_writeback_norm_2048_4", .{ .{ .regs = 48, .static = 1040, .bound = 256 }, .{ .regs = 48, .static = 1040, .bound = 256 }, .{ .regs = 48, .static = 1040, .bound = 256 }, .{ .regs = 64, .static = 1040, .bound = 256 }, .{ .regs = 64, .static = 1040, .bound = 256 } }),
    ov("qwen4_hc", "tf_qwen4_embed_broadcast", .{ .{ .regs = 14, .static = 0, .bound = 256 }, .{ .regs = 14, .static = 0, .bound = 256 }, .{ .regs = 14, .static = 0, .bound = 256 }, .{ .regs = 10, .static = 0, .bound = 256 }, .{ .regs = 10, .static = 0, .bound = 256 } }),
    ov("qwen4_hc", "tf_qwen4_argmax_bf16_part", .{ .{ .regs = 28, .static = 128, .bound = 256 }, .{ .regs = 28, .static = 128, .bound = 256 }, .{ .regs = 28, .static = 128, .bound = 256 }, .{ .regs = 29, .static = 128, .bound = 256 }, .{ .regs = 29, .static = 128, .bound = 256 } }),
    ov("qwen4_hc", "tf_qwen4_argmax_bf16_final", .{ .{ .regs = 16, .static = 64, .bound = 128 }, .{ .regs = 16, .static = 64, .bound = 128 }, .{ .regs = 16, .static = 64, .bound = 128 }, .{ .regs = 15, .static = 64, .bound = 128 }, .{ .regs = 15, .static = 64, .bound = 128 } }),
};
