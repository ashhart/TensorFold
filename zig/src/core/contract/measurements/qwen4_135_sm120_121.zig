//! CUDA 13.5.79 qwen4_gdn resources for sm_120 and sm_121.
const registry = @import("../registry.zig");
const limits = @import("../limits.zig");
const Usage = limits.Usage;
const measured = [limits.sms.len]Usage{
    .{ .regs = 0, .static = 0 },
    .{ .regs = 0, .static = 0 },
    .{ .regs = 0, .static = 0 },
    .{ .regs = 64, .static = 2060, .bound = 1024 },
    .{ .regs = 64, .static = 2060, .bound = 1024 },
};
const bad_tail = [limits.sms.len]Usage{
    .{ .regs = 0, .static = 0 },
    .{ .regs = 0, .static = 0 },
    .{ .regs = 0, .static = 0 },
    .{ .regs = 61, .static = 2060, .bound = 1024 },
    .{ .regs = 61, .static = 2060, .bound = 1024 },
};
const m1_step = [limits.sms.len]Usage{
    .{ .regs = 0, .static = 0 },
    .{ .regs = 0, .static = 0 },
    .{ .regs = 0, .static = 0 },
    .{ .regs = 38, .static = 1096, .bound = 128, .local = 0 },
    .{ .regs = 38, .static = 1096, .bound = 128, .local = 0 },
};
const m1_step_save = m1_step;
const m1_norm = [limits.sms.len]Usage{
    .{ .regs = 0, .static = 0 },
    .{ .regs = 0, .static = 0 },
    .{ .regs = 0, .static = 0 },
    .{ .regs = 21, .static = 516, .bound = 128, .local = 0 },
    .{ .regs = 21, .static = 516, .bound = 128, .local = 0 },
};
const prepare = [limits.sms.len]Usage{
    .{ .regs = 0, .static = 0 },
    .{ .regs = 0, .static = 0 },
    .{ .regs = 0, .static = 0 },
    .{ .regs = 53, .static = 0, .bound = 128, .local = 0 },
    .{ .regs = 53, .static = 0, .bound = 128, .local = 0 },
};
const recur = [limits.sms.len]Usage{
    .{ .regs = 0, .static = 0 },
    .{ .regs = 0, .static = 0 },
    .{ .regs = 0, .static = 0 },
    .{ .regs = 80, .static = 0, .bound = 64, .local = 0 },
    .{ .regs = 80, .static = 0, .bound = 64, .local = 0 },
};
const recur_fast = [limits.sms.len]Usage{
    .{ .regs = 0, .static = 0 },
    .{ .regs = 0, .static = 0 },
    .{ .regs = 0, .static = 0 },
    .{ .regs = 64, .static = 8384, .bound = 128, .local = 0 },
    .{ .regs = 64, .static = 8384, .bound = 128, .local = 0 },
};
const finish = [limits.sms.len]Usage{
    .{ .regs = 0, .static = 0 },
    .{ .regs = 0, .static = 0 },
    .{ .regs = 0, .static = 0 },
    .{ .regs = 22, .static = 516, .bound = 128, .local = 0 },
    .{ .regs = 22, .static = 516, .bound = 128, .local = 0 },
};

// The cubin parser and SM120 driver agree on 2060 static shared bytes (cuobjdump reports 3084).

// CUDA 13.5.79 qwen4_gdn.fatbin SHA-256 d4615ce7aa8f17d9b3eebcb7a7a8ca9326679670f102e951de7419aa2ae10845
pub const records = [_]registry.Override{
    .{ .name = "qwen4_gdn qwen4_gdn_m1_step", .usage = m1_step },
    .{ .name = "qwen4_gdn qwen4_gdn_m1_norm", .usage = m1_norm },
    .{ .name = "qwen4_gdn qwen4_gdn_m1_step_save", .usage = m1_step_save },
    .{ .name = "qwen4_gdn qwen4_gdn_prepare", .usage = prepare },
    .{ .name = "qwen4_gdn qwen4_gdn_recur", .usage = recur },
    .{ .name = "qwen4_gdn qwen4_gdn_recur_fast", .usage = recur_fast },
    .{ .name = "qwen4_gdn qwen4_gdn_finish", .usage = finish },
    .{ .name = "qwen4_gdn qwen4_gdn_chain", .usage = measured },
    .{ .name = "qwen4_gdn qwen4_gdn_chain_bad_nan", .usage = measured },
    .{ .name = "qwen4_gdn qwen4_gdn_chain_bad_repeat", .usage = measured },
    .{ .name = "qwen4_gdn qwen4_gdn_chain_bad_tail", .usage = bad_tail },
    .{ .name = "qwen4_gdn qwen4_gdn_chain_bad_sums", .usage = measured },
};
