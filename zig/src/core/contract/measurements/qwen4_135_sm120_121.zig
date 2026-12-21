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

// The cubin parser and SM120 driver agree on 2060 static shared bytes (cuobjdump reports 3084).

// CUDA 13.5.76 qwen4_gdn.fatbin SHA-256 96eefd9a2877d49f704d1ef9586426920e61850bc69523dd93927a0eca0d8e9f
pub const records = [_]registry.Override{
    .{ .name = "qwen4_gdn qwen4_gdn_chain", .usage = measured },
    .{ .name = "qwen4_gdn qwen4_gdn_chain_bad_nan", .usage = measured },
    .{ .name = "qwen4_gdn qwen4_gdn_chain_bad_repeat", .usage = measured },
    .{ .name = "qwen4_gdn qwen4_gdn_chain_bad_tail", .usage = bad_tail },
    .{ .name = "qwen4_gdn qwen4_gdn_chain_bad_sums", .usage = measured },
};
