//! Routed Qwen4 kernels in the HC image. Their five-SM receipts are specific to nvcc 13.0.
const registry = @import("registry.zig");

fn record(comptime symbol: []const u8, threads: u32) registry.CudaRecord {
    return .{ .launch = .{ .name = "qwen4_hc " ++ symbol, .symbol = symbol, .image = "qwen4_hc", .threads = threads }, .usage = registry.none, .later_pending = true };
}

pub const cuda = [_]registry.CudaRecord{
    .{ .launch = .{ .name = "qwen4_hc q4_exlr8_jobs", .symbol = "q4_exlr8_jobs", .image = "qwen4_hc", .threads = 32 }, .usage = .{ .{ .regs = 0, .static = 0, .bound = 0 }, .{ .regs = 0, .static = 0, .bound = 0 }, .{ .regs = 0, .static = 0, .bound = 0 }, .{ .regs = 0, .static = 0, .bound = 0 }, .{ .regs = 36, .static = 0, .bound = 32 } }, .later_pending = true },
    record("q4_route_ranked", 256),
    record("q4_route_ranked_bad_nan", 256),
    record("q4_route_ranked_bad_repeat", 256),
    record("q4_route_ranked_bad_tail", 256),
    record("q4_route_ranked_bad_sums", 256),
    record("q4_mix", 128),
    record("q4_mix_bad_nan", 128),
    record("q4_mix_bad_repeat", 128),
    record("q4_mix_bad_tail", 128),
    record("q4_mix_bad_sums", 128),
    record("q4_mix_exl3", 128),
    record("q4_mix_exl3_bad_nan", 128),
    record("q4_mix_exl3_bad_repeat", 128),
    record("q4_mix_exl3_bad_tail", 128),
    record("q4_mix_exl3_bad_sums", 128),
};
