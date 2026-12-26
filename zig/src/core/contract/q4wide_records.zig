//! Routed FP8 prompt launches and GB10-only BF16 projections.
const registry = @import("registry.zig");

fn record(comptime symbol: []const u8) registry.CudaRecord {
    var usage = registry.none;
    usage[4] = .{ .regs = 182, .static = 32768, .bound = 128 };
    return .{
        .launch = .{ .name = "q4wide_fp8 " ++ symbol, .symbol = symbol, .image = "q4wide_fp8", .threads = 128, .min_sm = 80 },
        .usage = usage,
        .later_pending = true,
    };
}

fn bf16(comptime symbol: []const u8, threads: u32, regs: u32, shared: u32) registry.CudaRecord {
    var usage = registry.none;
    usage[4] = .{ .regs = regs, .static = shared, .bound = threads };
    return .{
        .launch = .{ .name = "q4wide_dense " ++ symbol, .symbol = symbol, .image = "q4wide_dense", .threads = threads, .min_sm = 121, .max_sm = 121 },
        .usage = usage,
        .later_pending = true,
    };
}

pub const cuda = [_]registry.CudaRecord{
    record("tf_q4wide_up"),
    record("tf_q4wide_down"),
    bf16("tf_q4wide_bf16_64", 256, 248, 49152),
    bf16("tf_q4wide_bf16_32", 128, 179, 24576),
    bf16("tf_q4wide_bf16_tiny", 128, 36, 0),
};
