//! Qwen4 routed FP8 prompt launches through Fp8Experts.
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

pub const cuda = [_]registry.CudaRecord{
    record("tf_q4wide_up"),
    record("tf_q4wide_down"),
};
