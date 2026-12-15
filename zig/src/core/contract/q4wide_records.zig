//! Routed FP8 prompt launches, GB10-only BF16 projections and HC norm, and the final-only prompt GDN image.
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

/// sm_121 usage from nvcc 13.0.88; min_sm 121 marks a kernel that loads only on sm_121.
fn sm121(comptime image: []const u8, comptime symbol: []const u8, threads: u32, regs: u32, shared: u32, min_sm: u32) registry.CudaRecord {
    var usage = registry.none;
    usage[4] = .{ .regs = regs, .static = shared, .bound = threads };
    return .{
        .launch = .{ .name = image ++ " " ++ symbol, .symbol = symbol, .image = image, .threads = threads, .min_sm = min_sm, .max_sm = if (min_sm == 121) 121 else 0 },
        .usage = usage,
        .later_pending = true,
    };
}

pub const cuda = [_]registry.CudaRecord{
    record("tf_q4wide_up"),
    record("tf_q4wide_down"),
    sm121("q4wide_dense", "tf_q4wide_bf16_64", 256, 248, 49152, 121),
    sm121("q4wide_dense", "tf_q4wide_bf16_32", 128, 179, 24576, 121),
    sm121("q4wide_dense", "tf_q4wide_bf16_tiny", 128, 36, 0, 121),
    sm121("q4wide_dense", "tf_q4wide_hc_norm", 256, 38, 260, 121),
    sm121("qwen4_prompt_state", "qwen4_gdn_prompt", 1024, 61, 2060, 80),
    sm121("qwen4_prompt_state", "qwen4_gdn_prepare", 128, 53, 0, 121),
    sm121("qwen4_prompt_state", "qwen4_gdn_recur", 64, 80, 0, 121),
    sm121("qwen4_prompt_state", "qwen4_gdn_finish", 128, 19, 516, 121),
};
