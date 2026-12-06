//! One-row direct expert kernels; no nvcc resource receipt has been supplied yet.
const r = @import("registry.zig");
pub const cuda = blk: {
    var records: [2]r.CudaRecord = undefined;
    for (.{ "q4_moe_decode_gu", "q4_moe_decode_down" }, 0..) |symbol, i|
        records[i] = .{ .launch = .{ .name = "qwen4_moe_decode " ++ symbol, .image = "qwen4_moe_decode", .symbol = symbol, .threads = 256, .min_sm = 80 }, .usage = r.none, .later_pending = true };
    break :blk records;
};
