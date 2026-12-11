//! w4a8_prefill.cu's smaller prompt tiles (TF_QWEN_INT8_TILES): five-SM usage as nvcc 13.0.88 compiles them.
const reg = @import("registry.zig");
const U = [5]@import("limits.zig").Usage;

fn tile(comptime symbol: []const u8, threads: u32, dynamic: u32, regs: [5]u32) reg.CudaRecord {
    var usage: U = undefined;
    for (&usage, regs) |*u, r| u.* = .{ .regs = r, .static = 0, .bound = threads };
    return .{ .launch = .{ .name = "w4a8_prefill " ++ symbol, .symbol = symbol, .image = "w4a8_prefill", .threads = threads, .dynamic = dynamic }, .usage = usage, .later_pending = true };
}

pub const records = [_]reg.CudaRecord{
    tile("tf_w4a8_prefill_m64", 256, 36864, .{ 147, 147, 147, 125, 125 }),
    tile("tf_w4a8_prefill_m32", 256, 27648, .{ 118, 118, 118, 76, 76 }),
    tile("tf_w4a8_prefill_m16", 128, 13824, .{ 96, 96, 96, 72, 72 }),
};
