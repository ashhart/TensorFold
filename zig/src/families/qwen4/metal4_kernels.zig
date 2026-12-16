//! Qwen4's Metal 4 kernels sum in another order than Metal 3's, so no queue or setting selects them on any open.
const std = @import("std");
/// Every Qwen4 kernel choice that once read the queue type.
const choosers = [_][]const u8{ @embedFile("metal_gpu.zig"), @embedFile("metal_gpu_fast.zig"), @embedFile("metal_draw.zig"), @embedFile("metal_exl3.zig"), @embedFile("metal_exl3_nax.zig"), @embedFile("metal_dflash2_kernels.zig") };
test "Qwen4 Metal 4 kernels: every kernel choice reads the storage's flag, never the queue" {
    for (choosers) |source| {
        try std.testing.expect(std.mem.indexOf(u8, source, "queue.isMetal4()") == null);
        try std.testing.expect(std.mem.indexOf(u8, source, "metal4_kernels") != null);
    }
}
test "Qwen4 Metal 4 kernels: TF_METAL4's queue keeps Metal 3's kernels, and no open or setting turns them on" {
    try std.testing.expect(std.mem.indexOf(u8, @embedFile("metal_storage.zig"), "metal4_kernels: bool = false,") != null);
    const owner = @embedFile("../../native/qwen4_metal.zig");
    try std.testing.expect(std.mem.indexOf(u8, owner, "queue.isMetal4()") == null);
    try std.testing.expect(std.mem.indexOf(u8, owner, ".metal4_kernels =") == null);
    try std.testing.expect(std.mem.indexOf(u8, owner, "TF_QWEN4_METAL4") == null);
    for (choosers) |source| try std.testing.expect(std.mem.indexOf(u8, source, "metal4_kernels =") == null);
}
