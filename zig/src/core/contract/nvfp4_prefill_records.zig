//! Qwen dense sm_121 prompt V2 declarations; all compiler-resource receipts remain pending.
const std = @import("std");
const reg = @import("registry.zig");
const suffix = "EEEvPK13__nv_bfloat16PKhS5_fPviiiiiiS5_S5_fPKi";
fn record(comptime tail: []const u8, comptime prefix: []const u8, threads: u32, dynamic: u32) reg.CudaRecord {
    return .{ .launch = .{ .name = "prompt16 Qwen NVFP4 prefill V2 " ++ tail, .symbol = prefix ++ suffix, .image = "prompt16", .threads = threads, .dynamic = dynamic, .min_sm = 121, .max_sm = 121 }, .usage = reg.none };
}
pub const records = [_]reg.CudaRecord{
    record("BF16", "_ZN11tf_prompt1611prompt_leanILi0ELi64ELi128ELi1ELi4ELi2ELi0", 128, 25632),
    record("FP32", "_ZN11tf_prompt1611prompt_leanILi0ELi64ELi128ELi1ELi4ELi2ELi1", 128, 25632),
    record("SwiGLU", "_ZN11tf_prompt1611prompt_leanILi0ELi64ELi256ELi1ELi8ELi2ELi2", 256, 34848),
};
test "NVFP4 prefill: missing sm_121 compiler measurements refuse qualification" {
    for (records) |r| {
        try std.testing.expect(!r.geometry_pending);
        try std.testing.expectEqual(reg.none, r.usage);
        try std.testing.expect(try reg.checkCuda(std.testing.allocator, &.{r}, true) > 0);
    }
}
