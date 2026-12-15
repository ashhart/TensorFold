//! TF_CUDA_PREFILL_D512_OSPLIT's launch in the mla image: geometry only; resources stay pending until measured per SM.
const registry = @import("registry.zig");

pub const records = [_]registry.CudaRecord{
    .{ .launch = .{ .name = "mla tf_mla_chunks_osplit_r32", .symbol = "tf_mla_chunks_osplit_r32", .image = "mla", .threads = 256, .dynamic = 101120, .opt_in = true, .min_sm = 120, .max_sm = 121 }, .usage = registry.none },
};

test "mla osplit: the 32-head launch is registered unmeasured for sm_120 and sm_121, at the kernel's shared bytes" {
    const t = @import("std").testing;
    try t.expectEqual(@as(usize, 1), records.len);
    for (records[0].usage) |u| try t.expectEqual(@as(u32, 0), u.regs);
    try t.expectEqual(@as(u32, 101120), records[0].launch.dynamic); // cuda/mla_osplit.zig smem(), osplit_smem()
    for (registry.cuda_pending) |r| {
        if (@import("std").mem.eql(u8, r.launch.symbol, records[0].launch.symbol)) break;
    } else return error.TestUnexpectedResult;
}
