//! Qwen4's paged score twin (qwen4_paged_attn): launch geometry only; resources stay pending until measured per SM.
const registry = @import("registry.zig");
pub const records = [_]registry.CudaRecord{
    .{ .launch = .{ .name = "qwen4_paged_attn fn_qsa_scores_paged_exact", .symbol = "fn_qsa_scores_paged_exact", .image = "qwen4_paged_attn", .threads = 256 }, .usage = @splat(.{ .regs = 0, .static = 0 }) },
};
test "Qwen4 paged scores: the twin's launch is registered unmeasured, so no compiled resource check passes it yet" {
    const t = @import("std").testing;
    try t.expectEqual(@as(usize, 1), records.len);
    for (records[0].usage) |u| try t.expectEqual(@as(u32, 0), u.regs);
    for (registry.cuda_pending) |r| {
        if (@import("std").mem.eql(u8, r.launch.symbol, records[0].launch.symbol)) break;
    } else return error.TestUnexpectedResult;
}
