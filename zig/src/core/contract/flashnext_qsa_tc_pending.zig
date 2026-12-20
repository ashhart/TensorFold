//! nvcc 13.0.88 five-SM records for TF_FLASHNEXT_QSA_TC_INDEX's opt-in m16n8k16 score tiles; later toolchains pending.
const registry = @import("registry.zig");
const limits = @import("limits.zig");

fn record(comptime name: []const u8, comptime symbol: []const u8, regs: [limits.sms.len]u32) registry.CudaRecord {
    var usage: [limits.sms.len]limits.Usage = undefined;
    for (&usage, regs) |*u, r| u.* = .{ .regs = r, .static = 8704, .bound = 256, .local = 0 };
    return .{
        .launch = .{ .name = "flashnext_attn " ++ name, .symbol = symbol, .image = "flashnext_attn", .threads = 256, .opt_in = true },
        .usage = usage,
        .later_pending = true,
    };
}

/// Measured by nvcc 13.0.88 -O3: 0 stack/spill, 8704 bytes static smem, max_threads_per_block 256.
pub const records = [_]registry.CudaRecord{
    record("fn_qsa_scores_tc", "fn_qsa_scores_tc", .{ 37, 40, 40, 40, 40 }),
    record("fn_qsa_scores_tc_paged", "fn_qsa_scores_tc_paged", .{ 37, 40, 40, 40, 40 }),
};

test "the opt-in TC score tiles' launches are registered measured on nvcc 13.0 and pending later" {
    const t = @import("std").testing;
    try t.expectEqual(@as(usize, 2), records.len);
    for (records) |r| {
        try t.expect(r.later_pending);
        for (r.usage) |u| try t.expectEqual(@as(u32, 8704), u.static);
        for (registry.cuda_pending) |p| {
            if (@import("std").mem.eql(u8, p.launch.symbol, r.launch.symbol)) break;
        } else return error.TestUnexpectedResult;
    }
}
