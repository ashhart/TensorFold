//! Gate 5 launch records for shared core EXL3 Metal 4 NAX kernels, K-repack, and chunked BF16 dequant.
const std = @import("std");
const M = @import("limits.zig").MetalLaunch;

const nax_base = "core exl3 nax ";
const dq_base = "core exl3 dequant ";

const Spec = struct { cb: []const u8, h: u32, tag: []const u8 };

const widths = [_]Spec{
    .{ .cb = "mul1", .h = 4, .tag = "4" },
    .{ .cb = "mcg", .h = 4, .tag = "4" },
    .{ .cb = "mul1", .h = 5, .tag = "5" },
    .{ .cb = "mcg", .h = 5, .tag = "5" },
    .{ .cb = "mul1", .h = 6, .tag = "6" },
    .{ .cb = "mcg", .h = 6, .tag = "6" },
    .{ .cb = "mul1", .h = 7, .tag = "7" },
    .{ .cb = "mcg", .h = 7, .tag = "7" },
    .{ .cb = "mul1", .h = 8, .tag = "8" },
    .{ .cb = "mcg", .h = 8, .tag = "8" },
    .{ .cb = "mul1", .h = 10, .tag = "10" },
    .{ .cb = "mcg", .h = 10, .tag = "10" },
    .{ .cb = "mul1", .h = 12, .tag = "12" },
    .{ .cb = "mcg", .h = 12, .tag = "12" },
    .{ .cb = "mul1", .h = 14, .tag = "14" },
    .{ .cb = "mcg", .h = 14, .tag = "14" },
    .{ .cb = "mul1", .h = 16, .tag = "16" },
    .{ .cb = "mcg", .h = 16, .tag = "16" },
};

const nax_kernels: [widths.len * 6]M = blk: {
    @setEvalBranchQuota(25000);
    var out: [widths.len * 6]M = undefined;
    var i: usize = 0;
    for (widths) |w| {
        const stem = nax_base ++ "tf_exl3_nax_" ++ w.cb ++ "_" ++ w.tag ++ "_";
        const tg_wide: u32 = 8192;
        const tg_pf_seq: u32 = 256 * w.h + 16384;
        for ([_][]const u8{ "m8", "m16", "m32", "m64" }) |tier| {
            out[i] = .{ .name = stem ++ tier, .threads = 256, .tg_memory = tg_wide, .reserved = 256, .offline = false };
            i += 1;
        }
        out[i] = .{ .name = stem ++ "prefill", .threads = 128, .tg_memory = 4096, .reserved = 128, .offline = false };
        i += 1;
        out[i] = .{ .name = stem ++ "prefill_seq", .threads = 256, .tg_memory = tg_pf_seq, .reserved = 256, .offline = false };
        i += 1;
    }
    break :blk out;
};

pub const records = [_]M{
    .{ .name = nax_base ++ "tf_exl3_repack_k", .threads = 32, .tg_memory = 0, .reserved = 32, .offline = true },
    .{ .name = dq_base ++ "tf_exl3_dequant_rows_bf16", .threads = 128, .tg_memory = 16512, .reserved = 128, .offline = true },
} ++ nax_kernels;

test "shared core EXL3 NAX and dequant launches fit every Apple family" {
    try std.testing.expectEqual(@as(usize, 110), records.len);
    try std.testing.expectEqual(@as(usize, 0), try @import("registry.zig").checkMetal(std.testing.allocator, &records, true));
}
