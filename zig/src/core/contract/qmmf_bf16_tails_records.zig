//! QMMF BF16 narrow/prompt tail launch geometry and nvcc 13.0 receipts; later compiler receipts remain pending.
const std = @import("std");
const registry = @import("registry.zig");
const limits = @import("limits.zig");

fn usage(bound: u32, regs: [5]u32) [5]limits.Usage {
    var out: [5]limits.Usage = undefined;
    for (&out, regs) |*u, count| u.* = .{ .regs = count, .static = 0, .bound = bound };
    return out;
}

pub const records = [_]registry.CudaRecord{
    .{ .launch = .{ .name = "qmmf BF16 narrow8 bm64 tail", .symbol = "tf_qmmf_bf16_narrow8_bm64", .image = "qmmf", .threads = 128, .dynamic = 27648, .min_sm = 80 }, .usage = usage(128, .{ 56, 56, 56, 38, 38 }), .later_pending = true },
    .{ .launch = .{ .name = "qmmf BF16 narrow48 wk4 tail", .symbol = "tf_qmmf_bf16_narrow48_wk4", .image = "qmmf", .threads = 384, .dynamic = 65536, .opt_in = true, .min_sm = 80 }, .usage = usage(384, .{ 68, 68, 68, 48, 48 }), .later_pending = true },
    .{ .launch = .{ .name = "qmmf BF16 narrow48 wk2 tail", .symbol = "tf_qmmf_bf16_narrow48_wk2", .image = "qmmf", .threads = 192, .dynamic = 32768, .min_sm = 80 }, .usage = usage(192, .{ 64, 64, 64, 52, 52 }), .later_pending = true },
    .{ .launch = .{ .name = "qmmf BF16 prompt k64 smtot tail", .symbol = "tf_qmmf_bf16_prompt_k64_smtot", .image = "qmmf", .threads = 256, .dynamic = 81920, .opt_in = true, .min_sm = 80 }, .usage = usage(256, .{ 105, 105, 105, 91, 91 }), .later_pending = true },
    .{ .launch = .{ .name = "qmmf strided column reduction", .symbol = "tf_qmmf_reduce_cols", .image = "qmmf", .threads = 256, .dynamic = 0, .min_sm = 80 }, .usage = usage(256, .{ 32, 40, 40, 64, 64 }), .later_pending = true },
};

test "qmmf bf16 tail records hold nvcc 13.0 resources and keep later compilers pending" {
    try std.testing.expectEqual(@as(usize, 0), try registry.checkCuda(std.testing.allocator, &records, true));
    for (records) |record| {
        try std.testing.expectEqual(record.usage, registry.usageFor(record, .{ .major = 13, .minor = 0 }));
        for (record.usage) |u| {
            try std.testing.expect(u.regs > 0);
            try std.testing.expectEqual(@as(u32, 0), u.static);
            try std.testing.expectEqual(record.launch.threads, u.bound);
        }
        for ([_]limits.Nvcc{ .{ .major = 13, .minor = 2 }, .{ .major = 13, .minor = 3 } }) |release|
            try std.testing.expectEqual(registry.none, registry.usageFor(record, release));
    }
}
