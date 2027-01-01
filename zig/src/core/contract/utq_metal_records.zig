//! Gate 5 launch-limit declarations for clean-room native Metal `utq.v1` projection kernels.

const std = @import("std");
const limits = @import("limits.zig");

/// Declared threadgroup, static and encoder-set threadgroup-memory limits of the `zig/kernels/metal/utq` kernels.
pub const records = [_]limits.MetalLaunch{
    .{ .name = "core utq utq_rot_bf16", .threads = 128, .tg_memory = 512, .reserved = 128 },
    .{ .name = "core utq utq_proj_bf16", .threads = 128, .tg_memory = 512, .reserved = 128 },
    .{ .name = "core utq utq_rot_rows", .threads = 128, .tg_memory = 0, .dynamic = 0, .reserved = 128 },
    .{ .name = "core utq utq_dense_rows", .threads = 512, .tg_memory = 2048, .dynamic = 16384, .reserved = 512 },
    .{ .name = "core utq utq_dense_wide", .threads = 512, .tg_memory = 2048, .dynamic = 16384, .reserved = 512 },
    .{ .name = "core utq utq_int8_rows", .threads = 512, .tg_memory = 2048, .dynamic = 0, .reserved = 512 },
    .{ .name = "core utq utq_int8_wide", .threads = 512, .tg_memory = 1024, .dynamic = 16384, .reserved = 512 },
    .{ .name = "core utq utq_bf16_rows", .threads = 512, .tg_memory = 2048, .dynamic = 0, .reserved = 512 },
    .{ .name = "core utq utq_bf16_wide", .threads = 512, .tg_memory = 1024, .dynamic = 16384, .reserved = 512 },
    .{ .name = "core utq utq_moe_rot", .threads = 128, .tg_memory = 0, .dynamic = 0, .reserved = 128 },
    .{ .name = "core utq utq_moe_group", .threads = 1024, .tg_memory = 0, .dynamic = 2048, .reserved = 1024 },
    .{ .name = "core utq utq_moe_gate_up_rows", .threads = 512, .tg_memory = 4096, .dynamic = 16384, .reserved = 512 },
    .{ .name = "core utq utq_moe_down_rows", .threads = 512, .tg_memory = 2048, .dynamic = 16384, .reserved = 512 },
    .{ .name = "core utq utq_moe_gate_up_wide", .threads = 128, .tg_memory = 1024, .dynamic = 16384, .reserved = 128 },
    .{ .name = "core utq utq_moe_down_wide", .threads = 128, .tg_memory = 1024, .dynamic = 8192, .reserved = 128 },
    .{ .name = "core utq utq_moe_gate_up_pe_rows", .threads = 512, .tg_memory = 4096, .dynamic = 16384, .reserved = 512 },
    .{ .name = "core utq utq_moe_down_pe_rows", .threads = 512, .tg_memory = 2048, .dynamic = 16384, .reserved = 512 },
    .{ .name = "core utq utq_moe_gate_up_pe_wide", .threads = 128, .tg_memory = 1024, .dynamic = 16384, .reserved = 128 },
    .{ .name = "core utq utq_moe_down_pe_wide", .threads = 128, .tg_memory = 1024, .dynamic = 8192, .reserved = 128 },
    .{ .name = "core utq utq_multi_rows", .threads = 512, .tg_memory = 2048, .dynamic = 16384, .reserved = 512 },
    .{ .name = "core utq utq_multi_wide", .threads = 512, .tg_memory = 0, .dynamic = 16384, .reserved = 512 },
    .{ .name = "core utq utq_hc_enter", .threads = 1024, .tg_memory = 0, .dynamic = 17536, .reserved = 1024 },
    .{ .name = "core utq utq_hc_up_mix", .threads = 512, .tg_memory = 0, .dynamic = 16384, .reserved = 512 },
};

test "utq metal contract records satisfy Apple M1 through M5 launch limits" {
    const gpa = std.testing.allocator;
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(gpa);
    for (records) |rec| {
        try std.testing.expectEqual(rec.threads, rec.reserved);
        for (limits.apple) |fam| {
            const errs = try limits.metal(rec, fam, &out, gpa);
            try std.testing.expectEqual(@as(usize, 0), errs);
        }
    }
}
