//! Thor (sm_110a) QSA block-score and Top-512 radix-select launch limits; compiled cubins are read on sm_110.
const std = @import("std");
const limits = @import("limits.zig");
const reg = @import("registry.zig");

pub const records = [_]reg.CudaRecord{
    .{
        .launch = .{
            .name = "Thor tcgen05 BF16 QSA block scores",
            .symbol = "tf_thor_qsa_scores",
            .image = "thor_scores",
            .threads = 320,
            .dynamic = 2 * 256 * 128 + 4 * 2 * 128 * 128 + 13 * 8 + 8,
            .opt_in = true,
            .min_sm = 110,
            .max_sm = 110,
        },
        .usage = reg.none,
    },
    .{
        .launch = .{
            .name = "Thor QSA Top-512 radix select (4K register tier)",
            .symbol = "tf_thor_qsa_select_k4",
            .image = "thor_select",
            .threads = 256,
            .min_sm = 110,
            .max_sm = 110,
        },
        .usage = reg.none,
    },
    .{
        .launch = .{
            .name = "Thor QSA Top-512 radix select (16K register tier)",
            .symbol = "tf_thor_qsa_select_k16",
            .image = "thor_select",
            .threads = 256,
            .min_sm = 110,
            .max_sm = 110,
        },
        .usage = reg.none,
    },
    .{
        .launch = .{
            .name = "Thor QSA Top-512 radix select (32K register tier)",
            .symbol = "tf_thor_qsa_select_k32",
            .image = "thor_select",
            .threads = 256,
            .min_sm = 110,
            .max_sm = 110,
        },
        .usage = reg.none,
    },
    .{
        .launch = .{
            .name = "Thor QSA Top-512 radix select (1M streaming tier)",
            .symbol = "tf_thor_qsa_select_stream",
            .image = "thor_select",
            .threads = 1024,
            .min_sm = 110,
            .max_sm = 110,
        },
        .usage = reg.none,
    },
};

test "Thor QSA scores and select launches count on sm_110 alone and skip release SMs" {
    const sample = [_]limits.Usage{
        .{ .regs = 64, .static = 1024, .bound = 320 },
        .{ .regs = 40, .static = 6204, .bound = 256 },
        .{ .regs = 64, .static = 6204, .bound = 256 },
        .{ .regs = 128, .static = 6204, .bound = 256 },
        .{ .regs = 64, .static = 27820, .bound = 1024 },
    };
    for (records, sample) |r, u_thor| {
        for (limits.sms, r.usage) |t, u| {
            const want: reg.TargetDecision = if (t.sm < 110) .below_minimum else .above_maximum;
            try std.testing.expectEqual(want, reg.targetDecision(r, t, u));
        }
        try std.testing.expectEqual(reg.TargetDecision.applicable, reg.targetDecision(r, limits.thor, u_thor));
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(std.testing.allocator);
        try std.testing.expectEqual(@as(usize, 0), try limits.cuda(r.launch, u_thor, limits.thor, &out, std.testing.allocator));
    }
    try std.testing.expectEqual(@as(usize, 0), try reg.checkCuda(std.testing.allocator, &records, true));
}
