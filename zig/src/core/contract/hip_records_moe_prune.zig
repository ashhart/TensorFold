//! Gate 5 record for opt-in CASE MoE pruning (`tf_moe_select_pruned` in ops.hip).
const Record = @import("hip_records.zig").Record;

/// Measured on ROCm 7.2.1 (AMD clang 22.0.0git) across gfx1030, gfx1100, gfx1151, gfx1201 (wave32, 0 scratch).
pub const records = [_]Record{
    .{
        .launch = .{ .name = "ops tf_moe_select_pruned", .symbol = "tf_moe_select_pruned", .image = "ops", .threads = 512 },
        .usage = .{
            .{ .vgprs = 36, .sgprs = 48, .lds = 4480, .private = 0, .bound = 512, .wave = 32 },
            .{ .vgprs = 36, .sgprs = 48, .lds = 4480, .private = 0, .bound = 512, .wave = 32 },
            .{ .vgprs = 31, .sgprs = 55, .lds = 4480, .private = 0, .bound = 512, .wave = 32 },
            .{ .vgprs = 36, .sgprs = 49, .lds = 4480, .private = 0, .bound = 512, .wave = 32 },
        },
    },
};
