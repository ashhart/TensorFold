//! Gate 5 records for direct 1-pass EXL3 head-screen dequant and multi-rank TP screening kernels.
const std = @import("std");
const limits = @import("limits.zig");
const Record = @import("hip_records.zig").Record;

const U = limits.HipUsage;

/// A gfx1201-only head screen extension kernel in exl3.hip (unserved on RDNA2/RDNA3; 0 scratch bytes on gfx1201).
fn gfx12(comptime symbol: []const u8, threads: u32, u: [3]u32) Record {
    const unserved: U = .{ .vgprs = 0, .served = false };
    return .{
        .launch = .{ .name = "exl3 " ++ symbol, .symbol = symbol, .image = "exl3", .threads = threads },
        .usage = .{
            unserved,
            unserved,
            unserved,
            .{ .vgprs = u[0], .sgprs = u[1], .lds = u[2], .private = 0, .bound = threads, .wave = 32 },
        },
    };
}

pub const records = [_]Record{
    gfx12("tf_exl3_head_screen_dequant_k4", 32, .{ 70, 16, 8704 }),
    gfx12("tf_exl3_head_screen_dequant_k6", 32, .{ 74, 16, 8960 }),
    gfx12("tf_exl3_head_screen_dequant_k8", 32, .{ 71, 16, 9216 }),
    gfx12("tf_exl3_head_screen_dequant_k10", 32, .{ 74, 16, 9472 }),
    gfx12("tf_exl3_head_screen_dequant_k12", 32, .{ 74, 16, 9728 }),
    gfx12("tf_exl3_head_screen_dequant_k16", 32, .{ 72, 16, 10240 }),
    gfx12("tf_exl3_head_screen_tp_tighten", 512, .{ 14, 22, 2176 }),
    gfx12("tf_exl3_head_screen_argmax_pair", 256, .{ 13, 21, 8260 }),
    gfx12("tf_exl3_head_screen_tp_argmax_merge", 32, .{ 8, 18, 0 }),
};
