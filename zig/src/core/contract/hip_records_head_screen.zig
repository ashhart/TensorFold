//! Gate 5 records for EXL3 certified-lossless LM-head screen kernels and block-list EXL3 linear rescore kernels.
const std = @import("std");
const limits = @import("limits.zig");
const Record = @import("hip_records.zig").Record;

const U = limits.HipUsage;

fn linearList(comptime k2: u32, comptime wk: u32, u: [limits.rdna.len][2]u32) Record {
    var usage: [limits.rdna.len]U = undefined;
    for (&usage, u) |*x, v| x.* = .{ .vgprs = v[0], .sgprs = v[1], .lds = wk * k2 * 128, .bound = wk * 32 };
    const symbol = std.fmt.comptimePrint("tf_exl3_linear_list_k{d}_w{d}", .{ k2, wk });
    return .{
        .launch = .{ .name = "exl3 " ++ symbol, .symbol = symbol, .image = "exl3", .threads = wk * 32, .dynamic = wk * 8 * 128 * 4 },
        .usage = usage,
    };
}

/// A gfx1201-only head screen kernel in exl3.hip (unserved on RDNA2/RDNA3; 0 scratch bytes on gfx1201).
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
    linearList(4, 4, .{ .{ 206, 45 }, .{ 205, 45 }, .{ 205, 45 }, .{ 205, 47 } }),
    linearList(4, 8, .{ .{ 214, 43 }, .{ 213, 43 }, .{ 213, 43 }, .{ 213, 45 } }),
    linearList(6, 4, .{ .{ 209, 45 }, .{ 208, 45 }, .{ 208, 45 }, .{ 208, 47 } }),
    linearList(6, 8, .{ .{ 217, 43 }, .{ 216, 43 }, .{ 216, 43 }, .{ 216, 45 } }),
    linearList(8, 4, .{ .{ 209, 45 }, .{ 208, 45 }, .{ 208, 45 }, .{ 208, 47 } }),
    linearList(8, 8, .{ .{ 217, 43 }, .{ 216, 43 }, .{ 216, 43 }, .{ 216, 45 } }),
    linearList(10, 4, .{ .{ 213, 45 }, .{ 212, 45 }, .{ 212, 45 }, .{ 212, 47 } }),
    linearList(10, 8, .{ .{ 221, 43 }, .{ 220, 43 }, .{ 220, 43 }, .{ 220, 45 } }),
    linearList(12, 4, .{ .{ 214, 45 }, .{ 213, 45 }, .{ 213, 45 }, .{ 213, 47 } }),
    linearList(12, 8, .{ .{ 222, 43 }, .{ 221, 43 }, .{ 221, 43 }, .{ 221, 45 } }),
    linearList(16, 4, .{ .{ 217, 45 }, .{ 216, 45 }, .{ 216, 45 }, .{ 216, 47 } }),
    linearList(16, 8, .{ .{ 225, 43 }, .{ 224, 43 }, .{ 224, 43 }, .{ 224, 45 } }),
    gfx12("tf_exl3_head_screen_pack", 128, .{ 38, 40, 0 }),
    gfx12("tf_exl3_head_screen_m1", 128, .{ 21, 54, 292 }),
    gfx12("tf_exl3_head_screen_m4", 128, .{ 29, 58, 1168 }),
    gfx12("tf_exl3_head_screen_m8", 128, .{ 37, 78, 2336 }),
    gfx12("tf_exl3_head_screen_w12", 128, .{ 97, 46, 4672 }),
    gfx12("tf_exl3_head_screen_w12_m32", 128, .{ 133, 56, 9344 }),
    gfx12("tf_exl3_head_screen_pick", 512, .{ 33, 85, 1696 }),
    gfx12("tf_exl3_head_screen_mark", 512, .{ 44, 67, 3568 }),
    gfx12("tf_exl3_head_screen_refine_m1", 128, .{ 73, 47, 1196 }),
    gfx12("tf_exl3_head_screen_refine_m4", 128, .{ 73, 47, 2756 }),
    gfx12("tf_exl3_head_screen_refine_m8", 128, .{ 73, 47, 4836 }),
    gfx12("tf_exl3_head_screen_refine_m16", 128, .{ 73, 47, 8996 }),
    gfx12("tf_exl3_head_screen_refine_m32", 128, .{ 73, 47, 17316 }),
    gfx12("tf_exl3_head_screen_2b_pack", 128, .{ 18, 26, 0 }),
    gfx12("tf_exl3_head_screen_2b_m1", 128, .{ 29, 34, 144 }),
    gfx12("tf_exl3_head_screen_2b_m4", 128, .{ 44, 62, 576 }),
    gfx12("tf_exl3_head_screen_2b_m8", 128, .{ 81, 102, 1152 }),
    gfx12("tf_exl3_head_screen_2b_w12_m16", 128, .{ 98, 26, 256 }),
    gfx12("tf_exl3_head_screen_2b_w12_m32", 128, .{ 145, 30, 512 }),
    gfx12("tf_exl3_head_screen_draft_topk", 256, .{ 40, 24, 1152 }),
    gfx12("tf_exl3_head_screen_argmax", 256, .{ 13, 22, 8260 }),
};
