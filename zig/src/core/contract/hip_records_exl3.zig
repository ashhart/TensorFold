//! Gate 5's records of EXL3's kernels (exl3.hip's rot_in, linear_k*_w*, their routed forms and the fp16 plain).
const std = @import("std");
const limits = @import("limits.zig");
const Record = @import("hip_records.zig").Record;

const U = limits.HipUsage;

/// An exl3.hip launch and its (VGPRs, SGPRs, LDS bytes) on each chip, wave32 with no scratch.
fn launch(comptime symbol: []const u8, threads: u32, dynamic: u32, u: [limits.rdna.len][3]u32) Record {
    var usage: [limits.rdna.len]U = undefined;
    for (&usage, u) |*x, v| x.* = .{ .vgprs = v[0], .sgprs = v[1], .lds = v[2], .bound = threads };
    const l: limits.HipLaunch = .{
        .name = "exl3 " ++ symbol,
        .symbol = symbol,
        .image = "exl3",
        .threads = threads,
        .dynamic = dynamic,
    };
    return .{ .launch = l, .usage = usage };
}

/// The linear at `k2` half-bits and `wk` waves, its waves' sums for 8 rows in dynamic LDS: (VGPRs, SGPRs) a chip.
fn linear(comptime k2: u32, comptime wk: u32, u: [limits.rdna.len][2]u32) Record {
    var with: [limits.rdna.len][3]u32 = undefined;
    for (&with, u) |*x, v| x.* = .{ v[0], v[1], wk * k2 * 128 };
    return launch(std.fmt.comptimePrint("tf_exl3_linear_k{d}_w{d}", .{ k2, wk }), wk * 32, wk * 8 * 128 * 4, with);
}

/// The routed linear at `k2` half-bits, 4 waves and one row's sums in dynamic LDS: (VGPRs, SGPRs) a chip.
fn routed(comptime k2: u32, u: [limits.rdna.len][2]u32) Record {
    var with: [limits.rdna.len][3]u32 = undefined;
    for (&with, u) |*x, v| x.* = .{ v[0], v[1], 4 * k2 * 128 };
    return launch(std.fmt.comptimePrint("tf_exl3_linear_routed_k{d}", .{k2}), 128, 4 * 128 * 4, with);
}

pub const records = [_]Record{
    launch("tf_exl3_rot_in", 128, 0, .{ .{ 16, 12, 0 }, .{ 16, 18, 0 }, .{ 16, 10, 0 }, .{ 16, 9, 0 } }),
    linear(4, 4, .{ .{ 206, 45 }, .{ 205, 45 }, .{ 205, 45 }, .{ 205, 46 } }),
    linear(4, 8, .{ .{ 214, 43 }, .{ 213, 43 }, .{ 213, 43 }, .{ 213, 44 } }),
    linear(6, 4, .{ .{ 209, 45 }, .{ 208, 45 }, .{ 208, 45 }, .{ 208, 46 } }),
    linear(6, 8, .{ .{ 217, 43 }, .{ 216, 43 }, .{ 216, 43 }, .{ 216, 44 } }),
    linear(8, 4, .{ .{ 209, 45 }, .{ 208, 45 }, .{ 208, 45 }, .{ 208, 46 } }),
    linear(8, 8, .{ .{ 217, 43 }, .{ 216, 43 }, .{ 216, 43 }, .{ 216, 44 } }),
    linear(10, 4, .{ .{ 213, 45 }, .{ 212, 45 }, .{ 212, 45 }, .{ 212, 46 } }),
    linear(10, 8, .{ .{ 221, 43 }, .{ 220, 43 }, .{ 220, 43 }, .{ 220, 44 } }),
    linear(12, 4, .{ .{ 214, 45 }, .{ 213, 45 }, .{ 213, 45 }, .{ 213, 46 } }),
    linear(12, 8, .{ .{ 222, 43 }, .{ 221, 43 }, .{ 221, 43 }, .{ 221, 44 } }),
    linear(16, 4, .{ .{ 219, 45 }, .{ 218, 45 }, .{ 218, 45 }, .{ 218, 46 } }),
    linear(16, 8, .{ .{ 227, 43 }, .{ 226, 43 }, .{ 226, 43 }, .{ 226, 44 } }),
};

pub const routed_records = [_]Record{
    launch("tf_exl3_rot_in_routed", 128, 0, .{ .{ 18, 19, 0 }, .{ 18, 19, 0 }, .{ 18, 19, 0 }, .{ 18, 19, 0 } }),
    routed(4, .{ .{ 65, 31 }, .{ 65, 32 }, .{ 65, 31 }, .{ 65, 30 } }),
    routed(6, .{ .{ 70, 31 }, .{ 70, 32 }, .{ 70, 31 }, .{ 70, 30 } }),
    routed(8, .{ .{ 70, 31 }, .{ 70, 32 }, .{ 70, 31 }, .{ 70, 30 } }),
    routed(10, .{ .{ 84, 31 }, .{ 79, 32 }, .{ 79, 31 }, .{ 79, 30 } }),
    routed(12, .{ .{ 74, 32 }, .{ 74, 32 }, .{ 74, 32 }, .{ 74, 30 } }),
    // 7 bits, after the frozen base: measured with clang bdc35841, the compiler of gfx942-clang24.tsv
    linear(14, 4, .{ .{ 217, 45 }, .{ 216, 45 }, .{ 216, 45 }, .{ 216, 47 } }),
    linear(14, 8, .{ .{ 225, 43 }, .{ 224, 43 }, .{ 224, 43 }, .{ 224, 45 } }),
    routed(14, .{ .{ 80, 32 }, .{ 80, 32 }, .{ 80, 32 }, .{ 80, 30 } }),
    routed(16, .{ .{ 100, 31 }, .{ 100, 31 }, .{ 100, 31 }, .{ 100, 30 } }),
    launch("tf_exl3_plain", 256, 0, .{ .{ 14, 16, 0 }, .{ 14, 18, 0 }, .{ 14, 16, 0 }, .{ 14, 14, 0 } }),
};
