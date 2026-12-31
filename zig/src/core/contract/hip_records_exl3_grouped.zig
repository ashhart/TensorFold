//! Gate 5 records for EXL3 2D-grid linear, compacted grouped MoE (rot_in + linear), and tiled plain_rows kernels.
const std = @import("std");
const limits = @import("limits.zig");
const Record = @import("hip_records.zig").Record;

const U = limits.HipUsage;

fn launch(comptime symbol: []const u8, threads: u32, dynamic: u32, u: [limits.rdna.len][3]u32) Record {
    var usage: [limits.rdna.len]U = undefined;
    for (&usage, u) |*x, v| x.* = .{ .vgprs = v[0], .sgprs = v[1], .lds = v[2], .bound = threads };
    return .{
        .launch = .{ .name = "exl3 " ++ symbol, .symbol = symbol, .image = "exl3", .threads = threads, .dynamic = dynamic },
        .usage = usage,
    };
}

fn grid(comptime k2: u32, comptime wk: u32, u: [limits.rdna.len][2]u32) Record {
    var with: [limits.rdna.len][3]u32 = undefined;
    for (&with, u) |*x, v| x.* = .{ v[0], v[1], wk * k2 * 128 };
    return launch(std.fmt.comptimePrint("tf_exl3_linear_grid_k{d}_w{d}", .{ k2, wk }), wk * 32, wk * 8 * 128 * 4, with);
}

fn grouped(comptime k2: u32, u: [limits.rdna.len][2]u32) Record {
    var with: [limits.rdna.len][3]u32 = undefined;
    for (&with, u) |*x, v| x.* = .{ v[0], v[1], 4 * k2 * 128 };
    return launch(std.fmt.comptimePrint("tf_exl3_linear_grouped_k{d}", .{k2}), 128, 4 * 8 * 128 * 4, with);
}

pub const records = [_]Record{
    launch("tf_exl3_rot_in_grouped", 128, 0, .{ .{ 23, 25, 0 }, .{ 23, 25, 0 }, .{ 23, 25, 0 }, .{ 23, 24, 0 } }),
    grid(4, 4, .{ .{ 206, 45 }, .{ 205, 45 }, .{ 205, 45 }, .{ 205, 47 } }),
    grid(4, 8, .{ .{ 214, 43 }, .{ 213, 43 }, .{ 213, 43 }, .{ 213, 45 } }),
    grid(6, 4, .{ .{ 209, 45 }, .{ 208, 45 }, .{ 208, 45 }, .{ 208, 47 } }),
    grid(6, 8, .{ .{ 217, 43 }, .{ 216, 43 }, .{ 216, 43 }, .{ 216, 45 } }),
    grid(8, 4, .{ .{ 209, 45 }, .{ 208, 45 }, .{ 208, 45 }, .{ 208, 47 } }),
    grid(8, 8, .{ .{ 217, 43 }, .{ 216, 43 }, .{ 216, 43 }, .{ 216, 45 } }),
    grid(10, 4, .{ .{ 213, 45 }, .{ 212, 45 }, .{ 212, 45 }, .{ 212, 47 } }),
    grid(10, 8, .{ .{ 221, 43 }, .{ 220, 43 }, .{ 220, 43 }, .{ 220, 45 } }),
    grid(12, 4, .{ .{ 214, 45 }, .{ 213, 45 }, .{ 213, 45 }, .{ 213, 47 } }),
    grid(12, 8, .{ .{ 222, 43 }, .{ 221, 43 }, .{ 221, 43 }, .{ 221, 45 } }),
    grid(16, 4, .{ .{ 217, 45 }, .{ 216, 45 }, .{ 216, 45 }, .{ 216, 47 } }),
    grid(16, 8, .{ .{ 225, 43 }, .{ 224, 43 }, .{ 224, 43 }, .{ 224, 45 } }),
    grouped(4, .{ .{ 194, 36 }, .{ 194, 36 }, .{ 194, 36 }, .{ 194, 38 } }),
    grouped(6, .{ .{ 198, 36 }, .{ 198, 36 }, .{ 198, 36 }, .{ 198, 38 } }),
    grouped(8, .{ .{ 198, 37 }, .{ 198, 37 }, .{ 198, 37 }, .{ 198, 38 } }),
    grouped(10, .{ .{ 202, 36 }, .{ 202, 36 }, .{ 202, 36 }, .{ 202, 38 } }),
    grouped(12, .{ .{ 203, 36 }, .{ 203, 36 }, .{ 203, 36 }, .{ 203, 38 } }),
    grouped(16, .{ .{ 206, 37 }, .{ 206, 37 }, .{ 206, 37 }, .{ 206, 38 } }),
    launch("tf_exl3_plain_rows", 256, 0, .{ .{ 28, 33, 0 }, .{ 28, 33, 0 }, .{ 28, 33, 0 }, .{ 28, 33, 0 } }),
};
