//! Gate 5's records of the skewed-row matrix-core tile and its paired row bands, 4-bit and 8-bit.
const std = @import("std");
const limits = @import("limits.zig");
const Record = @import("hip_records.zig").Record;

/// The 4-bit tile; gfx11 launches it, the other chips only carry its symbol.
const skew_tile_4: limits.HipLaunch = .{
    .name = "wmma skew tile 4-bit",
    .symbol = "_ZN2tf4rocm16affine_wmma_skewILi4EEEvNS0_6AffineE",
    .image = "affine_tiles",
    .threads = 256,
};

/// The 8-bit tile; gfx11 launches it, the other chips only carry its symbol.
const skew_tile_8: limits.HipLaunch = .{
    .name = "wmma skew tile 8-bit",
    .symbol = "_ZN2tf4rocm16affine_wmma_skewILi8EEEvNS0_6AffineE",
    .image = "affine_tiles",
    .threads = 256,
};

/// The paired row bands run only on gfx1151. Other targets carry a trap stub.
fn paired(comptime bits: u8, vgprs: u32) Record {
    const unused: limits.HipUsage = .{ .vgprs = 0, .served = false };
    return .{
        .launch = .{
            .name = std.fmt.comptimePrint("wmma paired tile {d}-bit", .{bits}),
            .symbol = std.fmt.comptimePrint("_ZN2tf4rocm16affine_wmma_pairILi{d}EEEvNS0_6AffineE", .{bits}),
            .image = "affine_pair",
            .threads = 256,
        },
        .usage = .{
            unused,
            unused,
            .{ .vgprs = vgprs, .sgprs = 66, .lds = 39936, .private = 0, .bound = 256, .wave = 32 },
            unused,
        },
    };
}

/// The narrow 8-bit projection; only gfx1151 launches the 16-wave tile.
const slim_tile_8: limits.HipLaunch = .{
    .name = "wmma slim tile 8-bit",
    .symbol = "_ZN2tf4rocm16affine_wmma_slimILi8EEEvNS0_6AffineE",
    .image = "affine_slim",
    .threads = 512,
};

pub const records = [_]Record{
    .{
        .launch = skew_tile_4,
        .usage = .{
            .{ .vgprs = 0, .served = false },
            .{ .vgprs = 227, .sgprs = 70, .lds = 39936, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 227, .sgprs = 70, .lds = 39936, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 0, .served = false },
        },
    },
    .{
        .launch = skew_tile_8,
        .usage = .{
            .{ .vgprs = 0, .served = false },
            .{ .vgprs = 235, .sgprs = 70, .lds = 39936, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 235, .sgprs = 70, .lds = 39936, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 0, .served = false },
        },
    },
    paired(4, 227),
    paired(8, 235),
    .{
        .launch = slim_tile_8,
        .usage = .{
            .{ .vgprs = 0, .served = false },
            .{ .vgprs = 0, .served = false },
            .{ .vgprs = 147, .sgprs = 46, .lds = 39936, .private = 0, .bound = 512, .wave = 32 },
            .{ .vgprs = 0, .served = false },
        },
    },
};
