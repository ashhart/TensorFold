//! Gate 5's records of the prompt's skewed-row matrix-core tile (affine_wmma_skew), 4-bit and 8-bit.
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

/// The narrow 8-bit projection; only gfx1151 launches the 16-wave tile.
const slim_tile_8: limits.HipLaunch = .{
    .name = "wmma slim tile 8-bit",
    .symbol = "_ZN2tf4rocm16affine_wmma_slimILi8EEEvNS0_6AffineE",
    .image = "affine_tiles",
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
