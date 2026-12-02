//! CUDA affine launch descriptors, memory geometry and split-K helpers.
const std = @import("std");
const driver = @import("driver.zig");
const memory = @import("memory.zig");
const Driver = driver.Driver;

/// qmm_group.cu's Part and Parts, passed by value: four projections at most, one used here.
pub const Part = extern struct { w: u64, scales: u64, biases: u64, out: u64, n: c_int, npad: c_int, sk: c_int, tiles: c_int, first: c_int };
pub const Parts = extern struct { p: [4]Part, count: c_int };

/// qmm_prefill.cu's projection descriptors for one prompt grid over a shared bf16 input.
pub const PrefillPart = extern struct { w: u64, scales: u64, biases: u64, out: u64, n: c_int, npad: c_int, first: c_int };
pub const PrefillParts = extern struct { p: [4]PrefillPart, count: c_int };

/// lane_gemv.cu's Part: one projection whose column tiles the CTAs share out.
pub const GemvPart = extern struct { w: u64, scales: u64, biases: u64, out: u64, n: c_int, npad: c_int, sk: c_int, tiles: c_int };

/// affine8.cu's raw row-major head descriptor; only its output-column geometry is passed separately.
pub const RawGemvPart = extern struct { w: u64, scales: u64, biases: u64, out: u64, n: c_int, sk: c_int, tiles: c_int };

/// GB10 member-local persistent grids; its split stays within the original CTA.
pub const GemvManyPart = extern struct { p: GemvPart, first: c_int, blocks: c_int };
pub const GemvManyParts = extern struct { p: [4]GemvManyPart, count: c_int };

/// Split-K descriptors own independent partials and tickets.
pub const Seg = extern struct { p: GemvPart, first: c_int, work_at: c_int, tick_at: c_int, pad: c_int = 0 };
pub const Segs = extern struct { s: [4]Seg, count: c_int };

comptime {
    std.debug.assert(@sizeOf(Part) == 56 and @sizeOf(Parts) == 232 and @sizeOf(GemvPart) == 48);
    std.debug.assert(@sizeOf(PrefillPart) == 48 and @sizeOf(PrefillParts) == 200);
    std.debug.assert(@sizeOf(GemvManyPart) == 56 and @sizeOf(GemvManyParts) == 232);
    std.debug.assert(@sizeOf(Seg) == 64 and @sizeOf(Segs) == 264);
    std.debug.assert(@sizeOf(RawGemvPart) == 48);
}

pub const group_smem: u32 = 35328; // LaneTile<64, 16, 64, 1, 4, 8>::SMEM
pub const verify_smem: u32 = 32640; // LaneTile<64, 32, 64, 1, 4, 5>::SMEM
pub const verify64_smem: u32 = 43008; // LaneTile<64, 64, 64, 1, 4, 4>::SMEM
pub const verify128_smem: u32 = 57600; // LaneTile<64, 128, 64, 1, 4, 3>::SMEM
pub const split_smem: u32 = 17664; // LaneTile<64, 16, 64, 1, 4, 4>::SMEM: four stages, so more split CTAs fit an SM
pub const prefill_smem: u32 = 62976; // Tile<64, 128, 128, 2, 4, 3>::SMEM
pub const prefill22_smem: u32 = 41984; // Tile<64, 128, 128, 2, 2, 2>::SMEM
pub const prefill2_smem: u32 = 41984; // Tile<64, 128, 128, 2, 4, 2>::SMEM

/// Split-K lane_gemv's fp32 slice partials and per-tile tickets: splitK keeps tiles * sk under 384 and tiles under 192.
pub const Split = struct {
    work: memory.DeviceBuffer,
    tickets: memory.DeviceBuffer,

    pub const tiles_max = 192;
    const work_bytes = 384 * 16 * 64 * 4;

    pub fn init(d: *const Driver) !Split {
        return initFor(d, 1);
    }

    /// Room for `parts` split projections at once (one segmented launch).
    pub fn initFor(d: *const Driver, parts: usize) !Split {
        var work = try memory.DeviceBuffer.alloc(d, parts * work_bytes);
        errdefer work.free();
        var tickets = try memory.DeviceBuffer.alloc(d, parts * tiles_max * 4);
        errdefer tickets.free();
        try d.check(d.api.cuMemsetD32_v2(tickets.ptr, 0, parts * tiles_max), "cuMemsetD32");
        return .{ .work = work, .tickets = tickets };
    }

    pub fn deinit(sp: *Split) void {
        sp.work.free();
        sp.tickets.free();
    }
};

/// qmm.split_k: K slices fixed by the weight's shape, never by the row count.
pub fn splitK(n: usize, k: usize) usize {
    return splitKGroup(n, k, 64);
}

/// K slices for an `(n, k)` affine weight at `group` inputs per scale/bias group.
pub fn splitKGroup(n: usize, k: usize, group: u8) usize {
    const tiles = (n + 63) / 64;
    const groups = k / group;
    var sk: usize = 1;
    while (sk < 8 and tiles * sk < 192 and groups % (sk * 2) == 0 and groups / (sk * 2) >= 8) sk *= 2;
    return sk;
}
/// affine8.cu's shared bytes a width: Tile<64, 64, 6, bits>::SMEM for gemv, Tile<64, 64, 4, bits>::SMEM for split.
pub fn gemvSmem(bits: u8) u32 {
    return if (bits == 8) 38784 else 14208 + 3072 * @as(u32, bits);
}

/// Raw GEMV keeps one row-major 64x64 group beside each stage while it transposes into the resident tile bytes.
pub fn rawGemvSmem(bits: u8) u32 {
    return gemvSmem(bits) + 6 * (64 * 64 * @as(u32, bits) / 8);
}

pub fn splitSmem(bits: u8) u32 {
    return if (bits == 8) 25856 else 9472 + 2048 * @as(u32, bits);
}

/// affine8.cu's Prefill<bits>::SMEM: the prompt GEMM's three stages.
pub fn prefillSmem(bits: u8) u32 {
    return 50688 + 3072 * @as(u32, bits);
}
/// The widths AffineNKernels serves, in the order of its function tables.
pub const tile_widths = [_]u8{ 2, 3, 5, 6, 8 };

pub fn widthAt(bits: u8) !usize {
    return std.mem.indexOfScalar(u8, &tile_widths, bits) orelse error.UnsupportedWidth;
}
