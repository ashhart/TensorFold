//! Element offsets for the Vulkan TFP6 pipeline; descriptor offsets have a separate device alignment.
const std = @import("std");

const Error = error{ Invalid, TooLarge };

pub const Prepare = extern struct {
    rows: u32,
    cols: u32,
    original_cols: u32,
    stride: u32,
    tensor_flags: u32,
    input_offset: u32 = 0,
    su_offset: u32 = 0,
    quant_offset: u32 = 0,
    scale_offset: u32 = 0,

    pub fn plan(p: Prepare) Error!struct { groups: [3]u32, input: u32, quant: u32, scale: u32 } {
        const original = if (p.original_cols == 0) p.cols else p.original_cols;
        if (p.rows == 0 or p.cols == 0 or p.cols % 128 != 0 or
            original > p.cols or p.stride < original or !validFlags(p.tensor_flags))
            return error.Invalid;
        const cells = try count(@as(u64, p.rows) * p.cols);
        return .{
            .groups = .{ p.cols / 128, p.rows, 1 },
            .input = try count(@as(u64, p.rows - 1) * p.stride + original),
            .quant = cells / 4,
            .scale = cells / 128,
        };
    }
};

pub const Project = extern struct {
    rows: u32,
    cols: u32,
    out_cols: u32,
    original_out_cols: u32,
    out_stride: u32,
    rate_x2: u32,
    tensor_flags: u32,
    weight_offset: u32 = 0,
    weight_scale_offset: u32 = 0,
    sv_offset: u32 = 0,
    quant_offset: u32 = 0,
    quant_scale_offset: u32 = 0,
    output_offset: u32 = 0,

    pub fn plan(p: Project) Error!struct { groups: [3]u32, words: u32, weight_scales: u32, quant: u32, quant_scales: u32, output: u32 } {
        const original = if (p.original_out_cols == 0) p.out_cols else p.original_out_cols;
        if (p.rows == 0 or p.cols == 0 or p.out_cols == 0 or p.cols % 128 != 0 or p.out_cols % 128 != 0 or
            original > p.out_cols or p.out_stride < original or !validFlags(p.tensor_flags) or
            p.rate_x2 < 7 or p.rate_x2 > 12)
            return error.Invalid;
        const cells = try count(@as(u64, p.rows) * p.cols);
        const blocks = @as(u64, p.cols / 128) * (p.out_cols / 128);
        return .{
            .groups = .{ p.out_cols / 128, p.rows, 1 },
            .words = try count(blocks * 256 * p.rate_x2),
            .weight_scales = try count(blocks),
            .quant = cells / 4,
            .quant_scales = cells / 128,
            .output = try count(@as(u64, p.rows - 1) * p.out_stride + original),
        };
    }
};

comptime {
    std.debug.assert(@sizeOf(Prepare) == 36 and @sizeOf(Project) == 52);
}

pub fn validFlags(flags: u32) bool {
    return flags & 8 != 0 and flags & ~@as(u32, 11) == 0;
}

fn count(n: u64) Error!u32 {
    return std.math.cast(u32, n) orelse error.TooLarge;
}

pub const Window = struct { offset: u64, bytes: u64, element_offset: u32 };

/// Binds the aligned byte range surrounding an element slice. Offsets within that range stay in shader units.
pub fn window(base: u64, elements: u32, elem: u8, alignment: u64) Error!Window {
    if ((elem != 2 and elem != 4) or base % elem != 0 or elements == 0 or alignment == 0 or !std.math.isPowerOfTwo(alignment))
        return error.Invalid;
    const first = std.mem.alignBackward(u64, base, alignment);
    const prefix = base - first;
    const total = std.math.add(u64, prefix, @as(u64, elements) * elem) catch return error.TooLarge;
    if (total > std.math.maxInt(u64) - 3) return error.TooLarge;
    const element_offset = try count(prefix / elem);
    _ = try count(@as(u64, element_offset) + elements - 1);
    return .{ .offset = first, .bytes = std.mem.alignForward(u64, total, 4), .element_offset = element_offset };
}

test "native Vulkan TFP6 shapes and odd FP16 calibration descriptor offsets" {
    const p: Prepare = .{ .rows = 2, .cols = 2048, .original_cols = 2039, .stride = 2048, .tensor_flags = 11 };
    const in = try p.plan();
    try std.testing.expectEqual([3]u32{ 16, 2, 1 }, in.groups);
    try std.testing.expectEqual(@as(u32, 4087), in.input);
    try std.testing.expectEqual(@as(u32, 1024), in.quant);
    const q: Project = .{
        .rows = 2,
        .cols = 2048,
        .out_cols = 512,
        .original_out_cols = 501,
        .out_stride = 520,
        .rate_x2 = 9,
        .tensor_flags = 11,
    };
    const out = try q.plan();
    try std.testing.expectEqual([3]u32{ 4, 2, 1 }, out.groups);
    try std.testing.expectEqual(@as(u32, 147456), out.words);
    try std.testing.expectEqual(@as(u32, 1021), out.output);
    try std.testing.expectEqual(Window{ .offset = 0x4000, .bytes = 4104, .element_offset = 3 }, try window(0x4006, 2048, 2, 128));
    var bad = q;
    bad.tensor_flags = 15;
    try std.testing.expectError(error.Invalid, bad.plan());
    bad.tensor_flags = 11;
    bad.rate_x2 = 6;
    try std.testing.expectError(error.Invalid, bad.plan());
}
