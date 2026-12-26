//! Borrowed NVFP4 table rows: decode requested mapped rows to BF16 without expanding the table.
const std = @import("std");
const Tensor = @import("safetensors.zig").Tensor;
const quant = @import("quant/quant.zig");

pub const Error = error{ BadNvfp4Table, BadNvfp4Rows, AliasedNvfp4Rows };

pub const Table = struct {
    codes: []const u8,
    scales: []const u8,
    rows: usize,
    width: usize,
    global: f32,

    /// Borrow exact row-major U8 codes and E4M3 scales per 16 values; the caller retains the maps.
    pub fn init(weight: Tensor, scales: Tensor, global: f32) Error!Table {
        if (weight.rank != 2 or weight.dtype != .u8 or weight.dim(0) == 0 or weight.dim(1) == 0)
            return error.BadNvfp4Table;
        const width = std.math.mul(usize, weight.dim(1), 2) catch return error.BadNvfp4Table;
        const size = std.math.mul(usize, weight.dim(0), weight.dim(1)) catch return error.BadNvfp4Table;
        if (width % 16 != 0 or weight.bytes.len != size or !std.math.isFinite(global)) return error.BadNvfp4Table;
        if (!scales.is(.f8_e4m3, &.{ weight.dim(0), width / 16 }) or scales.bytes.len != size / 8)
            return error.BadNvfp4Table;
        return .{ .codes = weight.bytes, .scales = scales.bytes, .rows = weight.dim(0), .width = width, .global = global };
    }

    /// Token-major requested rows, with FP32 products rounded once to BF16; malformed requests write nothing.
    pub fn gather(t: Table, ids: []const usize, out: []u16) Error!void {
        const count = std.math.mul(usize, ids.len, t.width) catch return error.BadNvfp4Rows;
        if (out.len != count) return error.BadNvfp4Rows;
        for (ids) |id| if (id >= t.rows) return error.BadNvfp4Rows;
        const bytes = std.mem.sliceAsBytes(out);
        if (overlaps(bytes, t.codes) or overlaps(bytes, t.scales) or overlaps(bytes, std.mem.sliceAsBytes(ids)))
            return error.AliasedNvfp4Rows;
        const groups = t.width / 16;
        for (ids, 0..) |id, row| {
            const codes = t.codes[id * (t.width / 2) ..][0 .. t.width / 2];
            const scales = t.scales[id * groups ..][0..groups];
            const dst = out[row * t.width ..][0..t.width];
            for (scales, 0..) |scale, i| {
                dst[16 * i ..][0..16].* = decodeGroup(codes[8 * i ..][0..8].*, factors[scale], t.global);
            }
        }
    }
};

const factors = blk: {
    @setEvalBranchQuota(50_000);
    var lut: [256]f32 = undefined;
    for (&lut, 0..) |*v, i| v.* = @floatCast(quant.fp8.e4m3(@intCast(i)));
    break :blk lut;
};

fn decodeGroup(packed_codes: @Vector(8, u8), scale: f32, global: f32) @Vector(16, u16) {
    const U = @Vector(16, u32);
    const F = @Vector(16, f32);
    const codes: U = @intCast(@shuffle(u8, packed_codes & @as(@Vector(8, u8), @splat(15)), packed_codes >> @splat(4), @Vector(16, i32){
        0, -1, 1, -2, 2, -3, 3, -4, 4, -5, 5, -6, 6, -7, 7, -8,
    }));
    const m = codes & @as(U, @splat(7));
    // From code 2 onward, the magnitude's f32 bits advance by one mantissa bit per code.
    const normal = @as(U, @splat(0x3f00_0000)) + (m << @splat(22));
    const small = @select(u32, m == @as(U, @splat(0)), @as(U, @splat(0)), @as(U, @splat(0x3f00_0000)));
    const mag = @select(u32, m < @as(U, @splat(2)), small, normal);
    const values: F = @bitCast(mag | ((codes & @as(U, @splat(8))) << @splat(28)));

    const product = values * @as(F, @splat(scale));
    const bits: U = @bitCast(product * @as(F, @splat(global)));
    // Same ties-to-even and NaN handling as quant.convert.bf16.
    const high = bits >> @splat(16);
    const rounded = (bits +% @as(U, @splat(0x7fff)) +% (high & @as(U, @splat(1)))) >> @splat(16);
    return @truncate(@select(u32, (bits & @as(U, @splat(0x7fff_ffff))) > @as(U, @splat(0x7f80_0000)), high | @as(U, @splat(0x40)), rounded));
}

fn overlaps(a: []const u8, b: []const u8) bool {
    if (a.len == 0 or b.len == 0) return false;
    const x = @intFromPtr(a.ptr);
    const y = @intFromPtr(b.ptr);
    return if (x <= y) y - x < a.len else x - y < b.len;
}

test {
    _ = @import("nvfp4_rows_test.zig");
}
