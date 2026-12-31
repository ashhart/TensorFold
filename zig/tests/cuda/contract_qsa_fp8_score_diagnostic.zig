//! Failure details for CUDA FP8 QSA score oracle mismatches.
const std = @import("std");

const dim = 128;

fn e4m3fn(raw: u8) f64 {
    const sign: f64 = if (raw & 0x80 == 0) 1.0 else -1.0;
    const exp: u8 = (raw >> 3) & 0x0f;
    const mant = @as(f64, @floatFromInt(raw & 0x07));
    if (exp == 0x0f and raw & 0x07 == 0x07) return std.math.nan(f64);
    const significand = if (exp == 0) mant / 8.0 else 1.0 + mant / 8.0;
    const power: i32 = if (exp == 0) -6 else @as(i32, exp) - 7;
    return sign * significand * std.math.pow(f64, 2.0, @floatFromInt(power));
}

pub fn unexpectedWrite(row: usize, query_row0: usize, block: usize, bits: u32) bool {
    std.debug.print("FP8 score oracle: unexpected write row={d} query_row={d} block={d} bits=0x{x}\n", .{ row, query_row0 + row, block, bits });
    return false;
}

pub fn nonfinite(row: usize, query_row0: usize, block: usize, bits: u32) bool {
    std.debug.print("FP8 score oracle: nonfinite score row={d} query_row={d} block={d} bits=0x{x}\n", .{ row, query_row0 + row, block, bits });
    return false;
}

pub fn mismatch(query: []const u8, pooled: []const u8, query_row: usize, block: usize, bits: u32, got: f64, expected: f64, abs_error: f64, tolerance: f64, divisor: f64) bool {
    std.debug.print("FP8 score oracle mismatch: query_row={d} block={d} bits=0x{x} got={d:.12} expected={d:.12} error={d:.12} tolerance={d:.12} divisor={d:.12}\n", .{ query_row, block, bits, got, expected, abs_error, tolerance, divisor });
    var total: f64 = 0;
    for (0..4) |head| {
        var dot: f64 = 0;
        for (0..dim) |col| {
            const q = e4m3fn(query[query_row * 4 * dim + head * dim + col]);
            const k = e4m3fn(pooled[block * dim + col]);
            dot += q * k;
        }
        total += @max(dot, 0.0);
        std.debug.print("  head={d} dot={d:.12} relu={d:.12}\n", .{ head, dot, @max(dot, 0.0) });
    }
    std.debug.print("  recomputed_sum={d:.12} scaled_sum={d:.12}\n", .{ total, total / divisor });
    return false;
}
