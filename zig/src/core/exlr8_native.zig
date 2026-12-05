//! Native expert units retain source FP4/FP8 bytes; there is no trellis rotation or side vector.
const std = @import("std");
const meta = @import("exlr8_metadata.zig");
const codec = @import("exlr8_codec.zig");
const xxh = @import("xxhash64.zig");
pub const Native = struct {
    store: meta.Store,
    hidden: usize,
    down: bool,
    bytes: []const u8,
    checksum: u64,

    pub fn verify(n: Native) bool {
        return xxh.hash(0, n.bytes) == n.checksum;
    }
    pub fn rows(n: Native) usize {
        return if (n.down) n.hidden else 128;
    }
    pub fn cols(n: Native) usize {
        return if (n.down) 128 else n.hidden;
    }
    pub fn decode(n: Native, out: []f32) !void {
        if (n.store == .trellis or n.bytes.len != try n.store.unitBytes(n.hidden) or
            out.len != try std.math.mul(usize, n.rows(), n.cols())) return error.BadExlr8NativeUnit;
        const rows_ = n.rows();
        const cols_ = n.cols();
        for (0..rows_) |r| for (0..cols_) |c| {
            const i = r * cols_ + c;
            out[i] = switch (n.store) {
                .mxfp4 => blk: {
                    const byte = n.bytes[i / 2];
                    const code = if (i & 1 == 0) byte & 15 else byte >> 4;
                    const values = [_]f32{ 0, 0.5, 1, 1.5, 2, 3, 4, 6 };
                    const value = if (code & 8 == 0) values[code & 7] else -values[code & 7];
                    const e = n.bytes[rows_ * cols_ / 2 + r * (cols_ / 32) + c / 32];
                    break :blk value * std.math.ldexp(@as(f32, 1), @as(i32, e) - 127);
                },
                .fp8b32 => blk: {
                    const e = n.bytes[rows_ * cols_ + (r / 32) * (cols_ / 32) + c / 32];
                    break :blk codec.e4m3Value(n.bytes[i]) * std.math.ldexp(@as(f32, 1), @as(i32, e) - 127);
                },
                .trellis => unreachable,
            };
        };
    }
};
