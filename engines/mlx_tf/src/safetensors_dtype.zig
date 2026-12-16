//! Safetensors dtype widths: a tensor's shape must account for its data_offsets span exactly, whatever its dtype.
const std = @import("std");

const widths = [_]struct { []const u8, u8 }{
    .{ "BOOL", 1 }, .{ "U8", 1 },  .{ "I8", 1 },  .{ "F8_E4M3", 1 }, .{ "F8_E5M2", 1 }, .{ "F8_E8M0", 1 },
    .{ "U16", 2 },  .{ "I16", 2 }, .{ "F16", 2 }, .{ "BF16", 2 },    .{ "U32", 4 },     .{ "I32", 4 },
    .{ "F32", 4 },  .{ "U64", 8 }, .{ "I64", 8 }, .{ "F64", 8 },     .{ "C64", 8 },
};

/// Bytes per element of a whole-byte safetensors dtype; sub-byte and unknown dtypes return 0.
pub fn width(name: []const u8) usize {
    for (widths) |w| if (std.mem.eql(u8, w[0], name)) return w[1];
    return 0;
}

/// Refuses a shape whose element count overflows, or a whole-byte dtype whose shape does not span `span` bytes.
pub fn checkSpan(name: []const u8, shape: []const usize, span: usize) error{InvalidCheckpoint}!void {
    var count: usize = 1;
    for (shape) |d| count = std.math.mul(usize, count, d) catch return error.InvalidCheckpoint;
    const w = width(name);
    if (w == 0) return;
    const need = std.math.mul(usize, count, w) catch return error.InvalidCheckpoint;
    if (need != span) return error.InvalidCheckpoint;
}
