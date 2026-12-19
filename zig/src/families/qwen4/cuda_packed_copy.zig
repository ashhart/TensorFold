//! Pitched BF16 projection copy descriptors for Qwen4 CUDA EXL3 and MTP column packing.

const std = @import("std");

pub fn packedCopy(comptime Copy: type, out: anytype, col: usize, y: @TypeOf(out)) !Copy {
    if (out.kind != .bf16 or y.kind != .bf16 or out.rows != y.rows or col > out.width or y.width > out.width - col) return error.Qwen4ProjectionShape;
    if (out.offset > out.buffer.len or try out.bytes() > out.buffer.len - out.offset) return error.Qwen4StateRange;
    if (y.offset > y.buffer.len or try y.bytes() > y.buffer.len - y.offset) return error.Qwen4StateRange;
    return .{
        .src = try y.buffer.at(y.offset),
        .src_pitch = y.width * 2,
        .dst = try out.buffer.at(out.offset + col * 2),
        .dst_pitch = out.width * 2,
        .width = y.width * 2,
        .height = y.rows,
    };
}

test "Qwen4 EXL3 pack: one pitched copy lands each BF16 row in the original column slice" {
    const B = struct {
        pub const Buffer = struct {
            len: usize,
            pub fn at(_: @This(), off: usize) !usize {
                return off;
            }
        };
    };
    const Copy = struct { src: usize, src_pitch: usize, dst: usize, dst_pitch: usize, width: usize, height: usize };
    const T = @import("arena.zig").Arena(B).Tensor;
    const x: T = .{ .buffer = .{ .len = 56 }, .offset = 8, .rows = 3, .width = 8, .kind = .bf16 };
    var y: T = .{ .buffer = .{ .len = 22 }, .offset = 4, .rows = 3, .width = 3, .kind = .bf16 };
    const p = try packedCopy(Copy, x, 5, y);
    try std.testing.expectEqual(Copy{ .src = 4, .src_pitch = 6, .dst = 18, .dst_pitch = 16, .width = 6, .height = 3 }, p);
    try std.testing.expectError(error.Qwen4ProjectionShape, packedCopy(Copy, x, 6, y));
    y.buffer.len -= 1;
    try std.testing.expectError(error.Qwen4StateRange, packedCopy(Copy, x, 5, y));
}
