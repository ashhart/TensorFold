//! Per-call inverse frequencies followed by interleaved cosine/sine words shared by every DFlash2 backend.
const std = @import("std");
pub const max_bytes = (256 + 128 * 512) * @sizeOf(f32);

pub fn inverse(theta: f64, dim: u32, i: usize) f32 {
    return @floatCast(1.0 / std.math.pow(f64, theta, @as(f64, @floatFromInt(2 * i)) / @as(f64, @floatFromInt(dim))));
}

pub fn build(a: std.mem.Allocator, positions: []const u64, dim: u32, theta: f64) ![]f32 {
    return buildRows(a, positions, dim, theta, 128);
}

/// `build` for a target whose passes take up to `most` rows.
pub fn buildRows(a: std.mem.Allocator, positions: []const u64, dim: u32, theta: f64, most: usize) ![]f32 {
    @setFloatMode(.strict);
    if (positions.len == 0 or positions.len > most or dim == 0 or dim > 512 or dim % 2 != 0 or !std.math.isFinite(theta) or theta <= 0) return error.DraftOperatorShape;
    for (positions) |p| if (p > std.math.maxInt(i32)) return error.DraftOperatorShape;
    const half = dim / 2;
    const words = try a.alloc(f32, half + positions.len * dim);
    for (words[0..half], 0..) |*v, i| v.* = inverse(theta, dim, i);
    for (positions, 0..) |pos, row| for (words[0..half], 0..) |inv, i| {
        const angle: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(pos)))) * inv;
        const at = half + 2 * (row * half + i);
        words[at] = @floatCast(@cos(@as(f64, angle)));
        words[at + 1] = @floatCast(@sin(@as(f64, angle)));
    };
    return words;
}

/// Writes are ordered with consumers; the backend retains each upload's source until its copy completes.
pub fn DeviceTable(comptime B: type) type {
    return struct {
        buffer: ?B.Buffer = null,
        capacity: usize = 0,
        pub fn write(self: *@This(), b: *B, words: []const f32) !B.Buffer {
            const bytes = std.mem.sliceAsBytes(words);
            if (bytes.len > self.capacity) {
                const buffer = try b.allocate(bytes.len);
                if (self.buffer) |old| b.release(old);
                self.buffer = buffer;
                self.capacity = bytes.len;
            }
            const buffer = self.buffer orelse return error.DraftOperatorShape;
            try b.write(buffer, 0, bytes);
            return buffer;
        }
        pub fn deinit(self: *@This(), b: *B) void {
            if (self.buffer) |buffer| b.release(buffer);
            self.* = .{};
        }
    };
}
