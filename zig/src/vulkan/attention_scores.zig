//! Global score storage for the same causal SDPA arithmetic as the shared-score pipeline.
const std = @import("std");
const dispatch = @import("dispatch.zig");
const Device = @import("device.zig").Device;
const View = @import("tensor.zig").View;

pub const Shaders = struct { bf16: []align(4) const u8, f32: []align(4) const u8 };

pub fn words(rows: u64, keys: u64) dispatch.Error!u64 {
    if (rows == 0 or keys == 0 or rows > keys or keys > 8192) return error.Invalid;
    const heads_rows = std.math.mul(u64, rows, 8) catch return error.TooLarge;
    return std.math.mul(u64, heads_rows, keys) catch return error.TooLarge;
}

pub const Pipelines = struct {
    bf16: dispatch.Pipeline,
    f32: dispatch.Pipeline,

    pub fn init(dev: *const Device, sh: Shaders) dispatch.Error!Pipelines {
        const layout: dispatch.Layout = .{ .bindings = 5, .push_bytes = @import("stage1_params").push_bytes, .writes = (1 << 3) | (1 << 4) };
        var bf16 = try dispatch.Pipeline.init(dev, sh.bf16, layout);
        errdefer bf16.deinit();
        return .{ .bf16 = bf16, .f32 = try dispatch.Pipeline.init(dev, sh.f32, layout) };
    }

    pub fn deinit(self: *Pipelines) void {
        self.f32.deinit();
        self.bf16.deinit();
    }

    pub fn bind(self: *Pipelines, y: View, q: View, k: View, v: View, scores: View, rows: u64, keys: u64) dispatch.Error!*dispatch.Pipeline {
        if (scores.kind != .f32 or scores.elements < try words(rows, keys)) return error.Invalid;
        if (scores.overlaps(y) or scores.overlaps(q) or scores.overlaps(k) or scores.overlaps(v)) return error.Aliased;
        const p = if (q.kind == .f32) &self.f32 else &self.bf16;
        try p.bind(&.{ q.bind(), k.bind(), v.bind(), y.bind(), scores.bind() });
        return p;
    }
};

test "global scores use a distinct region per query head and row, without truncating" {
    try std.testing.expectEqual(@as(u64, 8 * 64 * 8192), try words(64, 8192));
    try std.testing.expectEqual(@as(u64, 8 * 7169), try words(1, 7169));
    try std.testing.expectEqual(@as(u64, 8 * 16), try words(1, 16));
    try std.testing.expectError(error.Invalid, words(0, 8192));
    try std.testing.expectError(error.Invalid, words(1, 8193));
    try std.testing.expectError(error.Invalid, words(65, 64));
}
