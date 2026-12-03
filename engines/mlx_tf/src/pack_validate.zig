//! Bounds for the qk-tile packer's sources. `packTileWorker` indexes each
//! source's weights, scales and biases by row without any length check, so
//! crafted safetensors metadata (short tensors, mismatched shapes, or a
//! declared row count past the concatenated sources) reads out of bounds.
//! These checks run before the worker dispatches.
const std = @import("std");
const st = @import("safetensors.zig");

pub const Src = struct {
    w: ?st.Tensor,
    s: ?st.Tensor,
    b: ?st.Tensor,
    n: usize,
};

/// `rows_needed` rows are consumed from `srcs` in order; each row is `k`
/// columns wide with `groups` scale groups (packed sources) or `k` bf16
/// elements (raw sources). Returns error.InvalidCheckpoint when any source is
/// missing its weight or is too short for what the worker will index.
pub fn validate(srcs: []const Src, rows_needed: usize, groups: usize, k: usize) !void {
    var rows_seen: usize = 0;
    for (srcs) |src| {
        rows_seen += src.n;
        const w = src.w orelse return error.InvalidCheckpoint;
        if (src.s != null and src.b != null) {
            const need_w = std.math.mul(usize, src.n, k / 2) catch return error.InvalidCheckpoint;
            if (w.bytes.len < need_w) return error.InvalidCheckpoint;
            const need_sb = std.math.mul(usize, src.n, groups) catch return error.InvalidCheckpoint;
            if (src.s.?.asSlice(u16).len < need_sb or src.b.?.asSlice(u16).len < need_sb) return error.InvalidCheckpoint;
        } else {
            const need_w = std.math.mul(usize, src.n, k) catch return error.InvalidCheckpoint;
            if (w.asSlice(u16).len < need_w) return error.InvalidCheckpoint;
        }
    }
    if (rows_seen < rows_needed) return error.InvalidCheckpoint;
}

test "validate refuses pack sources too short for the rows they claim" {
    const a = std.testing.allocator;
    const w_ok: st.Tensor = .{ .bytes = try a.alloc(u8, 64 * 32 * 2), .dtype = .other, .shape = .{ 64, 32 } ++ @as([4]usize, @splat(0)), .rank = 2 };
    defer a.free(w_ok.bytes);
    const sb_ok: st.Tensor = .{ .bytes = try a.alloc(u8, 64 * 2 * 2), .dtype = .bf16, .shape = .{ 64, 2 } ++ @as([4]usize, @splat(0)), .rank = 2 };
    defer a.free(sb_ok.bytes);
    const w_short: st.Tensor = .{ .bytes = try a.alloc(u8, 8), .dtype = .other, .shape = .{ 8, 1 } ++ @as([4]usize, @splat(0)), .rank = 2 };
    defer a.free(w_short.bytes);
    const sb_short: st.Tensor = .{ .bytes = try a.alloc(u8, 4), .dtype = .bf16, .shape = .{2} ++ @as([5]usize, @splat(0)), .rank = 1 };
    defer a.free(sb_short.bytes);

    // Well-formed packed and bf16 sources pass.
    try validate(&.{.{ .w = w_ok, .s = sb_ok, .b = sb_ok, .n = 64 }}, 64, 2, 64);
    try validate(&.{.{ .w = w_ok, .s = null, .b = null, .n = 64 }}, 64, 2, 32);

    // Missing weight, unpaired scales/bias, short payloads.
    try std.testing.expectError(error.InvalidCheckpoint, validate(&.{.{ .w = null, .s = sb_ok, .b = sb_ok, .n = 64 }}, 64, 2, 64));
    try std.testing.expectError(error.InvalidCheckpoint, validate(&.{.{ .w = w_short, .s = sb_ok, .b = sb_ok, .n = 64 }}, 64, 2, 64));
    try std.testing.expectError(error.InvalidCheckpoint, validate(&.{.{ .w = w_ok, .s = sb_short, .b = sb_ok, .n = 64 }}, 64, 2, 64));
    try std.testing.expectError(error.InvalidCheckpoint, validate(&.{.{ .w = w_ok, .s = sb_ok, .b = sb_short, .n = 64 }}, 64, 2, 64));
    try std.testing.expectError(error.InvalidCheckpoint, validate(&.{.{ .w = w_short, .s = null, .b = null, .n = 64 }}, 64, 2, 32));

    // Declared shape can overstate the byte payload: the worker indexes the
    // byte-backed u16 slice, so capacity is what must be validated.
    const s_lie: st.Tensor = .{ .bytes = try a.alloc(u8, 4), .dtype = .bf16, .shape = .{ 64, 2 } ++ @as([4]usize, @splat(0)), .rank = 2 };
    defer a.free(s_lie.bytes);
    const w_lie: st.Tensor = .{ .bytes = try a.alloc(u8, 8), .dtype = .bf16, .shape = .{ 64, 32 } ++ @as([4]usize, @splat(0)), .rank = 2 };
    defer a.free(w_lie.bytes);
    try std.testing.expectError(error.InvalidCheckpoint, validate(&.{.{ .w = w_ok, .s = s_lie, .b = sb_ok, .n = 64 }}, 64, 2, 64));
    try std.testing.expectError(error.InvalidCheckpoint, validate(&.{.{ .w = w_lie, .s = null, .b = null, .n = 64 }}, 64, 2, 32));

    // Declared rows beyond the concatenated sources would run the worker off
    // the end of job.srcs.
    try std.testing.expectError(error.InvalidCheckpoint, validate(&.{.{ .w = w_ok, .s = sb_ok, .b = sb_ok, .n = 64 }}, 65, 2, 64));

    // Wrapping products refuse instead of under-allocating the comparison.
    const w_big: st.Tensor = .{ .bytes = w_ok.bytes, .dtype = .other, .shape = .{ 1, 32 } ++ @as([4]usize, @splat(0)), .rank = 2 };
    try std.testing.expectError(error.InvalidCheckpoint, validate(&.{.{ .w = w_big, .s = null, .b = null, .n = std.math.maxInt(usize) / 2 }}, 1, 2, 64));
}
