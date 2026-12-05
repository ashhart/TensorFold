//! Check byte-backed tensor capacities before dispatching the qk tile worker.
const std = @import("std");
const st = @import("safetensors.zig");

pub const Src = struct {
    w: ?st.Tensor,
    s: ?st.Tensor,
    b: ?st.Tensor,
    n: usize,
};

/// Refuse missing weights, short payloads and row totals that cannot cover the requested pack.
pub fn validate(srcs: []const Src, rows_needed: usize, groups: usize, k: usize) !void {
    var rows_seen: usize = 0;
    for (srcs) |src| {
        rows_seen = std.math.add(usize, rows_seen, src.n) catch return error.InvalidCheckpoint;
        const w = src.w orelse return error.InvalidCheckpoint;
        if (src.s != null and src.b != null) {
            const need_w = std.math.mul(usize, src.n, k / 2) catch return error.InvalidCheckpoint;
            if (w.bytes.len < need_w) return error.InvalidCheckpoint;
            const need_sb = std.math.mul(usize, src.n, groups) catch return error.InvalidCheckpoint;
            try halfCapacity(src.s.?, need_sb);
            try halfCapacity(src.b.?, need_sb);
        } else {
            const need_w = std.math.mul(usize, src.n, k) catch return error.InvalidCheckpoint;
            try halfCapacity(w, need_w);
        }
    }
    if (rows_seen < rows_needed) return error.InvalidCheckpoint;
}

fn halfCapacity(t: st.Tensor, count: usize) !void {
    const bytes = std.math.mul(usize, count, 2) catch return error.InvalidCheckpoint;
    if (t.bytes.len % 2 != 0 or t.bytes.len < bytes) return error.InvalidCheckpoint;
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

    // The worker indexes actual bytes, even when the shape claims more elements.
    const s_lie: st.Tensor = .{ .bytes = try a.alloc(u8, 4), .dtype = .bf16, .shape = .{ 64, 2 } ++ @as([4]usize, @splat(0)), .rank = 2 };
    defer a.free(s_lie.bytes);
    const w_lie: st.Tensor = .{ .bytes = try a.alloc(u8, 8), .dtype = .bf16, .shape = .{ 64, 32 } ++ @as([4]usize, @splat(0)), .rank = 2 };
    defer a.free(w_lie.bytes);
    try std.testing.expectError(error.InvalidCheckpoint, validate(&.{.{ .w = w_ok, .s = s_lie, .b = sb_ok, .n = 64 }}, 64, 2, 64));
    try std.testing.expectError(error.InvalidCheckpoint, validate(&.{.{ .w = w_lie, .s = null, .b = null, .n = 64 }}, 64, 2, 32));

    // Refuse row counts beyond the concatenated sources.
    try std.testing.expectError(error.InvalidCheckpoint, validate(&.{.{ .w = w_ok, .s = sb_ok, .b = sb_ok, .n = 64 }}, 65, 2, 64));

    // Wrapping products refuse instead of under-allocating the comparison.
    const w_big: st.Tensor = .{ .bytes = w_ok.bytes, .dtype = .other, .shape = .{ 1, 32 } ++ @as([4]usize, @splat(0)), .rank = 2 };
    try std.testing.expectError(error.InvalidCheckpoint, validate(&.{.{ .w = w_big, .s = null, .b = null, .n = std.math.maxInt(usize) / 2 }}, 1, 2, 64));
}

test "validate refuses a wrapping total row count" {
    const w: st.Tensor = .{ .bytes = &.{}, .dtype = .bf16, .shape = @splat(0), .rank = 1 };
    const srcs = [_]Src{
        .{ .w = w, .s = null, .b = null, .n = std.math.maxInt(usize) },
        .{ .w = w, .s = null, .b = null, .n = 1 },
    };
    try std.testing.expectError(error.InvalidCheckpoint, validate(&srcs, 1, 0, 0));
}

fn tensor(bytes: []const u8) st.Tensor {
    return .{ .bytes = bytes, .dtype = .bf16, .shape = .{ 1, 1, 0, 0, 0, 0 }, .rank = 2 };
}

test "odd-byte scale returns InvalidCheckpoint" {
    const bytes = [_]u8{ 0, 0, 0 };
    try std.testing.expectError(error.InvalidCheckpoint, validate(&.{.{ .w = tensor(&bytes), .s = tensor(&bytes), .b = tensor(bytes[0..2]), .n = 1 }}, 1, 1, 2));
}

test "odd-byte bias returns InvalidCheckpoint" {
    const bytes = [_]u8{ 0, 0, 0 };
    try std.testing.expectError(error.InvalidCheckpoint, validate(&.{.{ .w = tensor(&bytes), .s = tensor(bytes[0..2]), .b = tensor(&bytes), .n = 1 }}, 1, 1, 2));
}

test "odd-byte raw weight returns InvalidCheckpoint" {
    const bytes = [_]u8{ 0, 0, 0 };
    try std.testing.expectError(error.InvalidCheckpoint, validate(&.{.{ .w = tensor(&bytes), .s = null, .b = null, .n = 1 }}, 1, 1, 1));
}

test "published Qwen3.5 2B affine geometry accepts honest capacities" {
    // Qwen35_2b_config.json: affine 4-bit, group 64, hidden 2048, intermediate 6144, head 256.
    const a = std.testing.allocator;
    for ([_][2]usize{ .{ 2048, 2048 }, .{ 6144, 2048 }, .{ 2048, 6144 }, .{ 256, 2048 } }) |nk| {
        const n, const k = nk;
        const w = try a.alloc(u8, n * k / 2);
        defer a.free(w);
        const sb = try a.alloc(u8, n * (k / 64) * 2);
        defer a.free(sb);
        try validate(&.{.{ .w = tensor(w), .s = tensor(sb), .b = tensor(sb), .n = n }}, n, k / 64, k);
        const raw = try a.alloc(u8, n * k * 2);
        defer a.free(raw);
        try validate(&.{.{ .w = tensor(raw), .s = null, .b = null, .n = n }}, n, k / 64, k);
    }
}
