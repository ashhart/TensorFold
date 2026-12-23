//! Position-based routing bias for the published DeepSeek-V4.1-Flash-1214 BOS spine.
const std = @import("std");

pub const layers = 40;
pub const experts = 384;
pub const Pair = struct { layer: u32, expert: u32 };
// The 22 expert indices supplied with the 1214 short-prompt stability specification.
pub const spine = [_]Pair{
    .{ .layer = 15, .expert = 355 }, .{ .layer = 16, .expert = 3 },   .{ .layer = 18, .expert = 147 },
    .{ .layer = 20, .expert = 180 }, .{ .layer = 21, .expert = 320 }, .{ .layer = 22, .expert = 121 },
    .{ .layer = 23, .expert = 268 }, .{ .layer = 24, .expert = 339 }, .{ .layer = 25, .expert = 244 },
    .{ .layer = 26, .expert = 170 }, .{ .layer = 27, .expert = 223 }, .{ .layer = 28, .expert = 7 },
    .{ .layer = 29, .expert = 18 },  .{ .layer = 29, .expert = 243 }, .{ .layer = 30, .expert = 50 },
    .{ .layer = 31, .expert = 370 }, .{ .layer = 33, .expert = 332 }, .{ .layer = 34, .expert = 344 },
    .{ .layer = 35, .expert = 282 }, .{ .layer = 35, .expert = 316 }, .{ .layer = 35, .expert = 364 },
    .{ .layer = 37, .expert = 290 },
};

pub fn parse(raw: ?[]const u8) !bool {
    const text = raw orelse return false;
    if (text.len == 0 or std.mem.eql(u8, text, "0")) return false;
    if (std.mem.eql(u8, text, "1")) return true;
    return error.InvalidDsNonBosGuard;
}

pub fn geometry(on: bool, layer_count: u32, expert_count: u32) !void {
    if (on and (layer_count != layers or expert_count != experts)) return error.DsNonBosGuardRequires1214Geometry;
}

pub fn masked(layer: u32, expert: u32) bool {
    for (spine) |pair| if (pair.layer == layer and pair.expert == expert) return true;
    return false;
}

pub fn affected(layer: u32) bool {
    for (spine) |pair| if (pair.layer == layer) return true;
    return false;
}

/// A caller-owned copy; checkpoint storage is never written, including its NaNs and signed zeros.
pub fn copy(layer: u32, original: []const f32, out: []f32) !void {
    if (original.len != experts or out.len != experts) return error.InvalidDsNonBosBiasWidth;
    @memcpy(out, original);
    for (spine) |pair| if (pair.layer == layer) {
        out[pair.expert] = -10000.0;
    };
}

pub fn useMasked(on: bool, layer: u32, position: u64) bool {
    return on and position != 0 and affected(layer);
}

/// A contiguous span for the unchanged Metal route kernel; bit r marks a position-0 row among the first 64.
pub fn span(rows: u32, first: u32, original_rows: u64) u32 {
    const original = first < 64 and original_rows & (@as(u64, 1) << @intCast(first)) != 0;
    var end = first + 1;
    while (end < rows) : (end += 1) {
        const next = end < 64 and original_rows & (@as(u64, 1) << @intCast(end)) != 0;
        if (next != original) break;
    }
    return end;
}

test {
    _ = @import("non_bos_guard_test.zig");
}
