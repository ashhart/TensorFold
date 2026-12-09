//! Host-only chip-aware dispatch helpers for pure Metal 3.2 EXL3 fast kernels (`moe128` vs 16-col `W=8`).
const std = @import("std");

/// Maximum ungrouped decode/verify row count on the fast EXL3 MoE path (18 rows = 108 slots at topk=6).
pub const ungrouped_fast_max_rows: u32 = 18;
/// Default ungrouped row cap when the fast indirect-bucketed EXL3 MoE path is inactive.
pub const ungrouped_default_max_rows: u32 = 7;
/// Narrow-N threshold (columns) below which 16-col narrow dense kernels saturate GPU cores better than 128-col fused.
pub const narrow_n_default: u32 = 1536;

/// True when `device_name` identifies a dual-die Apple Silicon Ultra GPU (case-insensitive ASCII).
pub fn isUltraDevice(device_name: []const u8) bool {
    const needle = "ultra";
    if (device_name.len < needle.len) return false;
    var i: usize = 0;
    while (i + needle.len <= device_name.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(device_name[i .. i + needle.len], needle)) return true;
    }
    return false;
}

/// True when `generation` is Apple10+ (`applegpu_g17` / M5 and newer), with a name fallback when `generation == 0`.
pub fn isApple10OrNewer(device_name: []const u8, generation: u32) bool {
    if (generation != 0) return generation >= 17;
    return parseAppleMSeries(device_name) >= 5;
}

/// Parses `N` from `"Apple M<N>..."` (case-insensitive) when `MTLArchitecture` is unavailable; 0 otherwise.
fn parseAppleMSeries(device_name: []const u8) u32 {
    var i: usize = 0;
    while (i + 2 < device_name.len) : (i += 1) {
        if ((device_name[i] == 'M' or device_name[i] == 'm') and
            (i == 0 or device_name[i - 1] == ' ') and
            std.ascii.isDigit(device_name[i + 1]))
        {
            var end = i + 1;
            while (end < device_name.len and std.ascii.isDigit(device_name[end])) end += 1;
            return std.fmt.parseInt(u32, device_name[i + 1 .. end], 10) catch 0;
        }
    }
    return 0;
}

/// Chip-aware `moe128` (512 thr) vs 16-col `W=8` (256 thr): single-die M5+ uses moe128; Ultra/pre-M5 use W=8.
pub fn preferMoe128(device_name: []const u8, generation: u32, override: ?bool) bool {
    if (override) |v| return v;
    if (isUltraDevice(device_name)) return false;
    return isApple10OrNewer(device_name, generation);
}

/// Ungrouped routed-MoE row cap: 18 rows when fast indirect-bucketed EXL3 MoE is active, else 7 (unless overridden).
pub fn ungroupedMaxRows(fast_active: bool, override: ?u32) u32 {
    if (override) |v| return v;
    return if (fast_active) ungrouped_fast_max_rows else ungrouped_default_max_rows;
}

/// Maps EXL3 trellis width in half-bits to the dense/narrow kernel table index (`6, 8, 10, 12` -> `0..3`).
pub fn fastHalvesIdx(halves: u32) ?usize {
    return switch (halves) {
        6 => 0,
        8 => 1,
        10 => 2,
        12 => 3,
        else => null,
    };
}

pub const RowPick = struct { idx: usize, r: usize };

/// Selects the dense/narrow multi-row specialization (`r1, r2, r4, r5, r6`).
pub fn fastRowPick(rows: u32) RowPick {
    return switch (rows) {
        1 => .{ .idx = 0, .r = 1 },
        2 => .{ .idx = 1, .r = 2 },
        3, 4 => .{ .idx = 2, .r = 4 },
        5 => .{ .idx = 3, .r = 5 },
        6 => .{ .idx = 4, .r = 6 },
        else => .{ .idx = 2, .r = 4 },
    };
}

/// Selects the batched-matrix multi-row specialization (`r2, r4, r5, r6`).
pub fn batchedRowPick(total_r: usize) RowPick {
    return switch (total_r) {
        2 => .{ .idx = 0, .r = 2 },
        3, 4 => .{ .idx = 1, .r = 4 },
        5 => .{ .idx = 2, .r = 5 },
        6 => .{ .idx = 3, .r = 6 },
        else => .{ .idx = 1, .r = 4 },
    };
}

/// Split-K factor for 16-col narrow dense kernels fused with `tf_exl3_rotate_out_reduce`.
pub fn narrowSplits(n: u32, k: u32, no_epilogue: bool) u32 {
    if (no_epilogue) return 1;
    if (n <= 640 and k >= 1024) return 4;
    if (n <= 640 and k >= 512) return 2;
    if (n <= 1536 and k >= 1024) return 2;
    return 1;
}

/// Split-K factor for 16x32 SGMM prefill kernels fused with `tf_exl3_rotate_out_reduce`.
pub fn sgmm16Splits(n: u32, k: u32, no_epilogue: bool) u32 {
    if (no_epilogue or k < 1024) return 1;
    if (n <= 640) return 4;
    if (n <= 2304) return 2;
    return 1;
}

test "chip-aware moe128 auto-dispatch across M5 Max, M5 Ultra, M4 Max, M3 Ultra, M2 Ultra and overrides" {
    // Single-die M5 / Apple10+ selects moe128 (512 thr/TG).
    try std.testing.expect(preferMoe128("Apple M5 Max", 17, null));
    try std.testing.expect(preferMoe128("Apple M5 Pro", 17, null));
    try std.testing.expect(preferMoe128("Apple M5", 17, null));
    try std.testing.expect(preferMoe128("Apple M6 Max", 18, null));
    // Name fallback when MTLArchitecture generation is unavailable (0).
    try std.testing.expect(preferMoe128("Apple M5 Max", 0, null));
    try std.testing.expect(!preferMoe128("Apple M5 Ultra", 0, null));

    // Dual-die Ultra GPUs and pre-M5 GPUs select 16-col W=8 (256 thr/TG).
    try std.testing.expect(!preferMoe128("Apple M5 Ultra", 17, null));
    try std.testing.expect(!preferMoe128("Apple M4 Max", 16, null));
    try std.testing.expect(!preferMoe128("Apple M3 Ultra", 15, null));
    try std.testing.expect(!preferMoe128("Apple M2 Ultra", 14, null));
    try std.testing.expect(!preferMoe128("Apple M1 Max", 13, null));
    try std.testing.expect(!preferMoe128("Unknown GPU", 0, null));

    // Explicit TF_EXL3_FAST_MOE128={0,1} overrides always win regardless of chip.
    for ([_]struct { name: []const u8, gen: u32 }{
        .{ .name = "Apple M5 Max", .gen = 17 },
        .{ .name = "Apple M5 Ultra", .gen = 17 },
        .{ .name = "Apple M4 Max", .gen = 16 },
        .{ .name = "Apple M3 Ultra", .gen = 15 },
        .{ .name = "Apple M2 Ultra", .gen = 14 },
    }) |chip| {
        try std.testing.expect(preferMoe128(chip.name, chip.gen, true));
        try std.testing.expect(!preferMoe128(chip.name, chip.gen, false));
    }
}

test "ungrouped row threshold and split helpers" {
    try std.testing.expectEqual(@as(u32, 18), ungroupedMaxRows(true, null));
    try std.testing.expectEqual(@as(u32, 7), ungroupedMaxRows(false, null));
    try std.testing.expectEqual(@as(u32, 12), ungroupedMaxRows(true, 12));
    try std.testing.expectEqual(@as(?usize, 0), fastHalvesIdx(6));
    try std.testing.expectEqual(@as(?usize, 1), fastHalvesIdx(8));
    try std.testing.expectEqual(@as(?usize, 2), fastHalvesIdx(10));
    try std.testing.expectEqual(@as(?usize, 3), fastHalvesIdx(12));
    try std.testing.expectEqual(@as(?usize, null), fastHalvesIdx(5));
    try std.testing.expectEqual(@as(u32, 4), narrowSplits(512, 2048, false));
    try std.testing.expectEqual(@as(u32, 2), narrowSplits(1536, 2048, false));
    try std.testing.expectEqual(@as(u32, 1), narrowSplits(512, 2048, true));
    try std.testing.expectEqual(@as(u32, 2), sgmm16Splits(2304, 5120, false));
    try std.testing.expectEqual(@as(u32, 1), sgmm16Splits(5120, 2304, false));
}
