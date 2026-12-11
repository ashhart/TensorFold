//! The fp16 Neural Engine prompt share is selected explicitly, on any chip whose ANE answers.
const std = @import("std");
pub const default_columns: u32 = 0;
/// Loading the optional fp16 share does not establish exact output identity with the GPU path.
pub const exact_output_qualified = false;
/// 32 MiB stays the measured bound; this family's programs hold no more and it remains a safe price.
pub const build_runtime_overhead: ?u64 = 32 << 20;

/// The share owns whole 64-column groups of the shared expert's gate/up and leaves the GPU a compilable tail.
pub fn requested(n: u32, intermediate: usize) bool {
    if (n == 0 or n >= intermediate or n % 64 != 0) return false;
    return (intermediate - n) % 64 == 0;
}

pub fn columns(value: ?[]const u8, intermediate: usize) !u32 {
    const n = if (value) |text| try std.fmt.parseInt(u32, text, 10) else default_columns;
    if (n != 0 and !requested(n, intermediate)) return error.BadAneColumns;
    return n;
}

/// Only explicit opt-in columns, stock weights, no requested tensor-parallel peer and an available ANE load the share.
pub fn shouldLoad(n: u32, xpack: bool, tp_requested: bool, ane_available: bool) bool {
    return n != 0 and !xpack and !tp_requested and ane_available;
}

test "ANE policy: the default is off and an explicit column count selects the opt-in" {
    try std.testing.expectEqual(@as(u32, 0), default_columns);
    try std.testing.expectEqual(@as(u32, 0), try columns(null, 640));
    try std.testing.expectEqual(@as(u32, 0), try columns("0", 640));
    try std.testing.expectEqual(@as(u32, 384), try columns("384", 640));
    try std.testing.expectEqual(@as(u32, 0), try columns(null, 512));
    try std.testing.expectEqual(@as(u32, 0), try columns("0", 512));
    try std.testing.expectEqual(@as(u32, 256), try columns("256", 512));
    try std.testing.expect(!requested(0, 640));
    try std.testing.expect(requested(384, 640));
    try std.testing.expect(!requested(0, 512));
    try std.testing.expect(requested(256, 512));
    try std.testing.expect(!shouldLoad(0, false, false, true));
    try std.testing.expect(!shouldLoad(384, true, false, true));
    try std.testing.expect(!shouldLoad(384, false, true, true));
    try std.testing.expect(!shouldLoad(384, false, false, false));
    try std.testing.expect(shouldLoad(384, false, false, true));
    try std.testing.expect(!exact_output_qualified);
}

test "ANE policy: malformed, oversized and off-pipeline overrides keep refusing" {
    try std.testing.expectError(error.InvalidCharacter, columns("", 640));
    try std.testing.expectError(error.Overflow, columns("-1", 640));
    try std.testing.expectError(error.InvalidCharacter, columns("no", 640));
    try std.testing.expectError(error.Overflow, columns("4294967296", 640));
    try std.testing.expectError(error.BadAneColumns, columns("12", 640));
    try std.testing.expectError(error.BadAneColumns, columns("640", 640));
    try std.testing.expectError(error.BadAneColumns, columns("704", 640));
    try std.testing.expectError(error.BadAneColumns, columns("512", 512));
}

test "ANE policy: the loader admits the share on the requested pair, before r.tp is opened" {
    const src = @embedFile("engine_load.zig");
    const call = std.mem.indexOf(u8, src, "ane_policy.shouldLoad(").?;
    const args = src[call..std.mem.indexOfScalarPos(u8, src, call, '\n').?];
    try std.testing.expect(std.mem.indexOf(u8, args, "tp_path != null") != null);
    try std.testing.expect(std.mem.indexOf(u8, args, "r.tp") == null);
    const peer = std.mem.indexOf(u8, src, "const tp_path: ?[]const u8 = speed_up orelse").?;
    const opened = std.mem.indexOf(u8, src, "r.tp = try fz.Tp2.init(").?;
    try std.testing.expect(peer < call and call < opened);
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, src, "const tp_path: ?[]const u8"));
}
