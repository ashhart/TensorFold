//! The actual exceptional selector's picks and selected values against the full padded block rule.
const std = @import("std");
const options = @import("test_options");
const t = std.testing;
extern fn tf_route_nonfinite_host(f32) c_int;
extern fn tf_route_topk_exceptional_host([*]const f32, c_int, c_int, c_int, [*]i32, [*]f32, [*]f32) void;

fn compare(row: []const f32, k: usize) !void {
    var picks: [34]i32 = @splat(-19);
    var want: [34]i32 = @splat(-19);
    var values: [34]f32 = @splat(23);
    var want_values: [34]f32 = @splat(23);
    var weights: [34]f32 = @splat(-17);
    var want_weights: [34]f32 = @splat(-17);
    tf_route_topk_exceptional_host(row.ptr, @intCast(row.len), @intCast(k), if (options.key_control) 2 else 0, picks[1..].ptr, values[1..].ptr, weights[1..].ptr);
    tf_route_topk_exceptional_host(row.ptr, @intCast(row.len), @intCast(k), 1, want[1..].ptr, want_values[1..].ptr, want_weights[1..].ptr);
    try t.expectEqualSlices(i32, &want, &picks);
    try t.expectEqualSlices(u8, std.mem.asBytes(&want_values), std.mem.asBytes(&values));
    try t.expectEqualSlices(u8, std.mem.asBytes(&want_weights), std.mem.asBytes(&weights));
}

test "route top-k exceptional: native detector covers both NaN signs, infinities and signed zeros" {
    for ([_]u32{ 0x7fc00000, 0xffc00000, 0x7f800001, 0xff800001, 0x7f800000, 0xff800000 }) |bits|
        try t.expectEqual(@as(c_int, 1), tf_route_nonfinite_host(@bitCast(bits)));
    for ([_]u32{ 0, 0x80000000, 1, 0x80000001, 0x7f7fffff, 0xff7fffff }) |bits|
        try t.expectEqual(@as(c_int, 0), tf_route_nonfinite_host(@bitCast(bits)));
}

test "route top-k exceptional: native picks, selected values and host weights equal the padded block rule" {
    var row: [512]f32 = undefined;
    const nan: f32 = @bitCast(@as(u32, 0x7fc00000));
    const negative_nan: f32 = @bitCast(@as(u32, 0xffc00000));
    const inf = std.math.inf(f32);
    for ([_]usize{ 1, 2, 3, 31, 32, 33, 127, 128, 129, 509, 511, 512 }) |ne| {
        for (0..8) |kind| {
            for (row[0..ne], 0..) |*v, i| v.* = switch (kind) {
                0 => nan,
                1 => if (i % 2 == 0) negative_nan else nan,
                2 => if (i == 0) 0 else -inf,
                3 => if (i % 3 == 0) nan else @floatFromInt(i % 7),
                4 => if (i % 2 == 0) inf else -inf,
                5 => if (i % 2 == 0) @as(f32, @bitCast(@as(u32, 0x80000000))) else 0,
                6 => -inf,
                else => @floatFromInt(i % 3),
            };
            for ([_]usize{ 1, @min(ne, 8), @min(ne, 32) }) |k| try compare(row[0..ne], k);
        }
    }
}

test "route top-k exceptional: all-NaN uses the padded sentinel and exhausted finite picks are reset" {
    const nan: f32 = @bitCast(@as(u32, 0x7fc00000));
    try compare(&.{ nan, nan }, 2);
    try compare(&.{ 0, -std.math.inf(f32) }, 2);
    try compare(&.{ nan, 0 }, 1);
}

test "route top-k exceptional: actual device regression bodies compile without executing a GPU" {
    const device = @import("route_rows_exceptional_tests.zig");
    const cuda = @import("cuda");
    const check = @import("check.zig");
    const run: *const fn (check.Gpu, *const cuda.route_rows.RouteRows) anyerror!void = &device.run;
    std.mem.doNotOptimizeAway(run);
}
