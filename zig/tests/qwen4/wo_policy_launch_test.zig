//! TF_WO_* load policy under the recording Metal device, using only APIs the contributor head has (fail-before).
const std = @import("std");
const builtin = @import("builtin");
const metal = @import("metal");
const wo = @import("core").weight_only;
const M = @import("metal_projection");
const T = std.testing;

const c_env = if (builtin.os.tag == .windows) struct {
    fn setenv(_: [*:0]const u8, _: [*:0]const u8, _: c_int) c_int {
        unreachable;
    }
    fn unsetenv(_: [*:0]const u8) c_int {
        unreachable;
    }
} else struct {
    extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
    extern "c" fn unsetenv(name: [*:0]const u8) c_int;
};

const switches = [_][*:0]const u8{ "TF_WO_BF16_FAST", "TF_WO_BF16_TILED", "TF_WO_BF16_SG", "TF_WO_MLX8_FAST", "TF_WO_MLX8_TILED", "TF_WO_MLX8_SG", "TF_WO_MLX8_SG64", "TF_WO_MLX8_DEEPK_4R" };
const main_text = @embedFile("../../kernels/metal/core/weight_only.metal") ++ @embedFile("../../kernels/metal/core/weight_only_fast_math.metal") ++ @embedFile("../../kernels/metal/core/weight_only_fast.metal") ++ @embedFile("../../kernels/metal/core/weight_only_argmax.metal");
const opt_text = @embedFile("../../kernels/metal/core/weight_only_gemv.metal") ++ @embedFile("../../kernels/metal/core/weight_only_sg.metal") ++ @embedFile("../../kernels/metal/core/weight_only_gemv4.metal") ++ @embedFile("../../kernels/metal/core/weight_only_sg4.metal");

fn clear() void {
    for (switches) |name| _ = c_env.unsetenv(name);
}

fn text(a: std.mem.Allocator, with_opt: bool) ![]u8 {
    return M.source(a, @embedFile("../../kernels/metal/core/weight_only.h"), if (with_opt) main_text ++ opt_text else main_text, true);
}

fn mv(bytes: []u8) M.View {
    return .{ .buffer = .{ .bytes = bytes }, .len = bytes.len };
}

/// Runs one 4-row BF16 projection (n 64, k 64) and returns the pipeline name it launched.
fn launch(k: *const M.Kernels, a: std.mem.Allocator) ![]const u8 {
    const x = try a.alignedAlloc(u8, .@"16", 4 * 64 * 2);
    defer a.free(x);
    const w = try a.alignedAlloc(u8, .@"16", 64 * 64 * 2);
    defer a.free(w);
    const out = try a.alignedAlloc(u8, .@"16", 4 * 64 * 2);
    defer a.free(out);
    var dummy: [16]u8 align(16) = @splat(0);
    @memset(x, 0);
    @memset(w, 0);
    const p: wo.Params = .{ .rows = 4, .n = 64, .k = 64, .format = .bf16, .group = 64, .scale_kind = .bf16 };
    const d: M.View = .{ .buffer = .{ .bytes = &dummy }, .len = 0 };
    try k.encode(.{}, p, mv(x), mv(w), d, d, mv(out));
    return metal.picked;
}

test "TF_WO launch: unset, or child switches without FAST, attempt only main's pipelines even with the opt-in source" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    const a = T.allocator;
    for ([_]bool{ false, true }) |children| for ([_]bool{ false, true }) |with_opt| {
        clear();
        if (children) for ([_][*:0]const u8{ "TF_WO_BF16_SG", "TF_WO_MLX8_SG", "TF_WO_MLX8_SG64", "TF_WO_MLX8_DEEPK_4R" }) |name| {
            _ = c_env.setenv(name, "1", 1);
        };
        if (children) _ = c_env.setenv("TF_WO_BF16_TILED", "0", 1);
        const t = try text(a, with_opt);
        defer a.free(t);
        metal.attempt_count = 0;
        var k = try M.Kernels.load(.{}, t, true);
        try T.expectEqual(M.names.len, metal.attempt_count);
        for (M.names, metal.attempts[0..M.names.len]) |want, got| try T.expectEqualStrings(want, got);
        try T.expectEqualStrings("tf_weight_only_projection", try launch(&k, a));
        k.deinit();
        try T.expectEqual(@as(usize, 0), metal.live);
    };
    clear();
}

test "TF_WO launch: a blank, padded or word value refuses load before any pipeline is created" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    const a = T.allocator;
    const t = try text(a, true);
    defer a.free(t);
    for (switches) |name| for ([_][*:0]const u8{ "", " ", " 1", "1 ", "yes", "true", "2" }) |bad| {
        clear();
        _ = c_env.setenv(name, bad, 1);
        metal.attempt_count = 0;
        try T.expectError(error.InvalidEnvironment, M.Kernels.load(.{}, t, true));
        try T.expectEqual(@as(usize, 0), metal.attempt_count);
        try T.expectEqual(@as(usize, 0), metal.live);
    };
    clear();
}

test "TF_WO launch: the policy is read once at load, so a later environment change never moves a launch" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    const a = T.allocator;
    const t = try text(a, true);
    defer a.free(t);
    clear();
    _ = c_env.setenv("TF_WO_BF16_FAST", "1", 1);
    var on = try M.Kernels.load(.{}, t, true);
    _ = c_env.setenv("TF_WO_BF16_FAST", "0", 1);
    try T.expectEqualStrings("tf_wo_bf16_gemm_wide_4r", try launch(&on, a));
    try T.expectEqual(@as(usize, 4), metal.groups.width);
    try T.expectEqual(@as(usize, 1), metal.groups.height);
    on.deinit();
    var off = try M.Kernels.load(.{}, t, true);
    _ = c_env.setenv("TF_WO_BF16_FAST", "1", 1);
    try T.expectEqualStrings("tf_weight_only_projection", try launch(&off, a));
    off.deinit();
    clear();
    try T.expectEqual(@as(usize, 0), metal.live);
}
