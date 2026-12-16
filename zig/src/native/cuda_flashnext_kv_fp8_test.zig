//! TF_FLASHNEXT_KV_FP8 and --kv-cache fp8 refusals through production CUDA and non-CUDA openers before device work.
const std = @import("std");
const cuda = @import("cuda.zig");
const qwen4_cuda = @import("qwen4_cuda.zig");
const kv8 = @import("sys").flashnext_kv_fp8;
const env = @import("sys").env;
const t = std.testing;

test "flashnext kv fp8 switch refuses cuda.open and qwen4_cuda.open by name before device work" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const missing = "/missing-flashnext-kv-fp8-checkpoint";

    _ = env.setenv(kv8.env_name, "1", 1);
    defer _ = env.unsetenv(kv8.env_name);

    const cases = [_]struct { mt: []const u8, want: []const u8 }{
        .{ .mt = "qwen4_moe", .want = kv8.refused_cuda },
        .{ .mt = "qwen4_moe_text", .want = kv8.refused_cuda },
        .{ .mt = "qwen4_exp", .want = kv8.refused_non_qwen4 },
        .{ .mt = "qwen3_5", .want = kv8.refused_non_qwen4 },
    };
    for (cases) |c| {
        var problem: []const u8 = "";
        try t.expect(try cuda.open(a, t.allocator, t.io, .{ .dir = missing, .model_type = c.mt }, &problem) == null);
        try t.expectEqualStrings(c.want, problem);
    }

    var q4_problem: []const u8 = "";
    try t.expect(try qwen4_cuda.open(a, t.allocator, t.io, .{ .dir = missing, .model_type = "qwen4_moe" }, &q4_problem) == null);
    try t.expectEqualStrings(kv8.refused_cuda, q4_problem);

    const blanks: []const [:0]const u8 = if (@import("sys").windows) &.{" "} else &.{ "", " " };
    for (blanks) |blank| {
        _ = env.setenv(kv8.env_name, blank, 1);
        var problem: []const u8 = "";
        try t.expect(try cuda.open(a, t.allocator, t.io, .{ .dir = missing, .model_type = "qwen4_moe" }, &problem) == null);
        const want = try std.fmt.allocPrint(a, "TF_FLASHNEXT_KV_FP8=\"{s}\": expected 0 or 1", .{blank});
        try t.expect(std.mem.startsWith(u8, problem, want));
    }

    _ = env.setenv(kv8.env_name, "0", 1);
    var kv_flag_problem: []const u8 = "";
    try t.expect(try qwen4_cuda.open(a, t.allocator, t.io, .{ .dir = missing, .model_type = "qwen4_moe", .kv8 = true }, &kv_flag_problem) == null);
    try t.expect(std.mem.indexOf(u8, kv_flag_problem, "--kv-cache fp8") != null);

    const fnx = @import("flashnext").native;
    try t.expectStringStartsWith(cuda.refusals.family(fnx, .{ .dir = missing, .model_type = "qwen4_exp", .kv8 = true }).?, "--kv-cache fp8");
}
