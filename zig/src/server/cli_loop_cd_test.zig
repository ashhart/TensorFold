//! --loop-cd-omega and --loop-cd-ref: parsed, refused when malformed, carried to the request; split from cli_test.zig.
const std = @import("std");
const cli = @import("cli.zig");
const Usage = cli.Usage;
const Args = cli.Args;
const request = cli.request;
const cudaFlag = cli.Test.cudaFlag;

test "--loop-cd-omega and --loop-cd-ref reach the engine request; malformed values are refused" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var u: Usage = .{};
    var out: Args = .{};
    // no weight: the sidecar's
    try std.testing.expectEqual(@as(?f32, null), (try request(a, "d", "qwen4_exp", out)).loop_cd_omega);
    try std.testing.expect(try cudaFlag(a, &out, "--loop-cd-omega", "0.15", &u));
    try std.testing.expectEqual(@as(?f32, 0.15), (try request(a, "d", "qwen4_exp", out)).loop_cd_omega);
    try std.testing.expectEqual(@as(?bool, null), (try request(a, "d", "qwen4_exp", out)).loop_cd_ref_first);
    try std.testing.expect(try cudaFlag(a, &out, "--loop-cd-ref", "first", &u));
    try std.testing.expectEqual(@as(?bool, true), (try request(a, "d", "qwen4_exp", out)).loop_cd_ref_first);
    try std.testing.expect(try cudaFlag(a, &out, "--loop-cd-ref", "prev", &u));
    try std.testing.expectEqual(@as(?bool, false), (try request(a, "d", "qwen4_exp", out)).loop_cd_ref_first);
    try std.testing.expectError(error.Usage, cudaFlag(a, &out, "--loop-cd-ref", "last", &u));
    try std.testing.expectError(error.Usage, cudaFlag(a, &out, "--loop-cd-omega", "inf", &u));
    try std.testing.expectError(error.Usage, cudaFlag(a, &out, "--loop-cd-omega", "high", &u));
}
