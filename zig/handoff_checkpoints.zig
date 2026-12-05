//! Published config bytes and provenance pin the hybrid handoff startup guards.
const std = @import("std");
const Checkpoint = struct { repository: []const u8, revision: []const u8, blob: []const u8, config: []const u8, bytes: usize, accepted: bool };
pub const checkpoints = [_]Checkpoint{
    .{ .repository = "TensorFold/Qwen3.8-27B-MLX-4bit", .revision = "70ae7fac63274ff2eac54152031433374cb80f2f", .blob = "3fb03e916f494e6745aa23df751da26f79e06470", .config = @embedFile("tests/fixtures/remote-prefill/qwen27.json"), .bytes = 4932, .accepted = true },
    .{ .repository = "lmstudio-community/Qwen3.5-9B-MLX-4bit", .revision = "b455506b0f574c74616dbcd56879bde38fafcff3", .blob = "0435ae3f4b3c8b907f7359a2f8f7150d316f3435", .config = @embedFile("tests/fixtures/remote-prefill/qwen9.json"), .bytes = 3331, .accepted = false },
};

pub fn validate(c: Checkpoint) !void {
    try std.testing.expectEqual(c.bytes, c.config.len);
    var hash = std.crypto.hash.Sha1.init(.{});
    var buf: [64]u8 = undefined;
    hash.update(try std.fmt.bufPrint(&buf, "blob {d}\x00", .{c.config.len}));
    hash.update(c.config);
    try std.testing.expectEqualStrings(c.blob, &std.fmt.bytesToHex(hash.finalResult(), .lower));
    try std.testing.expectEqual(@as(usize, 40), c.revision.len);
}
