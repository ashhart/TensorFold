//! TF_FLASHNEXT_FUSED_SPLIT: wide split-K lane calls on the fused form, the cluster's bits; only CUDA has that form.
const std = @import("std");
const environment = @import("sys").environment;

const name = "TF_FLASHNEXT_FUSED_SPLIT";

/// The narrowest call, in output columns, that takes the fused form when the setting is on.
pub const min_columns: usize = 2048;

/// Explicit opt-in check for backends without fused split-K (Metal, HIP): unset or blank is off; malformed refused.
pub fn parse(raw: ?[]const u8) !bool {
    return environment.value(bool, name, raw, false);
}

pub fn on() !bool {
    return environment.read(bool, name, false);
}

/// CUDA default-on check: unset, blank or 1 enables fused split-K, 0 disables it, malformed text is refused.
pub fn parseCuda(raw: ?[]const u8) !bool {
    return environment.value(bool, name, raw, true);
}

pub fn cudaOn() !bool {
    return environment.read(bool, name, true);
}

/// The Flash Next CUDA lane's threshold: min_columns when on, 0 (never) when off.
pub fn columns(enabled: bool) usize {
    return if (enabled) min_columns else 0;
}

/// A backend with no fused split-K form stops the start on 1 rather than running its lane calls as before.
pub fn refuse(backend: []const u8, enabled: bool) !void {
    if (!enabled) return;
    if (!@import("builtin").is_test) std.log.err("{s}=1: Flash Next on {s} has no fused split-K form for its lane calls; unset it or set 0", .{ name, backend });
    return error.InvalidEnvironment;
}

test "parse reads explicit opt-in, parseCuda defaults on, and other text is refused" {
    for ([_]?[]const u8{ null, "", " ", "\t", " \t\r\n" }) |raw| {
        try std.testing.expect(!try parse(raw));
        try std.testing.expect(try parseCuda(raw));
    }
    try std.testing.expect(!try parse("0"));
    try std.testing.expect(!try parseCuda("0"));
    try std.testing.expect(try parse("1"));
    try std.testing.expect(try parseCuda("1"));
    for ([_][]const u8{ "2", "yes", "on", "true", "00", "1 " }) |raw| {
        try std.testing.expectError(error.InvalidEnvironment, parse(raw));
        try std.testing.expectError(error.InvalidEnvironment, parseCuda(raw));
    }
}

test "off leaves the lane's threshold at 0, so every lane call keeps main's kernel" {
    try std.testing.expectEqual(@as(usize, 0), columns(false));
    try std.testing.expectEqual(min_columns, columns(true));
    const set = "e.batch_k.native_lane.fuse_split_n = fuse_split_n;";
    try std.testing.expect(std.mem.indexOf(u8, @embedFile("cuda_prompt.zig"), set) != null);
    const cuda_read = "try @import(\"fused_split.zig\").cudaOn()";
    try std.testing.expect(std.mem.indexOf(u8, @embedFile("cuda_prompt.zig"), cuda_read) != null);
}

test "Metal and HIP stop the start on 1 and keep 0" {
    try std.testing.expectError(error.InvalidEnvironment, refuse("Metal", true));
    try refuse("HIP", false);
    // each backend's load asks before its first checkpoint or device work
    const metal = "try @import(\"fused_split.zig\").refuse(\"Metal\", try @import(\"fused_split.zig\").on());";
    const hip = "try @import(\"../fused_split.zig\").refuse(\"HIP\", try @import(\"../fused_split.zig\").on());";
    try std.testing.expect(std.mem.indexOf(u8, @embedFile("engine_load.zig"), metal) != null);
    try std.testing.expect(std.mem.indexOf(u8, @embedFile("hip/load.zig"), hip) != null);
}
