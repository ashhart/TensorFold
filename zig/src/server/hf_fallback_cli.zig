//! Bridge-only serve flags leave native GPU ordinals and cache options intact.
const std = @import("std");
const cli = @import("cli.zig");

pub const Args = struct {
    enabled: bool = false,
    device: []const u8 = "auto",
    cache_dir: ?[]const u8 = null,
};

pub const flags = [_]cli.Flag{
    .{ .name = "--hf-fallback", .kind = .store_true, .native = true },
    .{ .name = "--hf-fallback-device", .choices = &.{ "auto", "cuda", "mps", "rocm", "cpu" }, .native = true },
    .{ .name = "--hf-fallback-cache-dir", .path = true, .native = true },
};

pub fn apply(a: std.mem.Allocator, args: *cli.Args, name: []const u8, value: []const u8, u: *cli.Usage) !bool {
    if (std.mem.eql(u8, name, "--hf-fallback")) {
        args.hf_fallback.enabled = true;
    } else if (std.mem.eql(u8, name, "--hf-fallback-device")) {
        args.hf_fallback.device = value;
    } else if (std.mem.eql(u8, name, "--hf-fallback-cache-dir")) {
        if (value.len == 0) return cli.fail(u, a, "argument --hf-fallback-cache-dir: directory must not be empty", .{});
        args.hf_fallback.cache_dir = value;
    } else return false;
    return true;
}
