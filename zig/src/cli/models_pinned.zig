//! Pinned snapshot publication checks for managed start and recommended runs.
const std = @import("std");
const hub = @import("hub.zig");
const Allocator = std.mem.Allocator;

pub fn spec(a: Allocator, repo: []const u8, revision: []const u8) ![]const u8 {
    return std.fmt.allocPrint(a, "{s}@{s}", .{ repo, revision });
}

/// The path is fixed by the catalog pin, independent of the cache's current default revision.
pub fn snapshot(a: Allocator, io: std.Io, root: []const u8, repo: []const u8, revision: []const u8) !struct { []const u8, bool } {
    const repo_dir = try std.fs.path.join(a, &.{ root, try hub.repoDirName(a, repo) });
    const dir = try std.fs.path.join(a, &.{ repo_dir, "snapshots", revision });
    return .{ dir, try published(a, io, dir) };
}

/// Whether `dir` is published under its exact pinned revision ref (falling back to refs/main for older caches).
pub fn published(a: Allocator, io: std.Io, dir: []const u8) !bool {
    const snapshots = std.fs.path.dirname(dir) orelse return false;
    const repo_dir = std.fs.path.dirname(snapshots) orelse return false;
    const revision = std.fs.path.basename(dir);
    const ref_path = try std.fs.path.join(a, &.{ repo_dir, "refs", revision });
    defer a.free(ref_path);
    var ref_buf: [128]u8 = undefined;
    const cwd = std.Io.Dir.cwd();
    const ref = cwd.readFile(io, ref_path, &ref_buf) catch |err| switch (err) {
        error.FileNotFound => old_cache: {
            const main_ref = try std.fs.path.join(a, &.{ repo_dir, "refs", "main" });
            defer a.free(main_ref);
            break :old_cache cwd.readFile(io, main_ref, &ref_buf) catch return false;
        },
        else => return false,
    };
    if (!std.mem.eql(u8, std.mem.trim(u8, ref, " \r\n"), revision)) return false;
    if (!hub.isDir(io, dir)) return false;
    const bytes = @import("checkpoint_config").optional(a, io, dir) orelse return false;
    defer a.free(bytes);
    var parsed = std.json.parseFromSlice(std.json.Value, a, bytes, .{}) catch return false;
    defer parsed.deinit();
    return parsed.value == .object;
}
