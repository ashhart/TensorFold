//! The adapter directory's two checked files, with the tensor map held open for the forward slice.
const std = @import("std");
const Io = std.Io;
const config = @import("looped_config.zig");
const adapter = @import("looped_adapter.zig");
const shard = @import("weights/shard.zig");

/// The published adapter's file names inside its directory.
pub const sidecar_name = "v3.1/ckpt_200.json";
pub const tensors_name = "v3.1/ckpt_200.safetensors";
/// The sidecar is a small JSON object; a larger file is refused, not truncated.
pub const sidecar_limit = 64 << 10;

pub const Error = error{ MissingSidecar, MissingTensors, BadSidecarJson };

pub const Opened = struct {
    adapter: config.Adapter,
    /// The checked tensor map, held for the forward slice until close.
    tensors: shard.Shard,
    io: Io,

    pub fn close(o: *Opened) void {
        o.tensors.close(o.io);
        o.* = undefined;
    }
};

/// Open dir: every sidecar and tensor check in looped_config and looped_adapter runs before return.
pub fn open(gpa: std.mem.Allocator, io: Io, dir: []const u8) !Opened {
    const sidecar_path = try std.fs.path.join(gpa, &.{ dir, sidecar_name });
    defer gpa.free(sidecar_path);
    const bytes = Io.Dir.cwd().readFileAlloc(io, sidecar_path, gpa, .limited(sidecar_limit)) catch |err| switch (err) {
        error.FileNotFound => return error.MissingSidecar,
        else => return err,
    };
    defer gpa.free(bytes);
    var parsed = std.json.parseFromSlice(std.json.Value, gpa, bytes, .{}) catch return error.BadSidecarJson;
    defer parsed.deinit();
    const a = try config.parseAdapter(parsed.value);
    const tensors_path = try std.fs.path.join(gpa, &.{ dir, tensors_name });
    defer gpa.free(tensors_path);
    var tensors = shard.Shard.open(gpa, io, tensors_path) catch |err| switch (err) {
        error.FileNotFound => return error.MissingTensors,
        else => return err,
    };
    errdefer tensors.close(io);
    try adapter.check(a, .{}, &tensors.names);
    return .{ .adapter = a, .tensors = tensors, .io = io };
}
