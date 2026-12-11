//! A checkpoint's model_index.json before any token family: MOSS-Image, a registered pipeline refused by name, or none.
const std = @import("std");
const api = @import("engine_api");
const registry = @import("core").pipeline_registry;
const refusals = @import("cuda_refusal.zig");

/// What the checkpoint's index asks for: MOSS-Image's host, or the sentence refusing a registered/unregistered class.
pub const Dispatch = struct { moss_image: bool = false, refusal: ?[]const u8 = null };

pub fn detect(a: std.mem.Allocator, io: std.Io, dir: []const u8) Dispatch {
    return switch (registry.detect(a, io, dir)) {
        .none => .{},
        .known => |p| if (registry.isMossImage(p)) .{ .moss_image = true } else .{
            .refusal = registry.notServed(a, p) catch "a registered Diffusers pipeline is not served by this build",
        },
        .unknown => |name| .{ .refusal = registry.unknownClass(a, name) catch "model_index.json names an unregistered pipeline" },
        .broken => |why| .{ .refusal = why },
    };
}

/// The selected CUDA product refusal first, then the index's own: null refused, else whether MOSS-Image should open.
pub fn admit(
    a: std.mem.Allocator,
    io: std.Io,
    o: api.Open,
    targets: refusals.Targets,
    capability: *const fn (std.mem.Allocator, ?u32, *[]const u8) anyerror!?u32,
    problem: *[]const u8,
) !?bool {
    const dispatch = detect(a, io, o.dir);
    if (try refusals.productStartup(a, io, o, dispatch.moss_image, targets, capability, problem)) return null;
    if (dispatch.refusal) |why| {
        problem.* = why;
        return null;
    }
    return dispatch.moss_image;
}
