//! Checkpoint model_index.json dispatch: image pipeline hosts, registered refusals by name, or none.
const std = @import("std");
const api = @import("engine_api");
const registry = @import("core").pipeline_registry;
const refusals = @import("cuda_refusal.zig");

pub const ImageHost = enum {
    none,
    moss_image,
    ideogram46,
    qwen_image21,
    ltx2,
};

/// What the checkpoint's index asks for: an image host, or the sentence refusing a registered/unregistered class.
pub const Dispatch = struct {
    image_host: ImageHost = .none,
    refusal: ?[]const u8 = null,
};

pub fn detect(a: std.mem.Allocator, io: std.Io, dir: []const u8) Dispatch {
    return switch (registry.detect(a, io, dir)) {
        .none => .{},
        .known => |p| if (registry.isMossImage(p))
            .{ .image_host = .moss_image }
        else if (registry.isIdeogram46(p))
            .{ .image_host = .ideogram46 }
        else if (registry.isQwenImage21(p))
            .{ .image_host = .qwen_image21 }
        else if (registry.isLtx2(p))
            .{ .image_host = .ltx2 }
        else
            .{
                .refusal = registry.notServed(a, p) catch "a registered Diffusers pipeline is not served by this build",
            },
        .unknown => |name| .{ .refusal = registry.unknownClass(a, name) catch "model_index.json names an unregistered pipeline" },
        .broken => |why| .{ .refusal = why },
    };
}

/// The selected CUDA product refusal first, then the index's own: null refused, else which image host should open.
pub fn admit(
    a: std.mem.Allocator,
    io: std.Io,
    o: api.Open,
    targets: refusals.Targets,
    capability: *const fn (std.mem.Allocator, ?u32, *[]const u8) anyerror!?u32,
    problem: *[]const u8,
) !?ImageHost {
    const dispatch = detect(a, io, o.dir);
    if (try refusals.productStartup(a, io, o, dispatch.image_host != .none, targets, capability, problem)) return null;
    if (dispatch.refusal) |why| {
        problem.* = why;
        return null;
    }
    return dispatch.image_host;
}
