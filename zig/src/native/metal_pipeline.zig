//! Metal checkpoint pipeline dispatch: LTX-2.5 video host, registered pipeline refusals, or none.
const std = @import("std");
const registry = @import("tensorfold").pipeline_registry;

pub const HostKind = enum {
    none,
    ltx2,
};

/// Result of inspecting a checkpoint directory on Metal before opening a text family.
pub const Dispatch = struct {
    host: HostKind = .none,
    refusal: ?[]const u8 = null,
};

/// Detects LTX-2.5 checkpoints (with or without model_index.json) and refuses unserved pipelines.
pub fn detect(a: std.mem.Allocator, io: std.Io, dir: []const u8) Dispatch {
    return switch (registry.detect(a, io, dir)) {
        .none => .{},
        .known => |p| if (registry.isLtx2(p))
            .{ .host = .ltx2 }
        else
            .{ .refusal = registry.notServed(a, p) catch "a registered Diffusers pipeline is not served on Metal yet" },
        .unknown => |name| .{ .refusal = registry.unknownClass(a, name) catch "model_index.json names an unregistered pipeline" },
        .broken => |why| .{ .refusal = why },
    };
}
