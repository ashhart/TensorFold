//! Serving startup's OOM score selection, with explicit I/O and an injectable file target.
const std = @import("std");
const sys = @import("sys");
const oom = sys.oom_score;

pub const Target = union(enum) { self, path: []const u8 };
pub const Startup = struct {
    io: std.Io,
    value: ?i16 = null,
    target: Target = .self,
};

pub fn fromProcess(io: std.Io) sys.environment.Error!Startup {
    return .{ .io = io, .value = try sys.environment.read(?i16, "TF_OOM_SCORE_ADJ", null) };
}

pub fn fromText(io: std.Io, raw: ?[]const u8, target: Target) sys.environment.Error!Startup {
    return .{
        .io = io,
        .value = try sys.environment.value(?i16, "TF_OOM_SCORE_ADJ", raw, null),
        .target = target,
    };
}

pub fn apply(startup: Startup, flag: ?i16) oom.Error!oom.Status {
    const value = flag orelse startup.value;
    const result = switch (startup.target) {
        .self => try oom.applySelf(startup.io, value),
        .path => |path| try oom.applyToPath(startup.io, path, value),
    };
    switch (result) {
        .disabled, .applied => {},
        else => std.debug.print("tensorfold: warning: OOM score adjustment {s}\n", .{@tagName(result)}),
    }
    return result;
}
