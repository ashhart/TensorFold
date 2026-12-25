//! Passive adapter for optional Day-0 Metal backend; delegates to `tf_myelin_day0_metal` only when `-Dmyelin=true`.
const std = @import("std");
const myelin_opts = @import("myelin_build_options");
const api = @import("engine_api");
const Allocator = std.mem.Allocator;

const Impl = if (myelin_opts.enabled) @import("tf_myelin_day0_metal").Impl(struct {
    pub const noBackendMessage = @import("no_backend.zig").message;
    pub const cache_fit = @import("cache_fit.zig");
    pub const Resident = @import("resident.zig").Resident;
}) else struct {};

pub fn openOrDay0(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8, existing: ?api.Opened) !?api.Opened {
    if (comptime myelin_opts.enabled) return Impl.openOrDay0(a, gpa, io, o, problem, existing);
    return existing;
}

pub fn tryOpenExplicit(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    if (comptime myelin_opts.enabled) return Impl.tryOpenExplicit(a, gpa, io, o, problem);
    problem.* = "optional extension is not compiled in this build (rebuild with -Dmyelin=true)";
    return null;
}

pub fn tryOpen(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    if (comptime myelin_opts.enabled) return Impl.tryOpen(a, gpa, io, o, problem);
    _ = .{ a, gpa, io, o, problem };
    return null;
}
