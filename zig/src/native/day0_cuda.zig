//! Passive adapter for optional Day-0 CUDA backend; delegates to `tf_myelin_day0_cuda` only when `-Dmyelin=true`.
const std = @import("std");
const myelin_opts = @import("myelin_build_options");
const api = @import("engine_api");
const family_memory = @import("cuda_family_memory.zig");
const Allocator = std.mem.Allocator;

pub fn open(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    if (comptime myelin_opts.enabled) {
        return @import("tf_myelin_day0_cuda").open(a, gpa, io, o, problem, family_memory.read);
    }
    problem.* = "optional extension is not compiled in this build (rebuild with -Dmyelin=true)";
    return null;
}

pub fn tryOpenFallback(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    if (comptime myelin_opts.enabled) {
        return @import("tf_myelin_day0_cuda").tryOpenFallback(a, gpa, io, o, problem, family_memory.read);
    }
    _ = .{ a, gpa, io, o, problem };
    return null;
}

test {
    if (comptime myelin_opts.enabled) {
        _ = @import("tf_myelin_day0_cuda");
        _ = @import("tf_myelin_cuda");
    }
}
