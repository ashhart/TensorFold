//! Fail-closed GGUF v3 serving admission replacing the legacy blanket .gguf refusal.
const std = @import("std");
const gguf = @import("core").gguf;
const Allocator = std.mem.Allocator;

/// True when `path` ends with `.gguf` (case-insensitive).
pub const isGguf = gguf.admit.isGgufPath;

/// Inspects `path` as a GGUF v3 checkpoint; returns true when admitted or false with `problem` set.
pub fn admitPath(a: Allocator, io: std.Io, path: []const u8, problem: *[]const u8) !bool {
    _ = gguf.admit.inspectFile(a, a, io, path, problem) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Refused => return false,
    };
    problem.* = "";
    return true;
}

/// Returns the canonical TensorFold model_type for an admitted GGUF file, or null with `problem` set.
pub fn modelType(a: Allocator, io: std.Io, path: []const u8, problem: *[]const u8) !?[]const u8 {
    const info = gguf.admit.inspectFile(a, a, io, path, problem) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Refused => return null,
    };
    return info.model_type;
}
