//! Explicit GGUF inspection and actionable refusal for GPU backends pending device qualification.
const std = @import("std");
const Allocator = std.mem.Allocator;

/// Inspects `dir` when it is a `.gguf` path and populates an honest, actionable refusal message.
pub fn refuseWith(comptime gguf_mod: type, a: Allocator, io: std.Io, backend_name: []const u8, dir: []const u8, problem: *[]const u8) !bool {
    if (!gguf_mod.admit.isGgufPath(dir)) return false;
    const info = gguf_mod.admit.inspectFile(a, a, io, dir, problem) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Refused => return true,
    };
    const hint = if (info.architecture.isStandardDense())
        "serve with --backend=cpu on the CPU build, or use a checkpoint directory on GPU"
    else
        "use a checkpoint directory on GPU until GPU GGUF weight-binding qualification completes";
    problem.* = try std.fmt.allocPrint(
        a,
        "GGUF checkpoint admitted ({s}, {d} layers, {d} quantized / {d} dense tensors), but native {s} GPU execution for single-file GGUF is pending device qualification; {s}",
        .{ info.gguf_architecture, info.layers, info.quantized_tensors, info.dense_tensors, backend_name, hint },
    );
    return true;
}
