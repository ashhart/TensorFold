//! Compile-only root of `zig build compile-qwen4-ios`: the Qwen4 Metal engine's open, forward and close for iOS.
const std = @import("std");
const M = @import("metal");
const F = @import("qwen4").family;
const G = F.metal_gpu.Gpu(M);
const B = G.Storage;
const E = F.engine.Engine(G);

/// Zig 0.17's std.Io.Threaded does not compile for iOS and std.debug.print reaches it: debug output is dropped here.
pub const std_options_debug_io: std.Io = std.Io.failing;

const Loader = struct {
    pub fn load(_: @This(), a: std.mem.Allocator, b: *B, c: *const F.Config, p: *F.Problem) !G {
        return G.load(a, b, c, p, .hf);
    }
};

fn openForward(a: std.mem.Allocator, io: std.Io, dir: []const u8, b: *B, o: F.native_admission.Options, items: []const E.Segment) !void {
    var p: F.Problem = .{};
    const e = try E.open(a, io, dir, b, o, &p, Loader{});
    defer e.close() catch {};
    try e.forward(items, E.NoDraw{}, &p);
}

/// Keeps the engine's bodies in the object: never called.
export fn tfQwen4IosCompiled() usize {
    return @intFromPtr(&openForward);
}
