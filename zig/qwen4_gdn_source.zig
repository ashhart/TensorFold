//! Prints the generated Qwen4 GDN CUDA unit that the build compiles, without its appended headers.
const std = @import("std");

pub fn main(init: std.process.Init) !void {
    const a = init.arena.allocator();
    const text = try @import("src/families/flashnext/hybrid_sources.zig").Gdn.cuda(a, @embedFile("kernels/cuda/flashnext_gdn.cu"));
    const controlled = try @import("src/families/qwen4/gdn_control_source.zig").cuda(a, text);
    try std.Io.File.stdout().writeStreamingAll(init.io, controlled);
}
