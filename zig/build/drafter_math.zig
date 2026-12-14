//! Validate maintained drafter and rotary compilation inputs before building GPU assets.
const std = @import("std");
const policy = @import("../src/platform/drafter_math.zig");
pub fn cuda(b: *std.Build, name: []const u8, flags: []const []const u8) void {
    const file = std.fmt.allocPrint(b.allocator, "zig/kernels/cuda/{s}.cu", .{name}) catch @panic("OOM");
    const role = @import("../src/core/drafter_math_source.zig").source(b.allocator, b.graph.io, file, 0) catch |err| switch (err) {
        error.FileNotFound => blk: {
            if (!std.mem.eql(u8, name, "qwen4_gdn") and !std.mem.eql(u8, name, "qwen4_ple")) @panic("CUDA precision source unavailable");
            break :blk policy.relevant(name, "");
        },
        else => @panic("CUDA precision source unavailable"),
    };
    policy.options(if (role) "rope" else name, "", flags) catch @panic("Fast math is forbidden for drafter and RoPE CUDA units");
    policy.options(if (role) "rope" else name, "", &@import("cuda_kernels.zig").torch_flags) catch @panic("Fast math is forbidden for drafter and RoPE CUDA units");
}
pub fn metal(b: *std.Build, name: []const u8, flags: []const []const u8) void {
    const source = std.Io.Dir.cwd().readFileAlloc(b.graph.io, name, b.allocator, .limited(4 << 20)) catch @panic("Metal precision source unavailable");
    const closure = @import("../src/core/drafter_math_source.zig").source(b.allocator, b.graph.io, name, 0) catch @panic("Metal precision include unavailable");
    policy.options(if (closure) "rope" else name, source, flags) catch @panic("Fast math is forbidden for drafter and RoPE Metal units");
}
pub fn steps(b: *std.Build) void {
    const root = b.createModule(.{ .root_source_file = b.path("zig/drafter_math_host.zig"), .target = b.graph.host, .link_libc = true });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = root }));
    run.has_side_effects = true;
    const step = b.step("test-drafter-math-host", "Phase tables and CUDA/Metal fast-math build policy with planted controls");
    step.dependOn(&run.step);
    b.default_step.dependOn(step);
}
