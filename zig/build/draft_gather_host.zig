//! Compile the actual scalar and vector CUDA gather bodies on owned host buffers.
const std = @import("std");
pub fn host(b: *std.Build, all: *std.Build.Step) void {
    const m = b.createModule(.{ .root_source_file = b.path("zig/tests/cuda/draft_gather_host.zig"), .target = b.graph.host, .optimize = .ReleaseSafe, .link_libc = true });
    const source = @embedFile("../kernels/cuda/qwen35_draft.cu");
    const begin = std.mem.indexOf(u8, source, "extern \"C\" __global__ void tf_q35d_gather_taps(").?;
    const end = std.mem.indexOfPos(u8, source, begin, "// y[t, c]").?;
    const text = b.fmt("{s}\n{s}\n{s}", .{ @embedFile("draft_gather_prefix.cpp"), source[begin..end], @embedFile("draft_gather_tail.cpp") });
    m.addCSourceFile(.{ .file = b.addWriteFiles().add("draft_gather_host.cpp", text), .flags = &.{ "-std=c++17", "-fno-strict-aliasing" } });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = m }));
    b.step("test-qwen35-draft-gather-host", "Actual scalar and vector tap gathers keep bytes at wraps, selected rows and tile tails").dependOn(&run.step);
    all.dependOn(&run.step);
}
