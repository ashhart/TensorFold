//! Run kv_fp8.cuh's actual E4M3 cache-row quantizer on host rows: Qwen3.5's default scale and GLM's finite one.
const std = @import("std");
pub fn host(b: *std.Build, all: *std.Build.Step) void {
    const m = b.createModule(.{ .root_source_file = b.path("zig/tests/cuda/kv_fp8_host.zig"), .target = b.graph.host, .optimize = .ReleaseSafe, .link_libc = true, .link_libcpp = true });
    const source = @embedFile("../kernels/cuda/kv_fp8.cuh");
    const begin = std.mem.indexOf(u8, source, "namespace tf_kv_fp8 {").?;
    const text = b.fmt("{s}\n{s}\n{s}", .{ @embedFile("kv_fp8_prefix.cpp"), source[begin..], @embedFile("kv_fp8_tail.cpp") });
    m.addCSourceFile(.{ .file = b.addWriteFiles().add("kv_fp8_host.cpp", text), .flags = &.{ "-std=c++17", "-fno-fast-math", "-ffp-contract=off", "-fno-strict-aliasing" } });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = m }));
    b.step("test-kv-fp8-host", "Actual E4M3 cache-row quantizer: finite codes and scales for every row, old bytes where finite").dependOn(&run.step);
    all.dependOn(&run.step);
}
