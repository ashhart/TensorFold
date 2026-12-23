//! Compile the TFQ3 grouped MoE and fused SwiGLU CUDA source, and each planted fault of it, for host threads.
const std = @import("std");

/// The contract's test step (generated source in a module importing `cuda`, `core`), or null without IEEE binary128.
pub fn step(
    b: *std.Build,
    host: std.Build.ResolvedTarget,
    cuda: *std.Build.Module,
    core: *std.Build.Module,
) ?*std.Build.Step {
    const name = "test-tfq3-grouped-contract-host";
    if (host.result.cpu.arch != .x86_64 and (host.result.cTypeBitSize(.longdouble) orelse 0) != 128) {
        // Apple silicon's long double is binary64, so the oracle's static_assert would stop every `zig build test`.
        const fail = b.addFail(name ++ " needs IEEE binary128: an x86_64 host or a 128-bit long double");
        b.step(name, "TFQ3 grouped CUDA bodies on host threads (needs IEEE binary128)").dependOn(&fail.step);
        return null;
    }
    const faults_mod = b.createModule(.{
        .root_source_file = b.path("zig/tests/cuda/tfq3_grouped_faults.zig"),
        .target = b.graph.host,
    });
    const gen_exe = b.addExecutable(.{
        .name = "tfq3-grouped-gen",
        .root_module = b.createModule(.{
            .root_source_file = b.path("zig/build/tfq3_grouped_gen.zig"),
            .target = b.graph.host,
            .optimize = .ReleaseFast,
            .imports = &.{.{ .name = "faults", .module = faults_mod }},
        }),
    });
    const gen_run = b.addRunArtifact(gen_exe);
    const generated = gen_run.addOutputFileArg("tfq3_grouped_cuda_host.cpp");
    for ([_][]const u8{
        "zig/kernels/cuda/common/fclamp.cuh",
        "zig/kernels/cuda/tfq3_common.cuh",
        "zig/kernels/cuda/tfq3_pdl.cuh",
        "zig/kernels/cuda/tfq3_mma.cuh",
        "zig/kernels/cuda/tfq3_moe_grouped.cuh",
        "zig/kernels/cuda/tfq3_dense_pdl.cuh",
    }) |src| gen_run.addFileArg(b.path(src));
    const root = b.createModule(.{
        .root_source_file = b.path("zig/tests/cuda/contract_tfq3_grouped_host.zig"),
        .target = host,
        .optimize = .safe,
        .link_libc = true,
        .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = core } },
    });
    root.addIncludePath(b.path("zig/tests/cuda"));
    root.addImport("shipped_tfq3", shippedSources(b));
    const flags: []const []const u8 = &.{
        "-std=c++20",
        "-fno-exceptions",
        "-fno-fast-math",
        "-ffp-contract=off",
        "-fno-strict-aliasing",
    };
    root.addCSourceFile(.{ .file = generated, .flags = flags });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = root }));
    const out = b.step(name, "TFQ3 grouped MoE and fused SwiGLU CUDA bodies' output bytes on host threads");
    out.dependOn(&run.step);
    return out;
}

/// The shipped tfq3 and tfq3_moe units with their headers, and the opt-in unit, copied beside a module embedding them.
fn shippedSources(b: *std.Build) *std.Build.Module {
    const files = b.addWriteFiles();
    const shipped = [_][]const u8{ "tfq3.cu", "tfq3_common.cuh", "tfq3_moe.cu", "tfq3_moe_mma.cuh", "tfq3_moe_prompt.cuh" };
    var text: std.ArrayList(u8) = .empty;
    text.appendSlice(b.allocator, "pub const shipped = [_][]const u8{\n") catch @panic("OOM");
    for (shipped) |name| {
        _ = files.addCopyFile(b.path(b.pathJoin(&.{ "zig/kernels/cuda", name })), name);
        text.appendSlice(b.allocator, b.fmt("    @embedFile(\"{s}\"),\n", .{name})) catch @panic("OOM");
    }
    _ = files.addCopyFile(b.path("zig/kernels/cuda/tfq3_grouped.cu"), "tfq3_grouped.cu");
    text.appendSlice(b.allocator, "};\npub const opt_in = @embedFile(\"tfq3_grouped.cu\");\n") catch @panic("OOM");
    return b.createModule(.{ .root_source_file = files.add("shipped.zig", text.items) });
}
