//! Compile the actual old A8 MMA and direct-slot CUDA bodies under owned CPU collectives.
const std = @import("std");
const edit = @import("../src/families/flashnext/geometry_source.zig");
pub fn steps(b: *std.Build, parent: *std.Build.Step, family: *std.Build.Step) void {
    if (b.graph.host.result.os.tag != .linux) return;
    const m = b.createModule(.{ .root_source_file = b.path("zig/qwen4_moe_decode_host.zig"), .target = b.graph.host, .optimize = .ReleaseSafe, .link_libc = true });
    wire(b, m);
    const filter = b.option([]const u8, "qwen4-moe-decode-filter", "One expert decode host regression");
    const step = b.step("test-qwen4-moe-decode-host", "Actual A8 MMA versus direct-slot DP4A at Ultra expert geometry");
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = if (filter) |f| &.{f} else &.{} })).step);
    parent.dependOn(step);
    family.dependOn(step);
}
pub fn wire(b: *std.Build, module: *std.Build.Module) void {
    if (b.graph.host.result.os.tag != .linux) return;
    const text = generate(b.allocator) catch @panic("Qwen4 expert source boundary changed");
    module.addIncludePath(b.path("zig/tests/qwen4"));
    module.addCSourceFile(.{ .file = b.addWriteFiles().add("moe_decode_host.cpp", text), .flags = &.{ "-std=c++17", "-fno-exceptions", "-fno-fast-math", "-ffp-contract=off", "-fno-strict-aliasing" } });
}
pub fn generate(a: std.mem.Allocator) ![]const u8 {
    const common = @embedFile("../kernels/cuda/tfq6_common.cuh");
    const moe = @embedFile("../kernels/cuda/tfq6_moe.cuh");
    const old = @embedFile("../kernels/cuda/tfq6.cu");
    const new = @embedFile("../kernels/cuda/qwen4_moe_decode.cu");
    var out: std.Io.Writer.Allocating = .init(a);
    try out.writer.writeAll("#include \"moe_decode_support.h\"\n");
    var lines = std.mem.splitScalar(u8, common, '\n');
    while (lines.next()) |line| if (!std.mem.startsWith(u8, line, "#include") and !std.mem.startsWith(u8, line, "#pragma once")) {
        try out.writer.writeAll(line);
        try out.writer.writeByte('\n');
    };
    const mma = try edit.function(common, "__device__ __forceinline__ void tfq6_mma_s8(");
    var text = try std.mem.replaceOwned(u8, a, out.written(), mma, "inline void tfq6_mma_s8(int32_t (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) { host_mma(d,a,b); }");
    out.clearRetainingCapacity();
    try out.writer.writeAll(text);
    const start = std.mem.indexOf(u8, moe, "struct Tfq6MoeA8Sm {").?;
    const end = std.mem.indexOfPos(u8, moe, start, "\n};").? + 3;
    try out.writer.writeAll(moe[start..end]);
    try out.writer.writeAll("\ntemplate <bool IS_INPUT_ROW>\n");
    try out.writer.writeAll(try edit.function(moe, "__device__ __forceinline__ void tfq6m_proj_a8_mma("));
    inline for (.{ "tf_tfq6_moe_gu_swiglu_a8_batched", "tf_tfq6_moe_down_a8_batched" }) |name| {
        try out.writer.writeByte('\n');
        try out.writer.writeAll(try edit.function(old, "extern \"C\" __global__ __launch_bounds__(256, 2) void " ++ name ++ "("));
    }
    try out.writer.writeAll(try std.mem.replaceOwned(u8, a, new, "#include \"tfq6_common.cuh\"", ""));
    const route = @embedFile("../kernels/cuda/qwen4_moe_route.cuh");
    const mix = try edit.function(route, "__device__ __forceinline__ void mix_row(");
    try out.writer.writeAll("\nconstexpr unsigned q4_top = 8;\ninline float expert_float(__nv_bfloat16 x) { return __bfloat162float(x); }\ninline float expert_float(float x) { return x; }\ntemplate<int fault, typename ExpertValue>\n");
    try out.writer.writeAll(mix);
    try out.writer.writeAll("\nnamespace bad_combine { template<int fault, typename ExpertValue>\n");
    try out.writer.writeAll(try std.mem.replaceOwned(u8, a, mix, "for (unsigned j = 0; j < q4_top; ++j)", "for (int j = q4_top - 1; j >= 0; --j)"));
    try out.writer.writeAll("\n}\n");
    try out.writer.writeAll(@embedFile("../tests/qwen4/moe_decode_cases.h"));
    text = try std.mem.replaceOwned(u8, a, out.written(), "__shared__ alignas(16)", "alignas(16) static");
    return text;
}
