//! GLM-5.4's looped MLA kernel source run on the host: its warps as coroutines, its IEEE helpers as written.
const std = @import("std");

const source = @embedFile("../kernels/cuda/glm_loop_mla.cu");
const math = @embedFile("../kernels/cuda/common/glue_math.cuh");

/// test-glm-loop-cuda-mla-host: the kernel source against the lane model, alone and batched, chunk and decode.
pub fn step(b: *std.Build, glm: *std.Build.Module, all: *std.Build.Step) void {
    const text = generate(b.allocator) catch |err| std.debug.panic("glm_loop_mla source boundaries changed: {s}", .{@errorName(err)});
    const m = b.createModule(.{ .root_source_file = b.path("zig/tests/cuda/glm_loop_mla_source_test.zig"), .target = b.graph.host, .optimize = .ReleaseSafe, .link_libc = true });
    m.addImport("glm_cuda", glm);
    m.addIncludePath(b.path("zig/tests/qwen4"));
    m.addCSourceFile(.{ .file = b.addWriteFiles().add("glm_loop_mla_host.cpp", text), .flags = &.{ "-std=c++20", "-O2", "-fno-exceptions", "-fno-fast-math", "-ffp-contract=off", "-fno-strict-aliasing" } });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = m }));
    b.step("test-glm-loop-cuda-mla-host", "GLM-5.4 looped MLA kernel source on the host: lane model bytes, batch, chunk and planted controls").dependOn(&run.step);
    all.dependOn(&run.step);
}

/// `text` with each `from` replaced, each found exactly `count` times.
fn edits(a: std.mem.Allocator, text: []const u8, list: []const struct { []const u8, []const u8, usize }) ![]const u8 {
    var out = text;
    for (list) |e| {
        if (std.mem.count(u8, out, e[0]) != e[2]) return error.SourceChanged;
        out = try std.mem.replaceOwned(u8, a, out, e[0], e[1]);
    }
    return out;
}

pub fn generate(a: std.mem.Allocator) ![]const u8 {
    const open = "namespace glm_loop {";
    const close = "}  // namespace glm_loop";
    const first = std.mem.indexOf(u8, source, open) orelse return error.SourceChanged;
    const last = std.mem.indexOf(u8, source, close) orelse return error.SourceChanged;
    const body = try edits(a, source[first .. last + close.len], &.{
        .{ "template <int CONTROL>\n__device__ __forceinline__ void attend(", "template <int CONTROL>\nTask attend(", 1 },
        .{ "return;", "co_return;", 2 },
        .{ "tf_common::warp_sum(p)", "(co_await simd_sum(p))", 1 },
        .{ "__device__ __forceinline__ ", "inline ", 5 },
        .{ "threadIdx.x", "unsigned(cpu_lane)", 4 },
        .{ "blockIdx.", "cpu_block.", 6 },
        .{ "blockDim.x", "cpu_dim", 2 },
    });
    const helpers = try edits(a, math, &.{
        .{ "#pragma once", "", 1 },
        .{ "#include <cuda_bf16.h>", "", 1 },
        .{ "#include <stdint.h>", "", 1 },
        .{ "#include \"common/reduce.cuh\"", "", 1 },
        .{ "using tf_common::warp_sum;", "", 1 },
        .{ "__device__ __forceinline__ ", "inline ", std.mem.count(u8, math, "__device__ __forceinline__ ") },
    });
    var out: std.Io.Writer.Allocating = .init(a);
    try out.writer.print("#include \"hc_native_support.h\"\nnamespace pc {{\nstatic uint3 cpu_block;\nstatic unsigned cpu_dim;\n" ++
        "inline float __uint_as_float(unsigned x) {{ float f; std::memcpy(&f, &x, 4); return f; }}\n{s}\n{s}\n", .{ helpers, body });
    try out.writer.writeAll(tail);
    return out.toOwnedSlice();
}

const tail =
    \\template <int C>
    \\static void attend_all(const float* q, const float* qr, const glm_loop::Row* rows, const unsigned* keys,
    \\                       const unsigned* nkeys, const unsigned short* full, const unsigned short* ring, float* partial,
    \\                       unsigned n, unsigned heads, unsigned max_ctx, unsigned ring_cap, unsigned window, unsigned topk,
    \\                       float scale, int dual) {
    \\  const unsigned ys = dual ? glm_loop::SPLITS : glm_loop::A_SPLITS;
    \\  const unsigned xs = (heads + glm_loop::HEADS_PER_BLOCK - 1u) / glm_loop::HEADS_PER_BLOCK;
    \\  cpu_dim = 128u;
    \\  for (unsigned z = 0u; z < n; ++z)
    \\    for (unsigned y = 0u; y < ys; ++y)
    \\      for (unsigned x = 0u; x < xs; ++x) {
    \\        cpu_block = {x, y, z};
    \\        Task tasks[128];
    \\        for (int t = 0; t < 128; ++t) {
    \\          cpu_lane = t;
    \\          tasks[t] = glm_loop::attend<C>(q, qr, rows, keys, nkeys, full, ring, partial, heads, max_ctx, ring_cap,
    \\                                         window, topk, scale);
    \\        }
    \\        run_tasks(tasks, 128);
    \\      }
    \\}
    \\}  // namespace pc
    \\extern "C" void tf_glm_loop_host_attend(int control, const float* q, const float* qr, const void* rows,
    \\                                        const unsigned* keys, const unsigned* nkeys, const unsigned short* full,
    \\                                        const unsigned short* ring, float* partial, unsigned n, unsigned heads,
    \\                                        unsigned max_ctx, unsigned ring_cap, unsigned window, unsigned topk,
    \\                                        float scale, int dual) {
    \\  const auto* r = static_cast<const pc::glm_loop::Row*>(rows);
    \\  if (control == 0) pc::attend_all<0>(q, qr, r, keys, nkeys, full, ring, partial, n, heads, max_ctx, ring_cap, window, topk, scale, dual);
    \\  else if (control == 1) pc::attend_all<1>(q, qr, r, keys, nkeys, full, ring, partial, n, heads, max_ctx, ring_cap, window, topk, scale, dual);
    \\  else if (control == 2) pc::attend_all<2>(q, qr, r, keys, nkeys, full, ring, partial, n, heads, max_ctx, ring_cap, window, topk, scale, dual);
    \\  else std::abort();
    \\}
    \\extern "C" void tf_glm_loop_host_merge(const float* partial, float* out, unsigned n, unsigned heads, int dual) {
    \\  pc::cpu_dim = 256u;
    \\  for (unsigned y = 0u; y < n; ++y)
    \\    for (unsigned x = 0u; x < heads; ++x) {
    \\      pc::cpu_block = {x, y, 0u};
    \\      for (cpu_lane = 0; cpu_lane < 256; ++cpu_lane) pc::glm_loop::merge(partial, out, heads, dual);
    \\    }
    \\}
    \\extern "C" void tf_glm_loop_host_ring_put(const unsigned short* src, const void* rows, unsigned short* ring, unsigned n,
    \\                                          unsigned ring_cap) {
    \\  pc::cpu_dim = 64u;
    \\  for (unsigned x = 0u; x < n; ++x) {
    \\    pc::cpu_block = {x, 0u, 0u};
    \\    for (cpu_lane = 0; cpu_lane < 64; ++cpu_lane)
    \\      pc::glm_loop::ring_put(src, static_cast<const pc::glm_loop::Row*>(rows), ring, ring_cap);
    \\  }
    \\}
    \\extern "C" float tf_glm_loop_host_exp(float x) { return pc::tf_glue::tf_exp(x); }
    \\
;
