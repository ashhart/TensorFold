//! Compile qwen4_dflash2.cu's kernels on CPU: no barriers or shared memory, so each block's threads run in turn.
const std = @import("std");
pub fn wire(b: *std.Build, module: *std.Build.Module) void {
    const text = generate(b.allocator) catch @panic("qwen4_dflash2.cu's kernel signatures changed");
    module.addCSourceFile(.{ .file = b.addWriteFiles().add("qwen4_dflash2_cuda_host.cpp", text), .flags = &.{ "-std=c++17", "-fno-exceptions", "-fno-fast-math", "-ffp-contract=off" } });
}
const prelude =
    \\#include <stdint.h>
    \\#include <stddef.h>
    \\#include <string.h>
    \\#include <math.h>
    \\namespace {
    \\struct Dim { unsigned x = 0, y = 0; };
    \\Dim blockIdx, threadIdx, blockDim;
    \\inline float __uint_as_float(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
    \\inline uint32_t __float_as_uint(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
    \\
;
const runners =
    \\template <class F> void grid(unsigned gx, unsigned gy, unsigned threads, F f) {
    \\  blockDim.x = threads;
    \\  for (unsigned y = 0; y < gy; ++y) for (unsigned x = 0; x < gx; ++x) for (unsigned t = 0; t < threads; ++t) {
    \\    blockIdx.x = x; blockIdx.y = y; threadIdx.x = t; f();
    \\  }
    \\}
    \\}  // namespace
    \\extern "C" void tf_q4d2_cpu_conv(const uint16_t* x, const uint16_t* dyn, const uint16_t* base, const uint16_t* res, uint32_t rows, uint32_t width, uint32_t group, uint32_t block, uint32_t branch, uint16_t* y) {
    \\  const Q4d2Conv a{rows, width, group, block, branch, res != nullptr};
    \\  grid((width + 255) / 256, rows, 256, [&] { tf_q4d2_conv(x, dyn, base, res, a, y); });
    \\}
    \\extern "C" void tf_q4d2_cpu_rope(const uint16_t* x, const int32_t* pos, const float* inv, uint32_t rows, uint32_t heads, uint32_t dim, uint16_t* y) {
    \\  const Q4d2Rope a{rows, heads, dim};
    \\  grid(rows, heads, 64, [&] { tf_q4d2_rope(x, pos, inv, a, y); });
    \\}
    \\extern "C" void tf_q4d2_cpu_heads(const uint16_t* src, uint32_t n, uint32_t heads, uint32_t dim, uint32_t cap, uint64_t begin, uint16_t* dst) {
    \\  const Q4d2Heads a{n, heads, dim, cap, begin};
    \\  grid(n, heads, 128, [&] { tf_q4d2_heads(src, a, dst); });
    \\}
    \\
;
pub fn generate(a: std.mem.Allocator) ![]const u8 {
    var text: []const u8 = @embedFile("../kernels/cuda/qwen4_dflash2.cu");
    const replacements = [_][2][]const u8{
        .{ "#define Q4D2 __device__ __forceinline__", "#define Q4D2 inline" }, .{ "extern \"C\" __global__ void ", "void " },
        .{ "__restrict__ ", "" },                                              .{ "#include <stdint.h>\n", "" },
    };
    for (replacements) |r| {
        if (std.mem.indexOf(u8, text, r[0]) == null) return error.KernelSource;
        text = try std.mem.replaceOwned(u8, a, text, r[0], r[1]);
    }
    for ([_][]const u8{ "__syncthreads", "__shared__", "__shfl" }) |cross| if (std.mem.indexOf(u8, text, cross) != null) return error.KernelCrossThread;
    return std.mem.concat(a, u8, &.{ prelude, text, runners });
}
