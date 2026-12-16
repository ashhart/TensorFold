//! Execute the unchanged CUDA row router as a scalar host body beside the new integer template body.
const std = @import("std");
pub fn wire(b: *std.Build, m: *std.Build.Module) void {
    var text: []const u8 = @embedFile("../kernels/cuda/qwen4_moe_route.cuh");
    for ([_][2][]const u8{ .{ "#include <cuda_bf16.h>", "" }, .{ "#include <math_constants.h>", "" }, .{ "#pragma once", "" } }) |r| text = std.mem.replaceOwned(u8, b.allocator, text, r[0], r[1]) catch @panic("Qwen4 row source");
    const prefix = "#include \"hc_native_support.h\"\n#define __device__\n#define __global__\n#define __forceinline__ inline\n#define __launch_bounds__(x)\n#define CUDART_INF_F INFINITY\n#define __float2bfloat16 __float2bfloat16_rn\nstatic uint3 blockIdx,blockDim,threadIdx;\n";
    const suffix = "\nextern \"C\" void qwen4_exlr8_route_host(const unsigned short* logits,int* picks,unsigned short* weights,unsigned rows) { for(unsigned r=0;r<rows;++r) { blockIdx={r,0,0};q4_route_ranked(reinterpret_cast<const bfloat*>(logits),picks,reinterpret_cast<bfloat*>(weights));} }\n";
    m.addIncludePath(b.path("zig/tests/qwen4"));
    const output = std.mem.concat(b.allocator, u8, &.{ prefix, text, suffix }) catch @panic("Qwen4 row source");
    m.addCSourceFile(.{ .file = b.addWriteFiles().add("qwen4_exlr8_route_host.cpp", output), .flags = &.{ "-std=c++20", "-fno-exceptions", "-fno-fast-math", "-ffp-contract=off", "-fno-strict-aliasing" } });
}
