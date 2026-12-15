//! The Qwen4 NVFP4 mma unit's layout helpers, mma4::chunk and tf_ck_pack4's packers from their own sources, on the CPU.
const std = @import("std");
const edit = @import("../src/families/flashnext/geometry_source.zig");

pub fn wire(b: *std.Build, m: *std.Build.Module) void {
    const text = generate(b.allocator) catch @panic("Qwen4 NVFP4 mma layout, mma4.cuh or the FP4 packers changed their source boundary");
    m.addCSourceFile(.{ .file = b.addWriteFiles().add("qwen4_nvfp4_mma_host.cpp", text), .flags = &.{ "-std=c++20", "-fno-exceptions", "-fno-fast-math", "-ffp-contract=off", "-fno-strict-aliasing" } });
}

/// The unit's layout helpers: from the stage slot to the scale tiles, before its bf16 epilogue helpers.
fn helpers(source: []const u8) ![]const u8 {
    const start = std.mem.indexOf(u8, source, "// Row r's 16-byte chunk c in a stage") orelse return error.Qwen4Nvfp4MmaSource;
    const end = std.mem.indexOf(u8, source, "__device__ __forceinline__ float bf(") orelse return error.Qwen4Nvfp4MmaSource;
    if (end <= start) return error.Qwen4Nvfp4MmaSource;
    return source[start..end];
}

pub fn generate(a: std.mem.Allocator) ![]const u8 {
    var mma4: []const u8 = @embedFile("../kernels/cuda/mma4.cuh");
    mma4 = try edit.once(a, mma4, "#pragma once", "");
    mma4 = try edit.once(a, mma4, "#include <stdint.h>", "");
    const ck = @embedFile("../kernels/cuda/ck_experts.cu");
    return std.mem.concat(a, u8, &.{
        \\#include <stddef.h>
        \\#include <stdint.h>
        \\#define __device__
        \\#define __forceinline__ inline
        \\#define __restrict__ __restrict
        \\static void __trap() { __builtin_trap(); }
        \\
        ,
        mma4,
        \\
        \\namespace q4mma_host {
        \\struct Dim { int x, y, z; };
        \\static Dim blockIdx, threadIdx, blockDim;
        \\static void
        ,
        try edit.function(ck, "tf_ck_pack4("),
        "\nstatic void\n",
        try edit.function(ck, "tf_ck_pack4_scales("),
        "\nnamespace tf_nvfp4_mma {\n",
        try helpers(@embedFile("../kernels/cuda/nvfp4_experts_mma.cu")),
        \\}
        \\}
        \\using namespace q4mma_host;
        \\extern "C" int q4mma_chunk(int mode, int r, int c) { return mode ? mma4::chunk<mma4::A8>(r, c) : mma4::chunk<mma4::A4>(r, c); }
        \\extern "C" int q4mma_slot(int r, int c) { return tf_nvfp4_mma::slot(r, c); }
        \\extern "C" int q4mma_ld_row(int lane) { return tf_nvfp4_mma::ld_row(lane); }
        \\extern "C" int q4mma_ld_chunk(int lane) { return tf_nvfp4_mma::ld_chunk(lane); }
        \\extern "C" size_t q4mma_tile_of(int m, int experts, int e, int n, int n0, int kg) { return tf_nvfp4_mma::tile_of(m, experts, e, n, n0, kg); }
        \\extern "C" size_t q4mma_word_at(size_t tile, int n0, int lane, int j, int kg) { return tf_nvfp4_mma::word_at(tile, n0, lane, j, kg); }
        \\extern "C" size_t q4mma_scale_at(size_t tile, int n0, int g, int j, int kg) { return tf_nvfp4_mma::scale_at(tile, n0, g, j, kg); }
        \\extern "C" void q4mma_pack(const uint8_t* src, int n, int ks, int k0, int k, int count, uint32_t* dst) {
        \\    blockDim = {256, 1, 1};
        \\    for (int z = 0; z < count; ++z) for (int y = 0; y < k / 64; ++y) for (int x = 0; x < n / 64; ++x) for (int t = 0; t < 256; ++t) {
        \\        blockIdx = {x, y, z};
        \\        threadIdx = {t, 0, 0};
        \\        tf_ck_pack4(src, n, ks, k0, k, dst);
        \\    }
        \\}
        \\extern "C" void q4mma_pack_scales(const uint8_t* src, int n, int ks, int k0, int k, uint8_t* dst, long long total) {
        \\    blockDim = {256, 1, 1};
        \\    for (long long x = 0; x < (total + 255) / 256; ++x) for (int t = 0; t < 256; ++t) {
        \\        blockIdx = {static_cast<int>(x), 0, 0};
        \\        threadIdx = {t, 0, 0};
        \\        tf_ck_pack4_scales(src, n, ks, k0, k, dst, total);
        \\    }
        \\}
        \\
    });
}
