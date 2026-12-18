//! Qwen4's CUDA fn_qsa_scores and its paged twin from their own sources, each thread a coroutine on the CPU.
const std = @import("std");
const edit = @import("../src/families/flashnext/geometry_source.zig");
pub fn wire(b: *std.Build, module: *std.Build.Module) void {
    const text = generate(b.allocator) catch @panic("Qwen4 CUDA score or paged twin source changed; a stale CRLF checkout can read as changed");
    module.addIncludePath(b.path("zig/tests/qwen4"));
    module.addCSourceFile(.{ .file = b.addWriteFiles().add("qwen4_qsa_paged_host.cpp", text), .flags = &.{ "-std=c++20", "-fno-exceptions", "-fno-fast-math", "-ffp-contract=off", "-fno-strict-aliasing" } });
}

const head = "extern \"C\" __global__ void __launch_bounds__(256)";
/// The twin's one change: a pooled row's address through the page table instead of the contiguous row.
const paged_row = "POOLED + page_row(pg, b, pg.ptok / RATIO, DI)";
const plain_row = "POOLED + static_cast<long long>(b) * DI";

/// The body after the signature, whitespace dropped: what the twin must share with fn_qsa_scores.
fn body(a: std.mem.Allocator, kernel: []const u8) ![]const u8 {
    const start = std.mem.indexOf(u8, kernel, "flashnext_pdl::enter();") orelse return error.QsaScoresSource;
    var out: std.ArrayList(u8) = .empty;
    for (kernel[start..]) |ch| if (!std.ascii.isWhitespace(ch)) try out.append(a, ch);
    return out.items;
}

/// A kernel for the CPU instrument: blocks from globals, threads as lanes, warp sums and the barrier awaited.
fn cpu(a: std.mem.Allocator, kernel: []const u8) ![]const u8 {
    var text = kernel;
    for ([_][2][]const u8{
        .{ head, "static Task" },     .{ "flashnext_pdl::enter();", "" },                   .{ "__shared__ float", "static float" },
        .{ "blockIdx.x", "cpu_bx" },  .{ "blockIdx.y", "cpu_by" },                          .{ "threadIdx.x", "cpu_lane" },
        .{ "blockDim.x", "256" },     .{ "__syncthreads();", "co_await group_barrier();" }, .{ "warp_sum(part)", "(co_await simd_sum(part))" },
        .{ "return;", "co_return;" },
    }) |r| {
        if (std.mem.indexOf(u8, text, r[0]) == null) return error.QsaScoresSource;
        text = try std.mem.replaceOwned(u8, a, text, r[0], r[1]);
    }
    return text;
}

pub fn generate(a: std.mem.Allocator) ![]const u8 {
    const plain = try edit.function(@embedFile("../kernels/cuda/flashnext_attn.cu"), head ++ " fn_qsa_scores(");
    const paged = try edit.function(@embedFile("../kernels/cuda/qwen4_paged_attn.cu"), head ++ "\n    fn_qsa_scores_paged_exact(");
    // byte-replacement evidence from source: put the contiguous address back and the bodies are the same text
    if (!std.mem.eql(u8, try body(a, plain), try body(a, try edit.once(a, paged, paged_row, plain_row)))) return error.QsaPagedTwinDiverged;
    const pages = try std.mem.replaceOwned(u8, a, @embedFile("../kernels/cuda/flashnext_pages.cuh"), "__device__ __forceinline__ ", "inline ");
    return std.mem.concat(a, u8, &.{
        \\#include "hc_native_support.h"
        \\namespace qp {
        \\static int cpu_bx, cpu_by;
        \\inline float bf(bfloat v) { return float(v); }
        \\inline uint2 make_uint2(uint x, uint y) { return {x, y}; }
        \\
        ,
        pages,
        "\n",
        try cpu(a, plain),
        "\n",
        try cpu(a, paged),
        \\
        \\template <class F> static void grid(int gx, int gy, F kernel) {
        \\    static Task tasks[256];
        \\    for (int x = 0; x < gx; ++x) for (int y = 0; y < gy; ++y) {
        \\        cpu_bx = x; cpu_by = y;
        \\        for (int t = 0; t < 256; ++t) tasks[t] = kernel();
        \\        run_tasks(tasks, 256);
        \\    }
        \\}
        \\}
        \\extern "C" void tf_q4_cuda_qsa_scores_cpu(const uint16_t* iq, const uint16_t* pooled, const int32_t* pos0, float* sc, int nb, int hi, int ratio, int top, int gx, int gy) {
        \\    qp::grid(gx, gy, [&] { return qp::fn_qsa_scores(reinterpret_cast<const bfloat*>(iq), reinterpret_cast<const bfloat*>(pooled), pos0, sc, nb, hi, ratio, top); });
        \\}
        \\extern "C" void tf_q4_cuda_qsa_scores_paged_cpu(const uint16_t* iq, const uint16_t* pooled, const int32_t* pos0, float* sc, int nb, int hi, int ratio, int top, const int32_t* pt, long long ps, int ptok, int gx, int gy) {
        \\    const qp::Pg pg{pt, ps, ptok};
        \\    qp::grid(gx, gy, [&] { return qp::fn_qsa_scores_paged_exact(reinterpret_cast<const bfloat*>(iq), reinterpret_cast<const bfloat*>(pooled), pos0, sc, nb, hi, ratio, top, pg); });
        \\}
        \\
    });
}
