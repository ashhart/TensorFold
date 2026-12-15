//! The MLA chunk tiles' real CUDA text for the host simulator: r16, the 32-head form and its planted faults.
const std = @import("std");

/// One planted fault: `from` must occur exactly once in chunks_osplit's text, so the fault follows the source.
pub const Fault = struct { name: []const u8, from: []const u8, to: []const u8 };

pub const faults = [_]Fault{
    .{ .name = "q roped rows past the last head", .from = "live && hd < heads ?", .to = "live ?" },
    .{ .name = "q latent rows past the last head", .from = "const bool ok = h0 + hd < heads;", .to = "const bool ok = true;" },
    .{ .name = "causal mask drops the diagonal", .from = "sparse ? ki < n : ki <= limit;", .to = "sparse ? ki < n : ki < limit;" },
    .{ .name = "sparse list read one past its count", .from = "sparse ? ki < n : ki <= limit;", .to = "sparse ? ki <= n : ki <= limit;" },
    .{ .name = "a chunk starting at the diagonal is dead", .from = "sparse ? start < n : start <= limit;", .to = "sparse ? start < n : start < limit;" },
    .{ .name = "scores unscaled", .from = "sc[e] = ok ? __fmul_rn(acc[e], scale) : -INFINITY;", .to = "sc[e] = ok ? acc[e] : -INFINITY;" },
    .{ .name = "roped k halves swapped", .from = "glm_router::mma16816(acc, qr[s][0], kr[s]);", .to = "glm_router::mma16816(acc, qr[s][0], kr[s] + 2);" },
    .{ .name = "roped k columns at the wrong stride", .from = "row[(s * 32 + f * 8 + q * 2) / 2]", .to = "row[(s * 32 + f * 4 + q * 2) / 2]" },
    .{ .name = "roped q rows and columns transposed", .from = "g + (f & 1) * 8;", .to = "g + (f >> 1) * 8;" },
    .{ .name = "roped q second half at 8 columns", .from = "half * 16 +", .to = "half * 8 +" },
    .{ .name = "roped steps skipped", .from = "      for (int s = 0; s < 2; ++s) {\n        glm_router", .to = "      for (int s = 2; s < 2; ++s) {\n        glm_router" },
    .{ .name = "output slices merged into the wrong warp", .from = "po[base * LW + warp * 64 + j * 8", .to = "po[base * LW + (warp ^ 1) * 64 + j * 8" },
    .{ .name = "value columns of the wrong tile", .from = "((warp * 64 + j * 8) >> 3)", .to = "((warp * 64 + (j ^ 2) * 8) >> 3)" },
    .{ .name = "rescale by the other half's alpha", .from = "alpha[i][e / 2]);", .to = "alpha[i][e % 2]);" },
    .{ .name = "row sum unfused", .from = "__fmaf_rn(l[i][hf], alpha[i][hf], stat[HB + i * 16 + hf * 8 + g])", .to = "__fadd_rn(__fmul_rn(l[i][hf], alpha[i][hf]), stat[HB + i * 16 + hf * 8 + g])" },
    .{ .name = "tile max misses the odd key groups", .from = "v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));", .to = "v = fmaxf(v, v);" },
    .{ .name = "row sum quad order swapped", .from = "v = v + __shfl_xor_sync(0xffffffffu, v, 2);\n      v = v + __shfl_xor_sync(0xffffffffu, v, 1);", .to = "v = v + __shfl_xor_sync(0xffffffffu, v, 1);\n      v = v + __shfl_xor_sync(0xffffffffu, v, 2);" },
    .{ .name = "head tiles 16 apart", .from = "h0 = (int64_t)blockIdx.y * HB", .to = "h0 = (int64_t)blockIdx.y * 16" },
    .{ .name = "page rows at the latent's width", .from = "- start * KW)", .to = "- start * LW)" },
    .{ .name = "a tile staged into the other buffer", .from = "kvs + (tile & 1) * KT * LW;\n    const int64_t first", .to = "kvs + ((tile + 1) & 1) * KT * LW;\n    const int64_t first" },
    .{ .name = "maximum written as the row sum", .from = "pm[base] = m[i][e / 2];", .to = "pm[base] = l[i][e / 2];" },
};

const shared_decl = "extern __shared__ __align__(16) unsigned char smem[];";
const shared_host = "unsigned char* smem = sim::shared;";

fn once(a: std.mem.Allocator, text: []const u8, from: []const u8, to: []const u8) ![]u8 {
    if (std.mem.count(u8, text, from) != 1) return error.MlaSourceChanged;
    return std.mem.replaceOwned(u8, a, text, from, to);
}

/// `text` from the line holding `head` to the closing brace of the body that follows it.
fn function(text: []const u8, head: []const u8) ![]const u8 {
    if (std.mem.count(u8, text, head) != 1) return error.MlaSourceChanged;
    const at = std.mem.indexOf(u8, text, head).?;
    const start = if (std.mem.lastIndexOfScalar(u8, text[0..at], '\n')) |i| i + 1 else 0;
    var depth: usize = 0;
    var i = std.mem.indexOfScalarPos(u8, text, at, '{') orelse return error.MlaSourceChanged;
    while (i < text.len) : (i += 1) {
        if (text[i] == '{') depth += 1;
        if (text[i] == '}') {
            depth -= 1;
            if (depth == 0) return text[start .. i + 1];
        }
    }
    return error.MlaSourceChanged;
}

/// The simulator's translation unit text: mla.cuh's glm_attn, mla_osplit.cuh, mla.cu's two chunk kernels, faults.
pub fn generate(a: std.mem.Allocator, mla_cuh: []const u8, osplit_cuh: []const u8, mla_cu: []const u8) ![]const u8 {
    const end = "}  // namespace glm_attn\n";
    const cut = (std.mem.indexOf(u8, mla_cuh, end) orelse return error.MlaSourceChanged) + end.len;
    var base = try once(a, mla_cuh[0..cut], "#pragma once\n", "");
    for ([_][]const u8{ "#include <cuda_fp8.h>\n", "#include \"common/reduce.cuh\"\n", "#include \"glm_router_mma.cuh\"\n" }) |inc| base = try once(a, base, inc, "");
    base = try once(a, base, shared_decl, shared_host);
    var split = try once(a, osplit_cuh, "#pragma once\n", "");
    split = try once(a, split, "#include \"common/mla.cuh\"\n", "");
    split = try once(a, split, shared_decl, shared_host);
    const body = try function(split, "__device__ void chunks_osplit(");
    var out: std.Io.Writer.Allocating = .init(a);
    const w = &out.writer;
    try w.print("{s}\n{s}\n", .{ base, split });
    for ([_][]const u8{ "tf_mla_chunks_r16(", "tf_mla_chunks_osplit_r32(" }) |k| {
        const head = try std.mem.concat(a, u8, &.{ "extern \"C\" __global__ void __launch_bounds__(256)\n    ", k });
        try w.print("{s}\n", .{try function(mla_cu, head)});
    }
    for (faults, 0..) |f, i| try w.print("namespace glm_attn {{\nnamespace fault_{d} {{\n{s}\n}}\n}}\n", .{ i, try once(a, body, f.from, f.to) });
    try w.writeAll("inline void tf_mla_fault(int k, const __nv_bfloat16* qa, const __nv_bfloat16* lc, const int* pos, const int* tok, const int* cnt, float* po, float* pm, float* pl, int64_t rows, int64_t heads, int64_t w, float scale, int sparse, const int* pt, int64_t pstep) {\n  switch (k) {\n");
    for (0..faults.len) |i| try w.print("    case {d}: glm_attn::fault_{d}::chunks_osplit(qa, lc, pos, tok, cnt, po, pm, pl, rows, heads, w, scale, sparse, pt, pstep); break;\n", .{ i, i });
    try w.print("    default: std::abort();\n  }}\n}}\nconstexpr int tf_mla_faults = {d};\n", .{faults.len});
    return out.toOwnedSlice();
}

test "d512 osplit source: the generator follows the real kernels and refuses a moved boundary" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const mla_cuh = @embedFile("../../kernels/cuda/common/mla.cuh");
    const osplit = @embedFile("../../kernels/cuda/common/mla_osplit.cuh");
    const mla_cu = @embedFile("../../kernels/cuda/mla.cu");
    const text = try generate(a, mla_cuh, osplit, mla_cu);
    try std.testing.expectEqual(@as(usize, 0), std.mem.count(u8, text, shared_decl));
    try std.testing.expectEqual(@as(usize, 2 + faults.len), std.mem.count(u8, text, shared_host));
    try std.testing.expect(std.mem.indexOf(u8, text, "tf_mla_chunks_osplit_r32(") != null);
    try std.testing.expect(faults.len >= 14);
    try std.testing.expectError(error.MlaSourceChanged, generate(a, mla_cuh, try once(a, osplit, "h0 = (int64_t)blockIdx.y * HB", "h0 = HB"), mla_cu));
    try std.testing.expectError(error.MlaSourceChanged, generate(a, mla_cuh[0 .. mla_cuh.len / 2], osplit, mla_cu));
}
