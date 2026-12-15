//! A flagged zero-sync W4A8 chunk runs qmm_prefill's BF16 prompt tile: source parity and planted faults, no device.
const std = @import("std");
const w4a8 = @import("src/cuda/w4a8.zig");
const t = std.testing;

const baseline_src = @embedFile("kernels/cuda/qmm_prefill.cu");
const tile_src = @embedFile("kernels/cuda/w4a8_bf16_prompt.cuh");
const w4a8_src = @embedFile("kernels/cuda/w4a8_prefill.cu");

const tile_head = "template <int GS, int BM, int BN, int WM, int WN, int STAGES>\nstruct Tile {";
const fma2_head = "__device__ __forceinline__ uint32_t fma2(";
const baseline_body_head = "tf_qmm_prefill::prefill_kernel<64, 128, 128, 2, 4, 2, false>(\n        const __nv_bfloat16*";
const copy_body_head = "__device__ __noinline__ void prompt_tile(\n";

/// The text from `head` through the first `close` after it, or null when either is missing.
fn span(src: []const u8, head: []const u8, close: []const u8) ?[]const u8 {
    const at = std.mem.indexOf(u8, src, head) orelse return null;
    const end = std.mem.indexOfPos(u8, src, at, close) orelse return null;
    return src[at .. end + close.len];
}

/// A kernel's statements: from the line after its parameter list through its closing brace at column 0.
fn body(src: []const u8, head: []const u8) ?[]const u8 {
    const at = std.mem.indexOf(u8, src, head) orelse return null;
    const open = std.mem.indexOfPos(u8, src, at, ") {\n") orelse return null;
    const end = std.mem.indexOfPos(u8, src, open, "\n}\n") orelse return null;
    return src[open + 4 .. end + 3];
}

/// Whether `copy` carries the baseline's tile constants, bf16x2 dequantization and two-stage body byte for byte.
fn sameArithmetic(baseline: []const u8, copy: []const u8) bool {
    const parts = [_][2]?[]const u8{
        .{ span(baseline, tile_head, "\n};\n"), span(copy, tile_head, "\n};\n") },
        .{ span(baseline, fma2_head, "\n}\n"), span(copy, fma2_head, "\n}\n") },
        .{ body(baseline, baseline_body_head), body(copy, copy_body_head) },
    };
    for (parts) |p| {
        const want = p[0] orelse return false;
        const got = p[1] orelse return false;
        if (!std.mem.eql(u8, want, got)) return false;
    }
    return true;
}

test "a flagged W4A8 chunk's BF16 tile is qmm_prefill's two-stage prompt tile, byte for byte" {
    try t.expect(sameArithmetic(baseline_src, tile_src));
    const b = body(tile_src, copy_body_head).?;
    for ([_][]const u8{ "constexpr int GS = 64, BM = 128, BN = 128, WM = 2, WN = 4, STAGES = 2;", "constexpr bool F32 = false;", "fma2(pair(words[j][kt / 2], (kt & 1) * 8), sv[j], bv[j]);", "mma(acc[i][j], a[i], b0, b1);", "__floats2bfloat162_rn(v0, v1)" }) |needle| {
        try t.expect(std.mem.indexOf(u8, b, needle) != null);
    }
    try t.expect(std.mem.indexOf(u8, span(tile_src, fma2_head, "\n}\n").?, "fma.rn.bf16x2") != null);
}

test "the predicated kernel's flagged branch calls only the BF16 tile, with the input row stride K" {
    try t.expect(std.mem.indexOf(u8, w4a8_src, "#include \"w4a8_bf16_prompt.cuh\"") != null);
    const entry = std.mem.indexOf(u8, w4a8_src, "tf_w4a8_prefill_pred(").?;
    const flagged = span(w4a8_src[entry..], "if (__ldg(flag) != 0u) {", "return;\n").?;
    const call = "        if (x != nullptr) tf_w4a8_bf16::prompt_tile(x, w, scales, biases, out, M, N, K, npad, K, group);\n";
    try t.expectEqualStrings("if (__ldg(flag) != 0u) {\n" ++ call ++ "        tf_common::pdl_launch();\n        return;\n", flagged);
    for ([_][]const u8{ "prefill_exact_fallback", "fmaf(fmaf(qv, s, b), xv, acc)", "__float2bfloat16_rn(acc)" }) |gone| {
        try t.expect(std.mem.indexOf(u8, w4a8_src, gone) == null);
    }
}

test "the BF16 tile's two stages fit the shared bytes the predicated launch requests" {
    const stage = 128 * 64 * 2 + 128 * 64 / 2 + 2 * 128 * 2;
    try t.expect(2 * stage <= w4a8.smem);
    try t.expect(3 * stage > w4a8.smem);
    try t.expect(std.mem.indexOf(u8, w4a8_src, "static_assert(tf_w4a8_bf16::Tile<64, 128, 128, 2, 4, 2>::SMEM <= tf_w4a8::Tile8<128, 128, 2, 4, 4>::SMEM,") != null);
}

test "planted faults in the copied tile fail the parity check" {
    const faults = [_][2][]const u8{
        .{ "fma.rn.bf16x2", "fma.rn.f32" },
        .{ "for (int kt = 0; kt < GS / 16; ++kt)", "for (int kt = GS / 16 - 1; kt >= 0; --kt)" },
        .{ "for (int i = 0; i < T::MT; ++i) mma(acc[i][j], a[i], b0, b1);", "for (int i = 0; i < T::MT; ++i) mma(acc[i][j], a[i], b1, b0);" },
        .{ "__floats2bfloat162_rn(v0, v1)", "__floats2bfloat162_rn(v1, v0)" },
        .{ "static constexpr int MT = BM / WM / 16;", "static constexpr int MT = BM / WM / 8;" },
    };
    for (faults) |f| {
        try t.expectEqual(@as(usize, 1), std.mem.count(u8, tile_src, f[0]));
        const planted = try std.mem.replaceOwned(u8, t.allocator, tile_src, f[0], f[1]);
        defer t.allocator.free(planted);
        try t.expect(!sameArithmetic(baseline_src, planted));
    }
    try t.expect(!sameArithmetic(baseline_src, w4a8_src));
}

/// fp32 to bf16 bits, round to nearest even (finite inputs).
fn bf16(v: f32) u16 {
    const b: u32 = @bitCast(v);
    return @intCast((b + 0x7FFF + ((b >> 16) & 1)) >> 16);
}

fn value(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

test "host model: rounding each dequantized weight to bf16 first changes the output bits" {
    const s: f32 = 129.0 / 128.0;
    const codes = [_]f32{ 3, 1 };
    const xs = [_]f32{ 1, -1 };
    var rounded: f32 = 0;
    var unrounded: f32 = 0;
    for (codes, xs) |q, x| {
        rounded = @mulAdd(f32, value(bf16(@mulAdd(f32, q, s, 0))), x, rounded);
        unrounded = @mulAdd(f32, @mulAdd(f32, q, s, 0), x, unrounded);
    }
    try t.expectEqual(@as(u16, 0x4002), bf16(rounded));
    try t.expectEqual(@as(u16, 0x4001), bf16(unrounded));
}
