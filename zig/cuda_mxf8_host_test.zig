//! Opt-in MXFP8 and zero-sync W4A8 host gate: the wrappers' tests, plus the kernel-source contract with them.
const std = @import("std");
const mx = @import("src/cuda/ck_mxf8.zig");
const t = std.testing;

test {
    _ = @import("src/cuda/ck_mxf8_test.zig");
    _ = @import("src/cuda/w4a8_zero_sync_test.zig");
    _ = @import("cuda_w4a8_bf16_parity_test.zig");
}

const experts_src = @embedFile("kernels/cuda/ck_experts.cu");
const lane_src = @embedFile("kernels/cuda/ck_lane.cu");
const mxf8_experts_src = @embedFile("kernels/cuda/ck_experts_mxf8.cuh");
const mxf8_lane_src = @embedFile("kernels/cuda/ck_lane_mxf8.cuh");
const helpers_src = @embedFile("kernels/cuda/mma4_mxf8.cuh");
const w4a8_src = @embedFile("kernels/cuda/w4a8_prefill.cu");
const quantize_src = @embedFile("kernels/cuda/w4a8_quantize.cuh");

/// A kernel's launch-bound threads and parameter count, read from its `extern "C" __global__` definition.
const Signature = struct { threads: u32, params: usize };

fn signature(src: []const u8, name: []const u8) ?Signature {
    var from: usize = 0;
    while (std.mem.indexOfPos(u8, src, from, "extern \"C\" __global__ void __launch_bounds__(")) |at| {
        from = at + 1;
        const bounds = at + "extern \"C\" __global__ void __launch_bounds__(".len;
        const close = std.mem.indexOfScalarPos(u8, src, bounds, ')') orelse return null;
        const open = std.mem.indexOfScalarPos(u8, src, close + 1, '(') orelse return null;
        if (!std.mem.eql(u8, std.mem.trim(u8, src[close + 1 .. open], " \t\r\n"), name)) continue;
        const first = std.mem.sliceTo(src[bounds..close], ',');
        const threads = std.fmt.parseInt(u32, std.mem.trim(u8, first, " "), 10) catch return null;
        var depth: usize = 1;
        var params: usize = 1;
        var i = open + 1;
        while (depth > 0) : (i += 1) switch (src[i]) {
            '(' => depth += 1,
            ')' => depth -= 1,
            ',' => if (depth == 1) {
                params += 1;
            },
            else => {},
        };
        return .{ .threads = threads, .params = params };
    }
    return null;
}

test "every opt-in wrapper's entry is defined once in the ck_experts image with the wrapper's arguments and threads" {
    const image = [_][]const u8{ experts_src, mxf8_experts_src, mxf8_lane_src };
    for (mx.entries) |e| {
        var found: ?Signature = null;
        var count: usize = 0;
        for (image) |src| if (signature(src, e.name)) |sig| {
            found = sig;
            count += 1;
        };
        try t.expectEqual(@as(usize, 1), count);
        try t.expectEqual(e.args, found.?.params);
        try t.expectEqual(e.threads, found.?.threads);
        try t.expect(signature(lane_src, e.name) == null);
    }
    try t.expect(std.mem.indexOf(u8, experts_src, "#include \"ck_experts_mxf8.cuh\"") != null);
    try t.expect(std.mem.indexOf(u8, experts_src, "#include \"ck_lane_mxf8.cuh\"") != null);
    try t.expect(std.mem.indexOf(u8, lane_src, "mxf8") == null);
}

test "the lane kernel's shared bytes are its two stages, as the wrapper launches it" {
    for ([_][]const u8{ "BM = 128, BN = 128, TILE_K = 64, WM = 2, WN = 4, THREADS = 256, STAGES = 2;", "constexpr int STAGE_BYTES = X_BYTES + SX_BYTES + W_BYTES + SW_BYTES;", "constexpr int SMEM_BYTES = STAGES * STAGE_BYTES;", "constexpr int X_BYTES = BM * TILE_K;", "constexpr int SX_BYTES = BM * 2;", "constexpr int W_BYTES = BN * TILE_K;", "constexpr int SW_BYTES = BN * 2;" }) |needle| {
        try t.expect(std.mem.indexOf(u8, mxf8_lane_src, needle) != null);
    }
    try t.expectEqual(@as(u32, 2 * (128 * 64 + 128 * 2 + 128 * 64 + 128 * 2)), mx.lane_smem);
}

test "the device scale helpers carry the constants their host mirrors test" {
    for ([_][]const u8{ "amax > 1e-4f ? amax : 1e-4f, 448.0f", "biased < 254u ? biased : 254u", "return 255u;", "sf == 254u ? 0x1p-127f : NAN", "(254u - static_cast<uint32_t>(sf)) << 23", "((v & 0x000Fu) << 2) | ((v & 0x0F00u) << 10)", "((v & 0x00F0u) << 6) | ((v & 0xF000u) << 14)" }) |needle| {
        try t.expect(std.mem.indexOf(u8, helpers_src, needle) != null);
    }
}

test "the SwiGLU NVFP4 prompt epilogue is a new template branch: the default epilogues keep their numbers" {
    try t.expect(std.mem.indexOf(u8, experts_src, "enum PromptEpi : int { F32 = 0, RELU2_NVFP4 = 1, SHARE_SUM = 2, SWIGLU_NVFP4 = 3 };") != null);
    for ([_][]const u8{ "grouped_prompt<tf_ck4::RELU2_NVFP4>(", "grouped_prompt<tf_ck4::F32>(", "grouped_prompt<tf_ck4::SHARE_SUM>(" }) |call| {
        const at = std.mem.indexOf(u8, experts_src, call).?;
        const end = std.mem.indexOfScalarPos(u8, experts_src, at, ';').?;
        try t.expect(std.mem.indexOf(u8, experts_src[at..end], "limit") == null);
    }
}

test "zero-sync W4A8: the predicated kernel takes 14 arguments, and the default quantizer and prefill stay unchanged" {
    const sig = signature(w4a8_src, "tf_w4a8_prefill_pred").?;
    try t.expectEqual(@as(usize, 14), sig.params);
    try t.expectEqual(@as(u32, 256), sig.threads);
    try t.expectEqual(@as(usize, 12), signature(w4a8_src, "tf_w4a8_prefill").?.params);
    try t.expect(std.mem.indexOf(u8, quantize_src, "pdl_") == null);
    const plain = std.mem.indexOf(u8, w4a8_src, "tf_w4a8_prefill(").?;
    const body_end = std.mem.indexOfPos(u8, w4a8_src, plain, "\n}\n").?;
    try t.expect(std.mem.indexOf(u8, w4a8_src[plain..body_end], "pdl_") == null);
}

test "the contract's pending launch records name every entry at its threads, the lane's and the predicated shared bytes" {
    const records = @embedFile("src/core/contract/ck_mxf8_pending.zig");
    var buf: [128]u8 = undefined;
    for (mx.entries) |e| {
        const dynamic: u32 = if (std.mem.eql(u8, e.name, "tf_ck_mxf8_128")) mx.lane_smem else 0;
        try t.expect(std.mem.indexOf(u8, records, try std.fmt.bufPrint(&buf, "ck(\"{s}\", {d}, {d}),", .{ e.name, e.threads, dynamic })) != null);
    }
    const pred = try std.fmt.bufPrint(&buf, ".symbol = \"tf_w4a8_prefill_pred\", .image = \"w4a8_prefill\", .threads = 256, .dynamic = {d}, .opt_in = true", .{@import("src/cuda/w4a8.zig").smem});
    try t.expect(std.mem.indexOf(u8, records, pred) != null);
}
