//! After gdp_dsa_ref_host.cpp: zig test -j4 zig/tests/hip/nemochonk/gdp_dsa_ref_test.zig "$W/ref.o" -lc -lm
const std = @import("std");

extern fn tf_nc_ref_conv() c_int;
extern fn tf_nc_ref_wy(rows: u32) c_int;
extern fn tf_nc_ref_index_norm() c_int;
extern fn tf_nc_ref_fp8() c_int;
extern fn tf_nc_ref_topk(length: u32) c_int;
extern fn tf_nc_ref_mqa(keys: u32) c_int;
extern fn tf_nc_ref_tree() c_int;

fn check(line: c_int, size: usize) !void {
    if (line != 0) std.debug.print("gdp_dsa_ref_host.cpp:{d}, size {d}\n", .{ line, size });
    try std.testing.expectEqual(0, line);
}

test "NemoChonk: depthwise convolution replays accepted rows, not their siblings" {
    try check(tf_nc_ref_conv(), 4);
}

test "NemoChonk: Householder-3 decode, exact delta replay and 21-token WY panels against FP64" {
    for ([_]u32{ 1, 20, 21, 22, 32, 42, 43 }) |n| try check(tf_nc_ref_wy(n), n);
}

test "NemoChonk: index LayerNorm uses epsilon before the BF16 affine round" {
    try check(tf_nc_ref_index_norm(), 128);
}

test "NemoChonk: E4M3FN ties, scale, subnormals and four weighted ReLU scores" {
    try check(tf_nc_ref_fp8(), 128);
}

test "NemoChonk: striped top-2048 preserves earliest ties and emits in absolute key order" {
    for ([_]u32{ 1, 31, 2047, 2048, 2049, 8192, 8193, 131072, 1048576 }) |n| {
        try check(tf_nc_ref_topk(n), n);
    }
}

test "NemoChonk: NoPE MQA ordered split merge is independent of part completion order" {
    for ([_]u32{ 1, 15, 16, 17, 127, 128, 129, 2048 }) |n| try check(tf_nc_ref_mqa(n), n);
}

test "NemoChonk: tree pruning and 64-bit cache entries keep logical split boundaries" {
    try check(tf_nc_ref_tree(), 1048576);
}

// Each read starts after the barrier for its own reduction. A faster wave must not reuse those partials.
fn disjointReductions(kernel: []const u8) bool {
    if (std.mem.count(u8, kernel, "[sg] =") != 3) return false;
    var cursor: usize = 0;
    inline for (.{ "part_sum", "part_var", "part_max" }) |name| {
        if (std.mem.indexOf(u8, kernel, name ++ "[4]") == null) return false;
        const store = std.mem.indexOfPos(u8, kernel, cursor, name ++ "[sg] =") orelse return false;
        const read = std.mem.indexOfPos(u8, kernel, store + name.len, name) orelse return false;
        if (std.mem.indexOf(u8, kernel[store..read], "__syncthreads();") == null) return false;
        cursor = read;
    }
    return true;
}

test "NemoChonk: KV write fences separate sum, variance and absolute maximum partials" {
    const src = try std.Io.Dir.cwd().readFileAlloc(
        std.testing.io,
        "zig/kernels/hip/nemochonk/dsa.hip",
        std.testing.allocator,
        .limited(1 << 20),
    );
    defer std.testing.allocator.free(src);
    const begin = std.mem.indexOf(u8, src, "tf_nc_dsa_kv_ix_write(") orelse return error.MissingKvWrite;
    const end = std.mem.indexOfPos(u8, src, begin, "tf_nc_dsa_ix_scores(") orelse return error.MissingIxScores;
    const kernel = src[begin..end];
    try std.testing.expect(disjointReductions(kernel));

    // Negative controls: remove a barrier, then restore it and alias the last two reductions.
    const barrier = std.mem.indexOf(u8, kernel, "__syncthreads();").?;
    kernel[barrier] = ' ';
    try std.testing.expect(!disjointReductions(kernel));
    kernel[barrier] = '_';
    const store = std.mem.indexOf(u8, kernel, "part_max[sg] =").?;
    @memcpy(kernel[store..][0..8], "part_var");
    try std.testing.expect(!disjointReductions(kernel));
}
