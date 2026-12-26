//! The order the split-K host model assumes, pinned in K3's kernel source and dispatch, and planted edits refused.
const std = @import("std");
const row_blocks = @import("src/families/kimi_k3/row_blocks.zig");

const dense = @embedFile("kernels/metal/kimi/dense.metal");
const dense_mma = @embedFile("kernels/metal/kimi/dense_mma.metal");
const dispatch = @embedFile("src/families/kimi_k3/kernels.zig");

const tree8 = "v += simd_shuffle_xor(v, 1);\n  v += simd_shuffle_xor(v, 2);\n  v += simd_shuffle_xor(v, 4);";
const chain = "for (int j = 0; j < 4; ++j) acc = fma(x0[j], w0[j], acc);\n  for (int j = 0; j < 4; ++j) acc = fma(x1[j], w1[j], acc);";
const rows_reset = "for (uint r0 = 0; r0 < a.rows; r0 += RB) {\n    float acc[RB];\n    for (int r = 0; r < RB; ++r) acc[r] = 0.0f;";
const glu_reset = "for (uint r0 = 0; r0 < a.rows; r0 += RB) {\n    float ag[RB], au[RB];\n    for (int r = 0; r < RB; ++r) ag[r] = au[r] = 0.0f;";
const slice_read = "X + (r0 + r) * a.x_stride + s * ks + 8 * t)";
const ptree = "return ((c[0] + c[1]) + (c[2] + c[3])) + ((c[4] + c[5]) + (c[6] + c[7]));";
const pipelines = "for (row_blocks.sizes, 0..) |rb, i| {";
const pick = "[row_blocks.index(a.rows)]";

/// `src` without `//` comments, so a commented-out line does not count.
fn code(a: std.mem.Allocator, src: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    var lines = std.mem.splitScalar(u8, src, '\n');
    while (lines.next()) |line| {
        try out.appendSlice(a, line[0 .. std.mem.indexOf(u8, line, "//") orelse line.len]);
        try out.append(a, '\n');
    }
    return out.toOwnedSlice(a);
}

fn count(text: []const u8, what: []const u8) usize {
    return std.mem.count(u8, text, what);
}

/// dense.metal: the chain, the butterfly, a fresh accumulator each pass, and every block of `row_blocks.sizes`.
fn checkDense(a: std.mem.Allocator, src: []const u8) !void {
    const text = try code(a, src);
    defer a.free(text);
    if (count(text, tree8) != 1) return error.TreeOrder;
    if (count(text, chain) != 1) return error.ChainOrder;
    if (count(text, rows_reset) != 1 or count(text, glu_reset) != 1) return error.PassNotReset;
    if (count(text, slice_read) != 2) return error.SliceSkew;
    for (row_blocks.sizes) |rb| {
        var buf: [3][40]u8 = undefined;
        const names = [3][]const u8{
            try std.fmt.bufPrint(&buf[0], "K3_ROWS(bfloat, bf16, {d})\n", .{rb}),
            try std.fmt.bufPrint(&buf[1], "K3_ROWS(float, f32, {d})\n", .{rb}),
            try std.fmt.bufPrint(&buf[2], "K3_GLU({d})\n", .{rb}),
        };
        for (names) |name| if (count(text, name) != 1) return error.RowBlockMissing;
    }
}

/// dense_mma.metal: the MMA path's partials combine in the canon's tree.
fn checkMma(a: std.mem.Allocator, src: []const u8) !void {
    const text = try code(a, src);
    defer a.free(text);
    if (count(text, ptree) != 1) return error.PartialTreeOrder;
}

/// kernels.zig: pipelines built from `row_blocks.sizes`, and the scalar dispatches pick by `row_blocks.index`.
fn checkDispatch(a: std.mem.Allocator, src: []const u8) !void {
    const text = try code(a, src);
    defer a.free(text);
    if (count(text, pipelines) != 1 or count(text, "[row_blocks.sizes.len]mtl.Pipeline") != 3) return error.PipelinesNotLive;
    if (count(text, pick) != 3) return error.DispatchNotLive;
}

/// `src` with `from` replaced by `to` once; a plant that does not land is an error of its own.
fn plant(a: std.mem.Allocator, src: []const u8, from: []const u8, to: []const u8) ![]u8 {
    if (count(src, from) == 0) return error.PlantMissing;
    return std.mem.replaceOwned(u8, a, src, from, to);
}

test "the kernel source and dispatch pin the order the model checks" {
    const a = std.testing.allocator;
    try checkDense(a, dense);
    try checkMma(a, dense_mma);
    try checkDispatch(a, dispatch);
}

test "planted edits to the split-K source and dispatch are refused" {
    const a = std.testing.allocator;
    const Case = struct { src: []const u8, from: []const u8, to: []const u8, err: anyerror, which: enum { dense, mma, dispatch } };
    const cases = [_]Case{
        .{ .src = dense, .from = "simd_shuffle_xor(v, 1);\n  v += simd_shuffle_xor(v, 2);", .to = "simd_shuffle_xor(v, 2);\n  v += simd_shuffle_xor(v, 1);", .err = error.TreeOrder, .which = .dense },
        .{ .src = dense, .from = "acc = fma(x1[j], w1[j], acc);", .to = "acc += x1[j] * w1[j];", .err = error.ChainOrder, .which = .dense },
        .{ .src = dense, .from = "    for (int r = 0; r < RB; ++r) acc[r] = 0.0f;\n", .to = "", .err = error.PassNotReset, .which = .dense },
        .{ .src = dense, .from = "ag[r] = au[r] = 0.0f;", .to = "au[r] = 0.0f;", .err = error.PassNotReset, .which = .dense },
        .{ .src = dense, .from = "X + (r0 + r) * a.x_stride + s * ks + 8 * t)", .to = "X + (r0 + r) * a.x_stride + (s ^ 1) * ks + 8 * t)", .err = error.SliceSkew, .which = .dense },
        .{ .src = dense, .from = "K3_ROWS(float, f32, 16)\n", .to = "", .err = error.RowBlockMissing, .which = .dense },
        .{ .src = dense, .from = "K3_GLU(16)\n", .to = "// K3_GLU(16)\n", .err = error.RowBlockMissing, .which = .dense },
        .{ .src = dense_mma, .from = "((c[4] + c[5]) + (c[6] + c[7]))", .to = "((c[4] + c[6]) + (c[5] + c[7]))", .err = error.PartialTreeOrder, .which = .mma },
        .{ .src = dispatch, .from = "for (row_blocks.sizes, 0..) |rb, i| {", .to = "for ([_]u32{ 1, 2, 4, 8 }, 0..) |rb, i| {", .err = error.PipelinesNotLive, .which = .dispatch },
        .{ .src = dispatch, .from = "k.glus[row_blocks.index(a.rows)]", .to = "k.glus[@min(3, row_blocks.index(a.rows) + 0)]", .err = error.DispatchNotLive, .which = .dispatch },
    };
    for (cases) |c| {
        const edited = try plant(a, c.src, c.from, c.to);
        defer a.free(edited);
        const got = switch (c.which) {
            .dense => checkDense(a, edited),
            .mma => checkMma(a, edited),
            .dispatch => checkDispatch(a, edited),
        };
        try std.testing.expectError(c.err, got);
    }
    try std.testing.expectError(error.PlantMissing, plant(a, dense, "K3_ROWS(bfloat, bf16, 32)", ""));
}
