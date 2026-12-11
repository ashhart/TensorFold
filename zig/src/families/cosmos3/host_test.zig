//! Synthetic operator fixtures; these do not assert an official checkpoint schema or serving support.
const std = @import("std");
const st = @import("safetensors");
const config = @import("config.zig");
const weights = @import("weights.zig");
const reference = @import("reference.zig");
const t = std.testing;
const base: config.Config = .{
    .text = .{ .hidden = 2, .intermediate = 8, .layers = 28, .heads = 1, .kv_heads = 1, .head_dim = 2, .vocab = 16 },
    .vision = .{ .hidden = 1, .intermediate = 4, .layers = 1, .heads = 1, .patch = 2 },
    .norm_site = .merged,
    .eps = 1e-5,
};

fn tensor(values: []const f64, dims: []const usize) st.Tensor {
    var shape: [5]usize = @splat(1);
    @memcpy(shape[0..dims.len], dims);
    return .{ .dtype = .f64, .rank = @intCast(dims.len), .shape = shape, .bytes = std.mem.sliceAsBytes(values) };
}

const Source = struct {
    tensors: [4]st.Tensor,
    pub fn get(self: Source, name: []const u8) ?st.Tensor {
        for ([_][]const u8{ "norm.scale", "norm.bias", "proj.weight", "proj.bias" }, 0..) |key, i|
            if (std.mem.eql(u8, name, key)) return self.tensors[i];
        return null;
    }
};
const names: weights.Names = .{ .norm_weight = "norm.scale", .norm_bias = "norm.bias", .projection = "proj.weight", .bias = "proj.bias" };

test "Cosmos3 geometry checks text grouping and even variable patch grids" {
    try base.validate();
    try t.expectEqual(@as(usize, 6), try base.imageTokens(4, 6));
    try t.expectError(error.PatchGrid, base.imageTokens(3, 6));
    try t.expectError(error.PatchGrid, base.imageTokens(0, 6));
    var bad = base;
    bad.text.layers = 27;
    try t.expectError(error.TextGeometry, bad.validate());
    bad = base;
    bad.text.kv_heads = 2;
    try t.expectError(error.TextGeometry, bad.validate());
    bad = base;
    bad.eps = std.math.inf(f64);
    try t.expectError(error.NormEpsilon, bad.validate());
}

test "Cosmos3 merge uses row-major 2x2 neighborhoods and LayerNorm bias" {
    const nw = [_]f64{ 1, 2, 3, 4 };
    const nb = [_]f64{ 0.5, -0.25, 0.125, -0.5 };
    const pw = [_]f64{ 1, 0, 0, 0, 0, 1, 0, 0 };
    const pb = [_]f64{ 0.75, -0.5 };
    const source: Source = .{ .tensors = .{ tensor(&nw, &.{4}), tensor(&nb, &.{4}), tensor(&pw, &.{ 2, 4 }), tensor(&pb, &.{2}) } };
    const w = try weights.load(base, source, names);
    const image = [_]f64{ 1, 2, 10, 20, 3, 4, 30, 40 };
    var output: [4]f64 = undefined;
    try reference.project(base, w, &image, 2, 4, &output);
    const inv = 1 / @sqrt(1.25 + base.eps);
    try t.expectApproxEqAbs((-1.5 * inv) + 1.25, output[0], 1e-12);
    try t.expectApproxEqAbs((-0.5 * inv) * 2 - 0.75, output[1], 1e-12);
    const second = 1 / @sqrt(125 + base.eps);
    try t.expectApproxEqAbs((-15 * second) + 1.25, output[2], 1e-12);
    try t.expectApproxEqAbs((-5 * second) * 2 - 0.75, output[3], 1e-12);
    var shifted = image;
    for (&shifted) |*v| v.* += 100;
    var shifted_output: [4]f64 = undefined;
    try reference.project(base, w, &shifted, 2, 4, &shifted_output);
    try t.expectEqualSlices(f64, &output, &shifted_output);
    var bad = source;
    bad.tensors[2] = tensor(&pw, &.{ 4, 2 });
    try t.expectError(error.TensorShape, weights.load(base, bad, names));
    var duplicate = names;
    duplicate.bias = duplicate.norm_bias;
    try t.expectError(error.TensorNames, weights.load(base, source, duplicate));
    var missing = names;
    missing.projection = "absent.weight";
    try t.expectError(error.MissingTensor, weights.load(base, source, missing));
    bad = source;
    bad.tensors[0].dtype = .u64;
    try t.expectError(error.TensorDtype, weights.load(base, bad, names));
    bad = source;
    bad.tensors[0].bytes = bad.tensors[0].bytes[0..8];
    try t.expectError(error.TensorShape, weights.load(base, bad, names));
    const nonfinite = [_]f64{ 1, 2, 3, std.math.inf(f64) };
    bad = source;
    bad.tensors[0] = tensor(&nonfinite, &.{4});
    try t.expectError(error.NonFiniteWeight, weights.load(base, bad, names));
}

test "Cosmos3 patch normalization is explicit and malformed inputs never write output" {
    var c = base;
    c.norm_site = .patch;
    const nw = [_]f64{2};
    const nb = [_]f64{3};
    const pw = [_]f64{ 1, 1, 1, 1, 1, 0, 0, 0 };
    const pb = [_]f64{ 0, 0 };
    const source: Source = .{ .tensors = .{ tensor(&nw, &.{1}), tensor(&nb, &.{1}), tensor(&pw, &.{ 2, 4 }), tensor(&pb, &.{2}) } };
    const w = try weights.load(c, source, names);
    var output: [2]f64 = @splat(1234);
    try reference.project(c, w, &.{ 1, 2, 3, 4 }, 2, 2, &output);
    try t.expectEqualSlices(f64, &.{ 12, 3 }, &output);
    output = @splat(1234);
    try t.expectError(error.InputShape, reference.project(c, w, &.{ 1, 2, 3 }, 2, 2, &output));
    try t.expectEqualSlices(f64, &.{ 1234, 1234 }, &output);
    try t.expectError(error.NonFiniteInput, reference.project(c, w, &.{ 1, 2, 3, std.math.nan(f64) }, 2, 2, &output));
    try t.expectEqualSlices(f64, &.{ 1234, 1234 }, &output);
}

test "Cosmos3 source scalar conversion preserves little-endian F32 BF16 and F16 values" {
    const cases = [_]struct { st.DType, []const u8, f64 }{
        .{ .f32, &.{ 0, 0, 0xc0, 0xbf }, -1.5 },
        .{ .bf16, &.{ 0xc0, 0xbf }, -1.5 },
        .{ .f16, &.{ 0, 0xbe }, -1.5 },
    };
    for (cases) |case| {
        const source: st.Tensor = .{ .dtype = case[0], .rank = 1, .shape = .{ 1, 1, 1, 1, 1 }, .bytes = case[1] };
        try t.expectEqual(case[2], weights.value(source, 0));
    }
}
