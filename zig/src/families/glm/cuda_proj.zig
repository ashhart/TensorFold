//! A GLM-5.3-Flash projection as its checkpoint stores it: bf16 through the glue's matmuls, FP8 kinds through qlinear.

const std = @import("std");
const cuda = @import("cuda");
const glue = @import("cuda_glue.zig");
const b16 = @import("cuda_b16.zig");

/// A rank's projection as stored: BF16, FP8, TFQ or whole mul1 matrices with independent rotations.
pub const Proj = union(enum) {
    exl3: cuda.exl3.Weight,
    exl3_pair: [2]cuda.exl3.Weight,
    exl3_beside: struct { first: cuda.exl3.Weight, rest: u64 }, // the first outputs packed, the rest bf16
    bf16: u64,
    fp8g: cuda.qmmf.Weight,
    mxfp8: cuda.qmmf.Weight,
    tfq3: cuda.tfq3.DenseWeight,
    tfq3_pair: [2]cuda.tfq3.DenseWeight,
    tfq5: cuda.tfq5.DenseWeight,
    tfq5_pair: [2]cuda.tfq5.DenseWeight,
    tfq6: cuda.tfq6.DenseWeight,
    tfq6_pair: [2]cuda.tfq6.DenseWeight,
};

/// x [m][k] (rows `x_stride` apart) by `w` into out [m][n]: bf16, or fp32 with `wide`; `part` the bf16 path's slices.
pub fn matmul(set: glue.Set, stream: cuda.Stream, w: Proj, x: u64, x_stride: usize, out: u64, part: u64, m: usize, n: usize, k: usize, wide: bool) !void {
    switch (w) {
        .exl3 => |q| {
            if (q.k != k or q.n != n) return error.ShapeMismatch;
            const r = set.mul1 orelse return error.FormatNotLoaded;
            return r.run(stream, q, x, x_stride, out, n, m, wide, set.prompt);
        },
        .exl3_pair => |p| {
            if (p[0].k != k or p[1].k != k or p[0].n + p[1].n != n) return error.ShapeMismatch;
            const r = set.mul1 orelse return error.FormatNotLoaded;
            return r.runPair(stream, p, x, x_stride, out, n, m, wide, set.prompt);
        },
        .exl3_beside => |p| {
            if (p.first.k != k or n <= p.first.n) return error.ShapeMismatch;
            const r = set.mul1 orelse return error.FormatNotLoaded;
            try r.run(stream, p.first, x, x_stride, out, n, m, wide, set.prompt);
            return r.besides(set, stream, p.rest, x, x_stride, out, part, m, n, p.first.n, k, wide);
        },
        .bf16 => |p| return b16.matmul(set, stream, x, x_stride, p, out, part, m, n, k, wide),
        .fp8g, .mxfp8 => |q| {
            if (q.n != n or q.k != k) return error.ShapeMismatch;
            const lane = set.linear.lane orelse return error.FormatNotLoaded;
            // GB10's lane meets its K slices in a cluster; a GPU that sums them in memory would need partials held here
            if (lane.partBytes(m, q) != 0) return error.SlicePartialsNotHeld;
            const in: cuda.qlinear.Rows = .{ .x = x, .ldx = x_stride };
            const f: cuda.qlinear.Weight = if (w == .fp8g) .{ .fp8g = q } else .{ .mxfp8 = q };
            return if (wide) set.linear.decodeF32(stream, f, in, out, m) else set.linear.decode(stream, f, in, out, m);
        },
        .tfq3 => |q| {
            if (q.n != n or q.k != k) return error.ShapeMismatch;
            const tk = set.tfq3 orelse return error.FormatNotLoaded;
            return if (set.prompt and m > 16)
                tk.densePrompt(stream, q, x, x_stride, out, n, m, wide)
            else
                tk.dense(stream, q, x, x_stride, out, n, m, wide);
        },
        .tfq3_pair => |p| {
            if (p[0].n + p[1].n != n or p[0].k != k or p[1].k != k) return error.ShapeMismatch;
            const tk = set.tfq3 orelse return error.FormatNotLoaded;
            const elem: usize = if (wide) 4 else 2;
            if (set.tfq3_grouped) {
                const outs = [_]cuda.tfq3.DenseOut{
                    .{ .w = p[0], .out = out, .ldo = n, .out_f32 = wide },
                    .{ .w = p[1], .out = out + p[0].n * elem, .ldo = n, .out_f32 = wide },
                };
                return if (set.prompt and m > 16) tk.densePromptMany(stream, &outs, x, x_stride, m) else tk.denseMany(stream, &outs, x, x_stride, m);
            }
            if (set.prompt and m > 16) {
                try tk.densePrompt(stream, p[0], x, x_stride, out, n, m, wide);
                return tk.densePrompt(stream, p[1], x, x_stride, out + p[0].n * elem, n, m, wide);
            }
            try tk.dense(stream, p[0], x, x_stride, out, n, m, wide);
            return tk.dense(stream, p[1], x, x_stride, out + p[0].n * elem, n, m, wide);
        },
        .tfq5 => |q| {
            if (q.n != n or q.k != k) return error.ShapeMismatch;
            const tk = set.tfq5 orelse return error.FormatNotLoaded;
            return tk.dense(stream, q, x, x_stride, out, n, m, false, wide, set.tfq5_prefill);
        },
        .tfq6 => |q| {
            if (q.effN() != n or q.effK() != k) return error.ShapeMismatch;
            const tk = set.tfq6 orelse return error.FormatNotLoaded;
            return tk.projectDense(stream, q, x, x_stride, out, n, m, false, wide);
        },
        .tfq6_pair => |p| {
            if (p[0].effN() + p[1].effN() != n or p[0].effK() != k or p[1].effK() != k) return error.ShapeMismatch;
            const tk = set.tfq6 orelse return error.FormatNotLoaded;
            try tk.projectDense(stream, p[0], x, x_stride, out, n, m, false, wide);
            return tk.projectDense(stream, p[1], x, x_stride, out + p[0].effN() * @as(usize, if (wide) 4 else 2), n, m, false, wide);
        },
        .tfq5_pair => |p| {
            if (p[0].n + p[1].n != n or p[0].k != k or p[1].k != k) return error.ShapeMismatch;
            const tk = set.tfq5 orelse return error.FormatNotLoaded;
            const elem: usize = if (wide) 4 else 2;
            try tk.dense(stream, p[0], x, x_stride, out, n, m, false, wide, set.tfq5_prefill);
            return tk.dense(stream, p[1], x, x_stride, out + p[0].n * elem, n, m, false, wide, set.tfq5_prefill);
        },
    }
}

/// error.SlicePartialsNotHeld when `matmul` would refuse `w` on `lane` at some row count: the loader's check.
pub fn fits(lane: *const cuda.qmmf.Lane, w: cuda.qmmf.Weight) error{SlicePartialsNotHeld}!void {
    // one row stands for all: under qmmf.fused_rows the plan is the same for every row count, and over it none reduces
    if (lane.partBytes(1, w) != 0) return error.SlicePartialsNotHeld;
}

test "a block-FP8 projection is refused before any launch when the call's shape or the loaded kernels do not fit" {
    const q = cuda.fp8.weight(0, 0, 64, 4096);
    const s: cuda.Stream = undefined; // never reached: the refusals come first
    var set: glue.Set = .{ .glue = undefined };
    try std.testing.expectError(error.ShapeMismatch, matmul(set, s, .{ .fp8g = q }, 0, 4096, 0, 0, 1, 128, 4096, false));
    try std.testing.expectError(error.FormatNotLoaded, matmul(set, s, .{ .fp8g = q }, 0, 4096, 0, 0, 1, 64, 4096, true));
    var lane: cuda.qmmf.Lane = undefined;
    lane.clusters = false; // a GPU before sm_90: 64 outputs from 4,096 inputs take K slices summed in memory
    lane.pdl = false;
    set.linear = .{ .lane = &lane };
    try std.testing.expectError(error.SlicePartialsNotHeld, matmul(set, s, .{ .fp8g = q }, 0, 4096, 0, 0, 1, 64, 4096, true));
    try std.testing.expectError(error.SlicePartialsNotHeld, matmul(set, s, .{ .mxfp8 = cuda.mxfp8.weight(0, 0, 64, 4096) }, 0, 4096, 0, 0, 1, 64, 4096, true));
}

test "the loader's check refuses an FP8 projection exactly when matmul would at some row count" {
    var flat: cuda.qmmf.Lane = undefined;
    flat.clusters = false; // a GPU before sm_90
    flat.pdl = false;
    var gb10: cuda.qmmf.Lane = undefined;
    gb10.clusters = true;
    gb10.pdl = false;
    // FP4-Local's stored kda q, kv_a and MLA o, a 64-output cut, an lm_head share, and inputs too few for K slices
    const shapes = [_][2]usize{ .{ 8192, 4096 }, .{ 512, 4096 }, .{ 4096, 16384 }, .{ 64, 4096 }, .{ 77440, 4096 }, .{ 64, 512 } };
    for (shapes) |nk| for ([_]*const cuda.qmmf.Lane{ &flat, &gb10 }) |lane| {
        const q = cuda.fp8.weight(0, 0, nk[0], nk[1]);
        var refused = false; // matmul's own test, at decode rows, partial tiles, the fused rows and a prompt chunk
        for ([_]usize{ 1, 4, 16, 17, 64, 255, 256, 2048 }) |m| refused = refused or lane.partBytes(m, q) != 0;
        if (refused) try std.testing.expectError(error.SlicePartialsNotHeld, fits(lane, q)) else try fits(lane, q);
    };
    try std.testing.expectError(error.SlicePartialsNotHeld, fits(&flat, cuda.fp8.weight(0, 0, 8192, 4096)));
    try std.testing.expectError(error.SlicePartialsNotHeld, fits(&flat, cuda.mxfp8.weight(0, 0, 4096, 16384)));
    try fits(&flat, cuda.fp8.weight(0, 0, 77440, 4096));
    try fits(&gb10, cuda.mxfp8.weight(0, 0, 4096, 16384));
}
