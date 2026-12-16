//! Declarative Llama & KDA block recipes plus 0-ULP Myelin fusion verification against the FP64 reference oracle.
const std = @import("std");
const ir = @import("ir.zig");
const zones = @import("zones.zig");
const interp = @import("interp.zig");
const Allocator = std.mem.Allocator;

pub const LlamaDims = struct {
    rows: u32,
    hidden: u32,
    inter: u32,
    head_dim: u32,
    eps: f64 = 1e-6,
    theta: f64 = 500000.0,
    /// Position of row 0; the rows are consecutive tokens of one causal sequence.
    pos: u32 = 3,
    weight_dtype: ir.DType = .palette16,
};

pub const LlamaBindings = struct {
    x_in: ir.TensorId,
    norm1_w: ir.TensorId,
    wq: ir.TensorId,
    wk: ir.TensorId,
    wv: ir.TensorId,
    wo: ir.TensorId,
    norm2_w: ir.TensorId,
    w_gate: ir.TensorId,
    w_up: ir.TensorId,
    w_down: ir.TensorId,
    out: ir.TensorId,
};

/// Expresses one complete dense Llama transformer layer in ~35 declarative lines (fused or unfused residual norm).
pub fn buildLlamaLayer(gpa: Allocator, d: LlamaDims, fused_add_norm: bool) !struct { graph: ir.Graph, b: LlamaBindings } {
    var g = ir.Graph.init(gpa, if (fused_add_norm) "llama-fused" else "llama-unfused");
    errdefer g.deinit();

    const x_in = try g.addInput("x", d.rows, d.hidden, .f32);
    const norm1_w = try g.addWeight("norm1.w", 1, d.hidden, .f32);
    const wq = try g.addWeight("attn.wq", d.hidden, d.hidden, d.weight_dtype);
    const wk = try g.addWeight("attn.wk", d.hidden, d.hidden, d.weight_dtype);
    const wv = try g.addWeight("attn.wv", d.hidden, d.hidden, d.weight_dtype);
    const wo = try g.addWeight("attn.wo", d.hidden, d.hidden, d.weight_dtype);
    const norm2_w = try g.addWeight("norm2.w", 1, d.hidden, .f32);
    const w_gate = try g.addWeight("ffn.gate", d.inter, d.hidden, d.weight_dtype);
    const w_up = try g.addWeight("ffn.up", d.inter, d.hidden, d.weight_dtype);
    const w_down = try g.addWeight("ffn.down", d.hidden, d.inter, d.weight_dtype);

    const h1 = try g.addOp("norm1", .{ .rms_norm = .{ .x = x_in, .w = norm1_w, .eps = d.eps } }, d.rows, d.hidden, .f32);
    const q = try g.addOp("q", .{ .linear = .{ .x = h1, .w = wq, .out_cols = d.hidden } }, d.rows, d.hidden, .f32);
    const k = try g.addOp("k", .{ .linear = .{ .x = h1, .w = wk, .out_cols = d.hidden } }, d.rows, d.hidden, .f32);
    const v = try g.addOp("v", .{ .linear = .{ .x = h1, .w = wv, .out_cols = d.hidden } }, d.rows, d.hidden, .f32);
    const scale = 1.0 / @sqrt(@as(f64, @floatFromInt(d.head_dim)));
    const qr = try g.addOp("qr", .{ .rope_apply = .{ .x = q, .head_dim = d.head_dim, .pos = d.pos, .theta = d.theta } }, d.rows, d.hidden, .f32);
    const kr = try g.addOp("kr", .{ .rope_apply = .{ .x = k, .head_dim = d.head_dim, .pos = d.pos, .theta = d.theta } }, d.rows, d.hidden, .f32);
    const attn = try g.addOp("attn", .{ .attn_dot = .{ .q = qr, .k = kr, .v = v, .head_dim = d.head_dim, .scale = scale, .causal = true } }, d.rows, d.hidden, .f32);
    const o = try g.addOp("o", .{ .linear = .{ .x = attn, .w = wo, .out_cols = d.hidden } }, d.rows, d.hidden, .f32);

    var res1: ir.TensorId = undefined;
    var h2: ir.TensorId = undefined;
    if (fused_add_norm) {
        const pair = try g.addDualOp("fused_add_norm2", .{ .add_rms_norm = .{ .a = x_in, .b = o, .w = norm2_w, .eps = d.eps } }, d.rows, d.hidden, .f32);
        h2 = pair.primary;
        res1 = pair.aux;
    } else {
        res1 = try g.addOp("res1", .{ .add = .{ .a = x_in, .b = o } }, d.rows, d.hidden, .f32);
        h2 = try g.addOp("norm2", .{ .rms_norm = .{ .x = res1, .w = norm2_w, .eps = d.eps } }, d.rows, d.hidden, .f32);
    }

    const gate = try g.addOp("gate", .{ .linear = .{ .x = h2, .w = w_gate, .out_cols = d.inter } }, d.rows, d.inter, .f32);
    const up = try g.addOp("up", .{ .linear = .{ .x = h2, .w = w_up, .out_cols = d.inter } }, d.rows, d.inter, .f32);
    const swiglu = try g.addOp("swiglu", .{ .silu_mul = .{ .gate = gate, .up = up } }, d.rows, d.inter, .f32);
    const down = try g.addOp("down", .{ .linear = .{ .x = swiglu, .w = w_down, .out_cols = d.hidden } }, d.rows, d.hidden, .f32);
    const out = try g.addOp("res2", .{ .add = .{ .a = res1, .b = down } }, d.rows, d.hidden, .f32);
    g.markOutput(out);

    return .{ .graph = g, .b = .{ .x_in = x_in, .norm1_w = norm1_w, .wq = wq, .wk = wk, .wv = wv, .wo = wo, .norm2_w = norm2_w, .w_gate = w_gate, .w_up = w_up, .w_down = w_down, .out = out } };
}

/// Runs one layer with each input and weight drawn from its own seed, so a shorter prompt is a row prefix of a longer.
fn runLayer(a: Allocator, d: LlamaDims, fused: bool) ![]f64 {
    var built = try buildLlamaLayer(a, d, fused);
    defer built.graph.deinit();
    var env = try interp.Env.init(a, &built.graph);
    defer env.deinit();
    const b = built.b;
    const ids = [_]ir.TensorId{ b.x_in, b.norm1_w, b.wq, b.wk, b.wv, b.wo, b.norm2_w, b.w_gate, b.w_up, b.w_down };
    for (ids, 0..) |tid, i| {
        var prng = std.Random.DefaultPrng.init(0x9a11e7 + i);
        for (env.slots[tid]) |*v| v.* = prng.random().floatNorm(f64) * 0.1;
    }
    try interp.eval(&built.graph, &env);
    return a.dupe(f64, env.get(b.out));
}

test "Block-Graph IR: fused Myelin Add+RmsNorm pass is 0-ULP bit-exact to unfused Llama and reuses >=2x scratch" {
    const a = std.testing.allocator;
    const dims: LlamaDims = .{ .rows = 1, .hidden = 16, .inter = 32, .head_dim = 8 };
    var unfused = try buildLlamaLayer(a, dims, false);
    defer unfused.graph.deinit();
    var fused = try buildLlamaLayer(a, dims, true);
    defer fused.graph.deinit();
    try std.testing.expect(!std.mem.eql(u8, &unfused.graph.digest(), &fused.graph.digest()));
    var plan = try zones.planScratch(a, &fused.graph);
    defer plan.deinit();
    try std.testing.expect(plan.compressionRatio() >= 2.0);

    for ([_]u32{ 1, 2, 5 }) |rows| {
        var d = dims;
        d.rows = rows;
        const y1 = try runLayer(a, d, false);
        defer a.free(y1);
        const y2 = try runLayer(a, d, true);
        defer a.free(y2);
        try std.testing.expectEqual(@as(usize, rows) * dims.hidden, y1.len);
        try std.testing.expectEqualSlices(u64, @ptrCast(y1), @ptrCast(y2));
    }
}

test "Block-Graph IR: a causal Llama layer's first rows are bit-identical to the layer run on that prefix alone" {
    const a = std.testing.allocator;
    const long = try runLayer(a, .{ .rows = 5, .hidden = 16, .inter = 32, .head_dim = 4 }, true);
    defer a.free(long);
    for ([_]u32{ 1, 2, 4 }) |rows| {
        const short = try runLayer(a, .{ .rows = rows, .hidden = 16, .inter = 32, .head_dim = 4 }, true);
        defer a.free(short);
        try std.testing.expectEqualSlices(u64, @ptrCast(short), @ptrCast(long[0..short.len]));
    }
    const row0 = long[0..16];
    for (1..5) |r| try std.testing.expect(!std.mem.eql(f64, row0, long[r * 16 ..][0..16]));
}
