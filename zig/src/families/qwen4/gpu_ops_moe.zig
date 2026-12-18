//! Routed MoE projection and dispatch helpers for Qwen4 GPU operations.
const moe = @import("moe_quant.zig");

fn projectTwo(comptime G: type, comptime Model: type, o: anytype, a: Model.Matrix, b: Model.Matrix, x: @TypeOf(o.*).Tensor) ![2]@TypeOf(o.*).Tensor {
    if (comptime @hasDecl(G, "projectPair")) {
        const most: usize = if (@hasDecl(G, "projection_rows")) G.projection_rows else x.rows;
        const eligible = a.exl3_halves != 0 and b.exl3_halves != 0 and o.trace == null;
        if (eligible and x.rows != 0 and x.rows <= most and x.rows <= 16 and x.kind == .bf16 and x.width == a.params.k and x.width == b.params.k) {
            const mark = o.scratch.used;
            const ya = try o.scratch.take(x.rows, @intCast(a.params.n), .bf16);
            const yb = try o.scratch.take(x.rows, @intCast(b.params.n), .bf16);
            if (try o.gpu.projectPair(a, b, x, ya, yb)) return .{ ya, yb };
            try o.scratch.rewind(mark);
        }
    }
    return .{ try o.project(a, x), try o.project(b, x) };
}

pub fn routed(comptime G: type, comptime Model: type, o: anytype, layer: usize, x: @TypeOf(o.*).Tensor) !@TypeOf(o.*).Tensor {
    if (!@hasDecl(G, "expertsForward")) return error.Qwen4RoutedLayer;
    const l = o.model.layers[layer];
    if (comptime @hasDecl(G, "routedFused")) {
        if (l.dense) |dense| if (l.router) |rw| if (l.shared_router) |srw| {
            const mark = o.scratch.used;
            const logits = try o.scratch.take(x.rows, o.model.c.experts, .bf16);
            const shared_gate = try o.scratch.take(x.rows, 1, .bf16);
            const shared_act = try o.scratch.take(x.rows, o.model.c.intermediate, .bf16);
            const shared = try o.scratch.take(x.rows, x.width, .bf16);
            const y = try o.scratch.take(x.rows, x.width, .bf16);
            const top = o.model.c.top_k;
            const picks = try o.scratch.take(x.rows, top, .i32);
            const weights = try o.scratch.take(x.rows, top, .bf16);
            try o.at(.experts);
            if (try o.gpu.routedFused(layer, rw, srw, dense, x, logits, shared_gate, shared_act, shared, picks, weights, y)) return y;
            try o.scratch.rewind(mark);
        };
    }
    try o.at(.router);
    const logits = try o.project(l.router orelse return error.Qwen4RoutedLayer, x);
    return routedWithLogits(G, Model, o, layer, x, logits);
}

pub fn routedWithLogits(comptime G: type, comptime Model: type, o: anytype, layer: usize, x: @TypeOf(o.*).Tensor, logits: @TypeOf(o.*).Tensor) !@TypeOf(o.*).Tensor {
    if (!@hasDecl(G, "expertsForward")) return error.Qwen4RoutedLayer;
    const l = o.model.layers[layer];
    if (@hasDecl(G, "pairedExperts") and o.trace == null) if (try o.gpu.pairedExperts(o.scratch, layer, &l, x, logits)) |y| return y;
    const shared_gate = try o.project(l.shared_router orelse return error.Qwen4RoutedLayer, x);
    try o.at(.shared_expert);
    const shared = if (l.dense) |dense| blk: {
        const two = try projectTwo(G, Model, o, dense.gate, dense.up, x);
        const gu = try o.swiglu(two[0], two[1]);
        break :blk try o.project(dense.down, gu);
    } else blk: {
        if (!@hasDecl(G, "sharedExpertForward")) return error.Qwen4RoutedLayer;
        const out = try o.scratch.take(x.rows, x.width, .bf16);
        const act = try o.scratch.take(x.rows, o.model.c.intermediate, .bf16);
        try o.gpu.sharedExpertForward(layer, x, act, out);
        break :blk out;
    };
    const y = try o.scratch.take(x.rows, x.width, .bf16);
    const top = o.model.c.top_k;
    const picks = try o.scratch.take(x.rows, top, .i32);
    const weights = try o.scratch.take(x.rows, top, .bf16);
    const expert_out = try o.scratch.take(x.rows, top * x.width, .bf16);
    const acts = try o.scratch.take(x.rows, top * o.model.c.intermediate, .bf16);
    try moe.geometry(o.model.c);
    try moe.shape(x, x.rows, o.model.c.hidden, .bf16);
    try moe.shape(logits, x.rows, moe.experts, .bf16);
    try moe.shape(shared_gate, x.rows, 1, .bf16);
    try moe.shape(shared, x.rows, x.width, .bf16);
    try o.at(.experts);
    try o.gpu.expertsForward(layer, x, logits, shared_gate, shared, picks, weights, acts, expert_out, y);
    return y;
}

pub fn routedOnly(comptime G: type, o: anytype, layer: usize, x: @TypeOf(o.*).Tensor, picks: @TypeOf(o.*).Tensor, weights: @TypeOf(o.*).Tensor) !@TypeOf(o.*).Tensor {
    if (!@hasDecl(G, "expertsRoutedOnly")) return error.Qwen4RoutedLayer;
    const y = try o.scratch.take(x.rows, x.width, .bf16);
    const top = o.model.c.top_k;
    const expert_out = try o.scratch.take(x.rows, top * x.width, .bf16);
    const acts = try o.scratch.take(x.rows, top * o.model.c.intermediate, .bf16);
    try moe.geometry(o.model.c);
    try moe.shape(x, x.rows, o.model.c.hidden, .bf16);
    try moe.shape(picks, x.rows, top, .i32);
    try moe.shape(weights, x.rows, top, .bf16);
    try o.at(.experts);
    try o.gpu.expertsRoutedOnly(layer, x, picks, weights, acts, expert_out, y);
    return y;
}
