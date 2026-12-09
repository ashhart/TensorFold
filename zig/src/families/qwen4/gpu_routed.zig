//! Expert dispatch for the target graph and the embedded MTP head.
const moe = @import("moe_quant.zig");

pub fn Routed(comptime G: type, comptime Self: type) type {
    const Model = @import("model.zig").Model(G.Storage);
    const Tensor = Self.Tensor;
    return struct {
        pub fn routed(o: *Self, layer: usize, x: Tensor) !Tensor {
            if (!@hasDecl(G, "expertsForward")) return error.Qwen4RoutedLayer;
            const l = o.model.layers[layer];
            if (comptime @hasDecl(G, "routedFused")) {
                if (l.dense) |dense| if (l.router) |rw| if (l.shared_router) |srw| {
                    const mark = o.scratch.used;
                    const logits = try o.take(x.rows, o.model.c.experts);
                    const shared_gate = try o.take(x.rows, 1);
                    const streaming = (comptime @hasDecl(G, "isStreamingExl3")) and o.gpu.isStreamingExl3();
                    const shared_g: ?Tensor = if (streaming) try o.take(x.rows, o.model.c.intermediate) else null;
                    const shared_u: ?Tensor = if (streaming) try o.take(x.rows, o.model.c.intermediate) else null;
                    const shared_act = try o.take(x.rows, o.model.c.intermediate);
                    const shared = try o.take(x.rows, x.width);
                    const y = try o.take(x.rows, x.width);
                    const top = o.model.c.top_k;
                    const picks = try o.scratch.take(x.rows, top, .i32);
                    const weights = try o.take(x.rows, top);
                    try o.at(.experts);
                    if (try o.gpu.routedFused(layer, rw, srw, dense, x, logits, shared_gate, shared_g, shared_u, shared_act, shared, picks, weights, y)) return y;
                    try o.scratch.rewind(mark);
                };
            }
            try o.at(.router);
            const logits = try o.project(l.router orelse return error.Qwen4RoutedLayer, x);
            return o.routedWithLogits(layer, x, logits);
        }
        pub fn routedWithLogits(o: *Self, layer: usize, x: Tensor, logits: Tensor) !Tensor {
            if (!@hasDecl(G, "expertsForward")) return error.Qwen4RoutedLayer;
            const l = o.model.layers[layer];
            if (@hasDecl(G, "pairedExperts") and o.trace == null) if (try o.gpu.pairedExperts(o.scratch, layer, &l, x, logits)) |y| return y;
            return routedDense(o, l, layer, x, logits, null, null);
        }
        /// The head owns different weights. Borrow only the target's kernels and transient plan.
        pub fn routedMtp(o: *Self, head_layer: anytype, x: Tensor, out: Tensor) !void {
            const l = o.model.layers[0];
            const logits = try o.project(l.router orelse return error.Qwen4RoutedLayer, x);
            _ = try routedDense(o, l, 0, x, logits, head_layer, out);
        }
        fn routedDense(o: *Self, l: Model.Layer, layer: usize, x: Tensor, logits: Tensor, head_layer: anytype, out_row: ?Tensor) !Tensor {
            const shared_gate = try o.project(l.shared_router orelse return error.Qwen4RoutedLayer, x);
            try o.at(.shared_expert);
            const shared = if (l.dense) |dense| blk: {
                const two = try o.projectTwo(dense.gate, dense.up, x);
                const gu = try o.swiglu(two[0], two[1]);
                break :blk try o.project(dense.down, gu);
            } else blk: {
                if (!@hasDecl(G, "sharedExpertForward")) return error.Qwen4RoutedLayer;
                const out = try o.take(x.rows, x.width);
                const act = try o.take(x.rows, o.model.c.intermediate);
                try o.gpu.sharedExpertForward(layer, x, act, out);
                break :blk out;
            };
            const y = out_row orelse try o.take(x.rows, x.width);
            const top = o.model.c.top_k;
            const picks = try o.scratch.take(x.rows, top, .i32);
            const weights = try o.take(x.rows, top);
            const expert_out = try o.take(x.rows, top * x.width);
            const acts = try o.take(x.rows, top * o.model.c.intermediate);
            try moe.geometry(o.model.c);
            try moe.shape(x, x.rows, o.model.c.hidden, .bf16);
            try moe.shape(logits, x.rows, moe.experts, .bf16);
            try moe.shape(shared_gate, x.rows, 1, .bf16);
            try moe.shape(shared, x.rows, x.width, .bf16);
            try o.at(.experts);
            if (comptime @TypeOf(head_layer) == @TypeOf(null))
                try o.gpu.expertsForward(layer, x, logits, shared_gate, shared, picks, weights, acts, expert_out, y)
            else
                try o.gpu.mtpForward(head_layer, x, logits, shared_gate, shared, picks, weights, acts, expert_out, y);
            return y;
        }
        pub fn routedOnly(o: *Self, layer: usize, x: Tensor, picks: Tensor, weights: Tensor) !Tensor {
            if (!@hasDecl(G, "expertsRoutedOnly")) return error.Qwen4RoutedLayer;
            const y = try o.take(x.rows, x.width);
            const top = o.model.c.top_k;
            const expert_out = try o.take(x.rows, top * x.width);
            const acts = try o.take(x.rows, top * o.model.c.intermediate);
            try moe.geometry(o.model.c);
            try moe.shape(x, x.rows, o.model.c.hidden, .bf16);
            try moe.shape(picks, x.rows, top, .i32);
            try moe.shape(weights, x.rows, top, .bf16);
            try o.at(.experts);
            try o.gpu.expertsRoutedOnly(layer, x, picks, weights, acts, expert_out, y);
            return y;
        }
    };
}
