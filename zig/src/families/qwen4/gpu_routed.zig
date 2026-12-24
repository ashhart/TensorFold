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
            if (comptime @hasField(G, "utq") and @hasDecl(G, "UtqWeights") and G.UtqWeights != void) {
                if (o.gpu.utq != null and o.gpu.utq.?.in_verify and o.trace == null) {
                    if (l.router) |rw| if (l.shared_router) |srw| {
                        const pair = try o.projectTwo(rw, srw, x);
                        return routedDense(o, l, layer, x, pair[0], pair[1], null, null);
                    };
                }
            }
            const logits = try o.project(l.router orelse return error.Qwen4RoutedLayer, x);
            return o.routedWithLogits(layer, x, logits);
        }
        pub fn routedWithLogits(o: *Self, layer: usize, x: Tensor, logits: Tensor) !Tensor {
            if (!@hasDecl(G, "expertsForward")) return error.Qwen4RoutedLayer;
            const l = o.model.layers[layer];
            if (@hasDecl(G, "pairedExperts") and o.trace == null) if (try o.gpu.pairedExperts(o.scratch, layer, &l, x, logits)) |y| return y;
            return routedDense(o, l, layer, x, logits, null, null, null);
        }
        /// The head owns different weights. Borrow only the target's kernels and transient plan.
        pub fn routedMtp(o: *Self, head_layer: anytype, x: Tensor, out: Tensor) !void {
            const l = o.model.layers[0];
            const logits = try o.project(l.router orelse return error.Qwen4RoutedLayer, x);
            _ = try routedDense(o, l, 0, x, logits, null, head_layer, out);
        }
        fn routedDense(o: *Self, l: Model.Layer, layer: usize, x: Tensor, logits: Tensor, pre_gate: ?Tensor, head_layer: anytype, out_row: ?Tensor) !Tensor {
            const shared_gate = pre_gate orelse try o.project(l.shared_router orelse return error.Qwen4RoutedLayer, x);
            try o.at(.shared_expert);
            const shared = if (l.dense) |dense| blk: {
                const gu = if (comptime @hasField(G, "utq") and @hasDecl(G, "utqSharedSwiglu") and @hasDecl(G, "UtqWeights") and G.UtqWeights != void) gu_blk: {
                    if (o.gpu.utq != null and o.gpu.utq.?.in_verify and o.trace == null) {
                        const mark = o.scratch.used;
                        const act = try o.take(x.rows, @intCast(dense.gate.params.n));
                        if (try o.gpu.utqSharedSwiglu(dense.gate, dense.up, x, act)) break :gu_blk act;
                        try o.scratch.rewind(mark);
                    }
                    const two = try o.projectTwo(dense.gate, dense.up, x);
                    break :gu_blk try o.swiglu(two[0], two[1]);
                } else gu_blk: {
                    const two = try o.projectTwo(dense.gate, dense.up, x);
                    break :gu_blk try o.swiglu(two[0], two[1]);
                };
                break :blk try o.project(dense.down, gu);
            } else blk: {
                if (!@hasDecl(G, "sharedExpertForward")) return error.Qwen4RoutedLayer;
                const out = try o.take(x.rows, x.width);
                const act = try o.take(x.rows, o.model.c.intermediate);
                try o.gpu.sharedExpertForward(layer, x, act, out);
                break :blk out;
            };
            const y = try routedOutput(o, x, out_row);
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

// MTP supplies its own destination. Only Clef keeps the combined expert result in FP32 until writeback.
fn routedOutput(o: anytype, x: anytype, out_row: ?@TypeOf(x)) !@TypeOf(x) {
    if (out_row) |out| return out;
    const G = @TypeOf(o.gpu.*);
    if (comptime @hasDecl(G, "has_clef") and G.has_clef) {
        if (o.gpu.clef != null) return o.scratch.take(x.rows, x.width, .f32);
    }
    return o.take(x.rows, x.width);
}

test "Clef-2 Metal routed output keeps FP32 only for target decisions and reuses the MTP row" {
    const t = @import("std").testing;
    const T = struct { rows: usize, width: usize, kind: enum { bf16, f32 }, offset: usize = 0 };
    const Scratch = struct {
        calls: usize = 0,
        fn take(s: *@This(), rows: usize, width: usize, kind: @FieldType(T, "kind")) !T {
            s.calls += 1;
            return .{ .rows = rows, .width = width, .kind = kind };
        }
    };
    const G = struct {
        pub const has_clef = true;
        clef: ?void = null,
    };
    const Ops = struct {
        scratch: Scratch = .{},
        gpu: *G,
        fn take(o: *@This(), rows: usize, width: usize) !T {
            return o.scratch.take(rows, width, .bf16);
        }
    };
    var gpu: G = .{};
    var o: Ops = .{ .gpu = &gpu };
    const x: T = .{ .rows = 1, .width = 2048, .kind = .bf16 };
    try t.expectEqual(x, try routedOutput(&o, x, null));
    gpu.clef = {};
    var fp = x;
    fp.kind = .f32;
    try t.expectEqual(fp, try routedOutput(&o, x, null));
    var mtp = x;
    mtp.offset = 4096;
    try t.expectEqual(mtp, try routedOutput(&o, x, mtp));
    try t.expectEqual(@as(usize, 2), o.scratch.calls);
}
