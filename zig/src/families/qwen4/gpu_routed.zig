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
                        if (@hasDecl(G, "pairedUtq")) {
                            if (try o.gpu.pairedUtq(o.scratch, layer, &l, x, pair[0], pair[1])) |y| return y;
                        }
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
                const gu = gu_blk: {
                    if (comptime @hasField(G, "utq") and @hasDecl(G, "utqSharedSwiglu") and @hasDecl(G, "UtqWeights") and G.UtqWeights != void) {
                        if (o.gpu.utq != null and o.gpu.utq.?.in_verify and o.trace == null) {
                            const mark = o.scratch.used;
                            const act = try o.take(x.rows, @intCast(dense.gate.params.n));
                            if (try o.gpu.utqSharedSwiglu(dense.gate, dense.up, x, act)) break :gu_blk act;
                            try o.scratch.rewind(mark);
                        }
                    }
                    if (comptime @hasDecl(G, "sharedGuSwiglu")) if (o.trace == null) {
                        const mark = o.scratch.used;
                        const act = try o.take(x.rows, @intCast(dense.gate.params.n));
                        if (try o.gpu.sharedGuSwiglu(dense.gate, dense.up, x, act)) break :gu_blk act;
                        try o.scratch.rewind(mark);
                    };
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
            try moe.shape(logits, x.rows, o.model.c.experts, .bf16);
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

test "Qwen4 routed dense path validates logits width against model expert count for 512-expert checkpoints" {
    const std = @import("std");
    const t = std.testing;
    const cfg = @import("config.zig");
    const arena = @import("arena.zig");
    const FakeB = struct {
        pub const Buffer = u32;
    };
    const Model = @import("model.zig").Model(FakeB);
    const FakeTensor = struct { rows: usize, width: usize, kind: arena.Kind, offset: usize = 0 };
    const FakeG = struct {
        pub const Storage = FakeB;
        calls: usize = 0,
        last_logits_width: usize = 0,
        last_picks_width: usize = 0,
        pub fn expertsForward(g: *@This(), _: usize, _: FakeTensor, logits: FakeTensor, _: FakeTensor, _: FakeTensor, picks: FakeTensor, _: FakeTensor, _: FakeTensor, _: FakeTensor, _: FakeTensor) !void {
            g.calls += 1;
            g.last_logits_width = logits.width;
            g.last_picks_width = picks.width;
        }
    };
    const FakeOps = struct {
        const Self = @This();
        pub const Tensor = FakeTensor;
        const Scratch = struct {
            fn take(_: *@This(), rows: usize, width: usize, kind: arena.Kind) !FakeTensor {
                return .{ .rows = rows, .width = width, .kind = kind };
            }
        };
        const FakeModel = struct { c: *const cfg.Config, layers: []Model.Layer };
        gpu: *FakeG,
        model: *FakeModel,
        scratch: Scratch = .{},
        trace: ?void = null,
        fn take(o: *Self, rows: usize, width: usize) !FakeTensor {
            return o.scratch.take(rows, width, .bf16);
        }
        fn at(_: *Self, _: anytype) !void {}
        fn project(_: *Self, w: Model.Matrix, x: FakeTensor) !FakeTensor {
            return .{ .rows = x.rows, .width = @intCast(w.params.n), .kind = .bf16 };
        }
        fn projectTwo(o: *Self, a: Model.Matrix, b: Model.Matrix, x: FakeTensor) ![2]FakeTensor {
            return .{ try o.project(a, x), try o.project(b, x) };
        }
        fn swiglu(_: *Self, a: FakeTensor, _: FakeTensor) !FakeTensor {
            return a;
        }
    };
    const R = Routed(FakeG, FakeOps);
    var p: cfg.Problem = .{};
    var c = try cfg.parse(t.allocator, @embedFile("fixtures/native-dense.json"), &p);
    defer c.deinit();
    c.hidden = 2560;
    c.intermediate = 640;
    c.experts = 512;
    c.top_k = 10;
    const mat = struct {
        fn of(n: i32, k: i32) Model.Matrix {
            var m = std.mem.zeroes(Model.Matrix);
            m.params.n = n;
            m.params.k = k;
            return m;
        }
    }.of;
    var layers = [_]Model.Layer{.{
        .attention = std.mem.zeroes(Model.Hc),
        .mlp = std.mem.zeroes(Model.Hc),
        .dense = .{ .gate = mat(640, 2560), .up = mat(640, 2560), .down = mat(2560, 640) },
        .router = mat(512, 2560),
        .shared_router = mat(1, 2560),
        .mixer = .{ .linear = std.mem.zeroes(Model.Linear) },
        .ple = null,
    }};
    var fm: FakeOps.FakeModel = .{ .c = &c, .layers = &layers };
    var gpu: FakeG = .{};
    var ops: FakeOps = .{ .gpu = &gpu, .model = &fm };
    const x: FakeTensor = .{ .rows = 14, .width = 2560, .kind = .bf16 };
    const ok_logits: FakeTensor = .{ .rows = 14, .width = 512, .kind = .bf16 };
    const bad_logits: FakeTensor = .{ .rows = 14, .width = 256, .kind = .bf16 };
    try t.expectError(error.Qwen4RouterShape, R.routedWithLogits(&ops, 0, x, bad_logits));
    try t.expectEqual(@as(usize, 0), gpu.calls);
    const y = try R.routedWithLogits(&ops, 0, x, ok_logits);
    try t.expectEqual(@as(usize, 14), y.rows);
    try t.expectEqual(@as(usize, 2560), y.width);
    try t.expectEqual(@as(usize, 1), gpu.calls);
    try t.expectEqual(@as(usize, 512), gpu.last_logits_width);
    try t.expectEqual(@as(usize, 10), gpu.last_picks_width);
}
