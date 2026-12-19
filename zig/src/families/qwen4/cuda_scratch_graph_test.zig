const std = @import("std");
const cfg = @import("config.zig");
const admission = @import("native_admission.zig");
const B = @import("state_test.zig").Backend;
const Arena = @import("arena.zig").Arena(B);
const Tensor = Arena.Tensor;
const Model = @import("model.zig").Model(B);
const Ops = @import("gpu_ops.zig").Ops(G);
const t = std.testing;

const G = struct {
    pub const Storage = B;
    pub const kind = admission.Backend.cuda;
    pub const projection_rows = 128;
    c: *const cfg.Config,
    pub fn project(_: *G, _: Model.Matrix, _: Tensor, _: Tensor) !void {}
    pub fn hcNorm(_: *G, _: Model.Norm, _: Tensor, _: Tensor, _: Tensor, _: f32) !void {}
    pub fn hcActivation(_: *G, _: Tensor, _: Tensor, _: usize, _: bool) !void {}
    pub fn hcMix(_: *G, _: Tensor, _: Tensor, _: Tensor, _: Tensor) !void {}
    pub fn writeback(_: *G, _: Tensor, _: Tensor, _: Tensor, _: Tensor) !void {}
    pub fn swiglu(_: *G, _: Tensor, _: Tensor, _: Tensor) !void {}
    pub fn expertsForward(_: *G, _: usize, _: Tensor, _: Tensor, _: Tensor, _: Tensor, _: Tensor, _: Tensor, _: Tensor, _: Tensor, _: Tensor) !void {}
    pub fn delta(_: *G, _: Model.Linear, _: anytype, _: usize, _: Tensor, _: Tensor, _: Tensor) !void {}
    pub fn indexed(g: *G, arena: *Arena, _: Model.Indexed, _: anytype, _: usize, x: Tensor, _: Tensor) !void {
        var problem: cfg.Problem = .{};
        const geometry = try admission.check(g.c, .cuda, &problem);
        const call: @import("cuda_attention.zig").Call = .{ .rows = x.rows, .start = 32768 - x.rows, .capacity = 32768, .eps = g.c.eps, .gate = false, .phase_scratch = true, .retain_scratch = true, .compact_index = true };
        const layout = try @import("cuda_scratch.zig").layout(try @import("cuda_attention.zig").sizes(geometry, call), call);
        const mark = arena.used;
        defer arena.rewind(mark) catch unreachable;
        _ = try arena.take(1, (try std.math.add(usize, layout.stats.peak, 3)) / 4, .f32);
    }
};

fn matrix(n: usize, k: usize) Model.Matrix {
    var m: Model.Matrix = undefined;
    m.params = .{ .rows = 1, .n = @intCast(n), .k = @intCast(k), .format = .bf16, .group = 64, .scale_kind = .bf16 };
    m.exl3_halves = 0;
    return m;
}

fn hyper(o: *Ops, residual: Tensor, boundary: @import("hybrid_graph").Boundary) !struct { mixed: Tensor, injection: Tensor } {
    const normed = try o.hcNorm(0, boundary, residual, o.model.c.hidden, o.model.c.eps);
    const low = try o.hcActivate(try o.hcProject(0, boundary, .down, normed), o.model.c.streams);
    const mixed = try o.hcMix(try o.hcProject(0, boundary, .up, low), normed, o.model.c.streams);
    const injection = try o.hcInjection(try o.hcProject(0, boundary, .inject, normed), o.model.c.streams);
    return .{ .mixed = mixed, .injection = injection };
}

test "Qwen4 scratch lifetime: real Ops allocations fit the reservation for HC GDN QSA MoE and readout" {
    var problem: cfg.Problem = .{};
    var c = try cfg.parse(t.allocator, @embedFile("fixtures/ultra-pinned.json"), &problem);
    defer c.deinit();
    const hc: Model.Hc = .{ .norm = undefined, .down = matrix(c.lowrank, c.wide()), .up = matrix(c.wide(), c.lowrank), .inject = matrix(c.streams, c.wide()) };
    var layers = [_]Model.Layer{.{ .attention = hc, .mlp = hc, .dense = .{ .gate = matrix(c.intermediate, c.hidden), .up = matrix(c.intermediate, c.hidden), .down = matrix(c.hidden, c.intermediate) }, .router = matrix(c.experts, c.hidden), .shared_router = matrix(1, c.hidden), .mixer = undefined, .ple = null }};
    var model: Model = undefined;
    model.c = &c;
    model.layers = &layers;
    model.readout = hc;
    model.head = matrix(c.vocab, c.hidden);
    var g: G = .{ .c = &c };
    const State = struct {
        pub fn captured(_: *@This(), _: usize) !void {}
    };
    var state: State = .{};
    for ([_]usize{ 16, 64, 128, 256, 512, 2048 }) |rows| {
        const bound = (try admission.Plan.make(&c, .cuda, 0, .{ .capacity = 32768, .prefill_window = rows, .streams = 8, .budget = std.math.maxInt(u64) }, &problem)).scratch;
        var b: B = .{};
        var arena = try Arena.open(&b, bound, bound);
        defer arena.close() catch unreachable;
        const residual = try arena.take(rows, c.wide(), .bf16);
        const mark = arena.used;
        var o: Ops = .{ .gpu = &g, .model = &model, .scratch = &arena, .host = t.allocator, .problem = &problem, .hidden = residual, .layer_mark = mark };
        for ([_]bool{ false, true }) |indexed| for ([_]@import("arena.zig").HeadRows{ .all, .last, .none }) |selection| {
            if (selection == .all and rows > 128) continue;
            o.head_rows = selection;
            try arena.rewind(mark);
            if (indexed) {
                layers[0].mixer = .{ .indexed = .{ .q = matrix(2 * c.heads * 256, c.hidden), .k = matrix(c.kv_heads * 256, c.hidden), .v = matrix(c.kv_heads * 256, c.hidden), .index = matrix((c.index_heads + 1) * c.index_dim, c.hidden), .out = matrix(c.hidden, c.heads * 256), .qn = undefined, .kn = undefined, .iqn = undefined, .ikn = undefined } };
            } else {
                layers[0].mixer = .{ .linear = .{ .qkv = matrix(c.convWidth(), c.hidden), .z = matrix(c.valueWidth(), c.hidden), .b = matrix(c.value_heads, c.hidden), .a = matrix(c.value_heads, c.hidden), .out = matrix(c.hidden, c.valueWidth()), .conv = undefined, .conv_bf16 = true, .alog = undefined, .dt = undefined, .norm = undefined } };
            }
            const attention = try hyper(&o, residual, .attention);
            const branch = if (indexed) try o.indexed(0, &state, attention.mixed) else try o.delta(0, &state, attention.mixed);
            _ = try o.writeback(residual, branch, attention.injection);
            try t.expectEqual(mark, arena.used);
            const mlp = try hyper(&o, residual, .mlp);
            _ = try o.writeback(residual, try o.routed(0, mlp.mixed), mlp.injection);
            try t.expectEqual(mark, arena.used);
            const normed = try o.hcNorm(0, .readout, residual, c.hidden, c.eps);
            const low = try o.hcActivate(try o.hcProject(0, .readout, .down, normed), c.streams);
            const mixed = try o.hcMix(try o.hcProject(0, .readout, .up, low), normed, c.streams);
            const output = try o.head(mixed);
            if (selection != .none) try t.expectEqual((try selection.range(rows)).count, output.rows);
            try t.expect(arena.peak <= bound);
        };
    }
}
