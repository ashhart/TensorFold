//! Recording the shared graph proves layer ownership and pre-write refusal, not GPU arithmetic.
const std = @import("std");
const cfg = @import("config.zig");
const graph = @import("graph.zig");
const shared = @import("hybrid_graph");
const a = std.testing.allocator;
const State = struct {
    n: usize = 2,
    pos: usize = 0,
    cap: usize = 64,
    poisoned: bool = false,
    pub fn layers(s: *@This()) usize {
        return s.n;
    }
    pub fn admit(s: *@This(), rows: usize) !void {
        if (s.poisoned) return error.Poisoned;
        if (rows > s.cap - s.pos) return error.ContextFull;
    }
    pub fn advanced(s: *@This(), tokens: []const u32) !void {
        s.pos += tokens.len;
    }
    pub fn poison(s: *@This()) void {
        s.poisoned = true;
    }
};
const Event = enum { embed, ple, hc_norm, hc_down, hc_activate, hc_up, hc_mix, hc_inject, hc_gates, delta, indexed, writeback, gate, value, swiglu, output, head, routed };
const Ops = struct {
    pub const Tensor = usize;
    events: [128]Event = undefined,
    count: usize = 0,
    fail: ?Event = null,
    skip_final_post_attn: bool = false,
    finished_layers: usize = 0,
    fn event(o: *@This(), e: Event) !Tensor {
        if (o.fail == e) return error.PlantedDeviceFailure;
        o.events[o.count] = e;
        o.count += 1;
        return o.count;
    }
    pub fn embed(o: *@This(), _: []const u32, _: usize, _: usize) !Tensor {
        return o.event(.embed);
    }
    pub fn ple(o: *@This(), i: usize, _: *State, _: []const u32, _: Tensor) !Tensor {
        try std.testing.expectEqual(@as(usize, 0), i);
        return o.event(.ple);
    }
    pub fn hcNorm(o: *@This(), _: usize, _: shared.Boundary, _: Tensor, _: usize, _: f32) !Tensor {
        return o.event(.hc_norm);
    }
    pub fn hcProject(o: *@This(), _: usize, _: shared.Boundary, p: shared.Projection, _: Tensor) !Tensor {
        return o.event(switch (p) {
            .down => .hc_down,
            .up => .hc_up,
            .inject => .hc_inject,
            else => unreachable,
        });
    }
    pub fn hcActivate(o: *@This(), _: Tensor, _: usize) !Tensor {
        return o.event(.hc_activate);
    }
    pub fn hcMix(o: *@This(), _: Tensor, _: Tensor, _: usize) !Tensor {
        return o.event(.hc_mix);
    }
    pub fn hcInjection(o: *@This(), _: Tensor, _: usize) !Tensor {
        return o.event(.hc_gates);
    }
    pub fn delta(o: *@This(), i: usize, _: *State, _: Tensor) !Tensor {
        try std.testing.expectEqual(@as(usize, 0), i);
        return o.event(.delta);
    }
    pub fn indexed(o: *@This(), i: usize, _: *State, _: Tensor) !Tensor {
        try std.testing.expectEqual(@as(usize, 1), i);
        return o.event(.indexed);
    }
    pub fn writeback(o: *@This(), _: Tensor, _: Tensor, _: Tensor) !Tensor {
        return o.event(.writeback);
    }
    pub fn denseProject(o: *@This(), _: usize, p: shared.Projection, _: Tensor) !Tensor {
        return o.event(switch (p) {
            .gate => .gate,
            .value => .value,
            .output => .output,
            else => unreachable,
        });
    }
    pub fn swiglu(o: *@This(), _: Tensor, _: Tensor) !Tensor {
        return o.event(.swiglu);
    }
    pub fn head(o: *@This(), _: Tensor) !Tensor {
        return o.event(.head);
    }
    pub fn routed(o: *@This(), _: usize, _: Tensor) !Tensor {
        return o.event(.routed);
    }
    pub fn skipFinalLayerPostAttention(o: *const @This(), _: usize) bool {
        return o.skip_final_post_attn;
    }
    pub fn finishLayer(o: *@This(), _: Tensor) !void {
        o.finished_layers += 1;
    }
};
test "Qwen4 graph: same shared layer ordering, dense MLP replaces only routed boundary" {
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-dense.json"), &p);
    defer c.deinit();
    var storage: [2]graph.Layer = undefined;
    const ls = try graph.layers(&c, &storage);
    const g = try graph.geometry(&c, ls);
    var state: State = .{};
    var o: Ops = .{};
    _ = try graph.forward(&o, g, &state, &.{ 3, 5, 8 });
    try std.testing.expectEqual(@as(usize, 3), state.pos);
    try std.testing.expect(!state.poisoned);
    const es = o.events[0..o.count];
    try std.testing.expectEqual(Event.embed, es[0]);
    try std.testing.expectEqual(Event.ple, es[1]);
    try std.testing.expectEqual(Event.head, es[es.len - 1]);
    for ([_]Event{ .delta, .indexed, .ple, .head }) |e| try std.testing.expectEqual(@as(usize, 1), std.mem.count(Event, es, &.{e}));
    for ([_]Event{ .gate, .value, .swiglu, .output }) |e| try std.testing.expectEqual(@as(usize, 2), std.mem.count(Event, es, &.{e}));
    try std.testing.expectEqual(@as(usize, 0), std.mem.count(Event, es, &.{.routed}));
    try std.testing.expectEqual(@as(usize, 4), std.mem.count(Event, es, &.{.writeback}));
    try std.testing.expectEqual(@as(usize, 5), std.mem.count(Event, es, &.{.hc_norm}));
    storage[0].feed_forward = .routed;
    storage[1].feed_forward = .routed;
    var routed_ops: Ops = .{};
    var routed_state: State = .{};
    var routed_graph = g;
    routed_graph.layers = &storage;
    _ = try shared.forward(&routed_ops, routed_graph, &routed_state, &.{ 3, 5, 8 });
    try std.testing.expectEqual(@as(usize, 2), std.mem.count(Event, routed_ops.events[0..routed_ops.count], &.{.routed}));
    try std.testing.expectError(error.RoutedQwen4Layer, graph.geometry(&c, &storage));
}
test "Qwen4 graph: malformed state is refused before operations and queued failures poison it" {
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-dense.json"), &p);
    defer c.deinit();
    var storage: [2]graph.Layer = undefined;
    const g = try graph.geometry(&c, try graph.layers(&c, &storage));
    var o: Ops = .{};
    var state: State = .{ .cap = 2 };
    try std.testing.expectError(error.ContextFull, graph.forward(&o, g, &state, &.{ 3, 5, 8 }));
    try std.testing.expectEqual(@as(usize, 0), o.count);
    try std.testing.expectError(error.TokenOutOfRange, graph.forward(&o, g, &state, &.{32}));
    try std.testing.expectEqual(@as(usize, 0), o.count);
    state.n = 1;
    try std.testing.expectError(error.WrongStateLayout, graph.forward(&o, g, &state, &.{3}));
    try std.testing.expectEqual(@as(usize, 0), o.count);
    state = .{};
    o.fail = .swiglu;
    try std.testing.expectError(error.PlantedDeviceFailure, graph.forward(&o, g, &state, &.{3}));
    try std.testing.expect(state.poisoned);
    try std.testing.expectEqual(@as(usize, 0), state.pos);
    const n = o.count;
    try std.testing.expectError(error.Poisoned, graph.forward(&o, g, &state, &.{3}));
    try std.testing.expectEqual(n, o.count);
}

test "Qwen4 graph: verifier plan rebinds on move and reuses only immutable geometry" {
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-dense.json"), &p);
    defer c.deinit();
    var plan: @import("verifier_plan.zig").Plan = .{};
    const first = try plan.geometry(&c);
    var storage: [cfg.max_layers]graph.Layer = undefined;
    try std.testing.expectEqualDeep(try graph.geometry(&c, try graph.layers(&c, &storage)), first);
    try std.testing.expect((try plan.geometry(&c)).layers.ptr == first.layers.ptr);
    var moved = plan;
    const rebound = try moved.geometry(&c);
    try std.testing.expect(rebound.layers.ptr != first.layers.ptr);
    try std.testing.expectEqualDeep(first, rebound);
    var next = c;
    next.experts = 4;
    try std.testing.expectEqual(.routed, (try moved.geometry(&next)).layers[0].feed_forward);
}

test "Qwen4 graph: token staging is allocation free at verifier widths and clears rejected suffixes" {
    const Segment = struct { tokens: []const u32 };
    var plan: @import("verifier_plan.zig").Plan = .{};
    const small = std.testing.failing_allocator;
    const batch = [_]Segment{ .{ .tokens = &.{ 2, 3 } }, .{ .tokens = &.{ 4, 5 } } };
    const tokens = try plan.gather(small, &batch, 4);
    try std.testing.expectEqualSlices(u32, &.{ 2, 3, 4, 5 }, tokens);
    plan.release(small, tokens);
    try std.testing.expectEqualSlices(u32, &.{ 0, 0, 0, 0 }, plan.ids[0..4]);
    try std.testing.expectError(error.WrongTokenCount, plan.gather(small, &batch, 3));
    try std.testing.expectError(error.WrongTokenCount, plan.gather(a, &batch, 129));
    const long: [129]u32 = @splat(9);
    const prefill = try plan.gather(a, &[_]Segment{.{ .tokens = &long }}, long.len);
    defer plan.release(a, prefill);
    try std.testing.expectEqualSlices(u32, &long, prefill);
}

test "Qwen4 graph: skipFinalLayerPostAttention skips last-layer MLP and readout while completing mixer and state advance" {
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-dense.json"), &p);
    defer c.deinit();
    var storage: [2]graph.Layer = undefined;
    const ls = try graph.layers(&c, &storage);
    const g = try graph.geometry(&c, ls);

    var state_full: State = .{};
    var full_ops: Ops = .{ .skip_final_post_attn = false };
    _ = try graph.forward(&full_ops, g, &state_full, &.{ 3, 5, 8 });

    var state_skip: State = .{};
    var skip_ops: Ops = .{ .skip_final_post_attn = true };
    _ = try graph.forward(&skip_ops, g, &state_skip, &.{ 3, 5, 8 });

    try std.testing.expectEqual(state_full.pos, state_skip.pos);
    try std.testing.expect(!state_skip.poisoned);
    try std.testing.expectEqual(g.layers.len, skip_ops.finished_layers);

    const es_full = full_ops.events[0..full_ops.count];
    const es_skip = skip_ops.events[0..skip_ops.count];
    // Every mixer and PLE step still runs identically on all layers, including the final layer.
    for ([_]Event{ .embed, .ple, .delta, .indexed }) |e| {
        try std.testing.expectEqual(std.mem.count(Event, es_full, &.{e}), std.mem.count(Event, es_skip, &.{e}));
    }
    // Layer 0 MLP still runs; final layer MLP (gate, value, swiglu, output) and head are omitted.
    try std.testing.expectEqual(@as(usize, 2), std.mem.count(Event, es_full, &.{.swiglu}));
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(Event, es_skip, &.{.swiglu}));
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(Event, es_skip, &.{.gate}));
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(Event, es_skip, &.{.value}));
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(Event, es_skip, &.{.output}));
    try std.testing.expectEqual(@as(usize, 0), std.mem.count(Event, es_skip, &.{.head}));
    try std.testing.expectEqual(Event.indexed, es_skip[es_skip.len - 1]);

    // Routed MoE final layer skips the routed MLP too.
    const routed_layers = [_]graph.Layer{
        .{ .kind = .linear_attention, .ple = true, .feed_forward = .routed },
        .{ .kind = .indexed_attention, .ple = false, .feed_forward = .routed },
    };
    var routed_g = g;
    routed_g.layers = &routed_layers;
    var r_state: State = .{};
    var r_ops: Ops = .{ .skip_final_post_attn = true };
    _ = try shared.forward(&r_ops, routed_g, &r_state, &.{ 3, 5, 8 });
    try std.testing.expectEqual(@as(usize, 3), r_state.pos);
    try std.testing.expectEqual(@as(usize, 2), r_ops.finished_layers);
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(Event, r_ops.events[0..r_ops.count], &.{.routed}));
    try std.testing.expectEqual(@as(usize, 0), std.mem.count(Event, r_ops.events[0..r_ops.count], &.{.head}));
}
