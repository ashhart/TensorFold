//! Host receipts for the production Slice 2 owner and bridge; GPU arithmetic remains a device gate.
const std = @import("std");
const t = std.testing;
const M = @import("metal_tfq6_slice2_test_metal.zig");
const S = @import("metal_tfq6_slice2.zig").State(M);
const plan = @import("metal_tfq6_slice2_plan.zig");
const Ex = @import("metal_tfq6.zig").Experts(M);
const Layer = @import("metal_tfq6_layout.zig").Layer(M);
const Tensor = @import("arena.zig").Arena(struct {
    pub const Buffer = M.Buffer;
}).Tensor;
var memory: [2 << 20]u8 = undefined;
fn tensor(rows: usize, width: usize, kind: @import("arena.zig").Kind) Tensor {
    return .{ .buffer = .{ .bytes = &memory }, .offset = 64, .rows = @intCast(rows), .width = @intCast(width), .kind = kind, .allocation_bytes = rows * width * kind.bytes() };
}
const Gpu = struct { c: struct { hidden: usize = 2048, intermediate: usize = 512 } = .{}, backend: struct { commands: ?*M.Session } };
fn layer() Layer {
    return .{ .mapping = undefined, .sidecar = .{ .bytes = &memory }, .descs = .{ .bytes = &memory }, .scales_offset = 128, .vectors_offset = 256, .words_offset = 512 };
}
fn expert(s: *S, layers: []Layer) Ex {
    var ex: Ex = .{ .a = t.allocator, .io = t.io, .tiles = s.tiles, .slots = s.slots, .layers = layers, .pipes = undefined, .rows = 128, .waiting = .{ .slice2 = s } };
    for (&ex.pipes, 0..) |*p, i| p.* = .{ .id = 80 + i };
    return ex;
}
fn weights() S.RouterWeights {
    return .{ .w_router = .{ .bytes = &memory }, .w_router_off = 64, .w_shared = .{ .bytes = &memory }, .w_shared_off = 64 };
}
fn wbNorm(rows: usize) S.WbNorm {
    const b: M.Buffer = .{ .bytes = &memory };
    _ = rows;
    return .{ .w_route = b, .w_route_off = 64, .sh_gate = b, .sh_gate_off = 64, .h_buf = b, .h_off = 256, .inj_buf = b, .inj_off = 64, .nw_buf = b, .out_buf = b, .out_off = 512, .ss_cur = b, .ss_next = b, .round_mid = true };
}

test "Qwen4 TFP6 load: Slice 2: every pipeline and buffer failure releases all earlier resources" {
    for (0..S.names.len) |i| {
        var backend: M.Backend = .{};
        M.fail_pipe = i;
        try t.expectError(error.PlantedPipelineFailure, S.create(t.allocator, &backend));
        M.fail_pipe = null;
        try t.expectEqual(@as(usize, 0), M.live_buffers);
        try t.expectEqual(@as(usize, 0), M.live_pipes);
        M.short_pipe = i;
        try t.expectError(error.Qwen4Tfq6ThreadLimit, S.create(t.allocator, &backend));
        M.short_pipe = null;
        try t.expectEqual(@as(usize, 0), M.live_pipes);
    }
    for (0..7) |i| {
        var backend: M.Backend = .{ .fail_at = i };
        try t.expectError(error.PlantedAllocationFailure, S.create(t.allocator, &backend));
        try t.expectEqual(@as(usize, 0), M.live_buffers);
        try t.expectEqual(@as(usize, 0), M.live_pipes);
    }
    var failing = std.testing.FailingAllocator.init(t.allocator, .{ .fail_index = 0 });
    var heap_failure_backend: M.Backend = .{};
    try t.expectError(error.OutOfMemory, S.create(failing.allocator(), &heap_failure_backend));
    try t.expectEqual(plan.scratch_bytes, heap_failure_backend.bytes);
    try t.expectEqual(@as(usize, 0), M.live_buffers);
    try t.expectEqual(@as(usize, 0), M.live_pipes);
    var backend: M.Backend = .{};
    const state = try S.create(t.allocator, &backend);
    try t.expectEqual(plan.scratch_bytes, backend.bytes);
    for (state.counts.contents()) |b| try t.expectEqual(@as(u8, 0), b);
    for (state.indirect.contents()) |b| try t.expectEqual(@as(u8, 0), b);
    state.destroy(t.allocator);
    try t.expectEqual(@as(usize, 0), M.live_buffers);
    try t.expectEqual(@as(usize, 0), M.live_pipes);
}

test "Qwen4 TFP6 load: Slice 2: router precedes shared work, correct indirect halves and barriers, owner survives fallback" {
    var backend: M.Backend = .{};
    const state = try S.create(t.allocator, &backend);
    defer state.destroy(t.allocator);
    var layers = [_]Layer{layer()};
    var ex = expert(state, &layers);
    try t.expect(!ex.canFuseRouter(1));
    try t.expect(!ex.canFuseRouter(17));
    var record: M.Record = .{};
    var session: M.Session = .{ .record = &record };
    var g: Gpu = .{ .backend = .{ .commands = &session } };
    for ([_]usize{ 2, 8, 16 }) |rows| {
        record = .{};
        try t.expect(ex.canFuseRouter(rows));
        const x = tensor(rows, 2048, .bf16);
        const shared = tensor(rows, 2048, .bf16);
        try ex.shared(&g, 0, x, tensor(rows, 512, .bf16), shared);
        try t.expectEqual(@as(usize, 0), record.count);
        try ex.forward(&g, 0, x, tensor(rows, 256, .bf16), tensor(rows, 1, .bf16), shared, tensor(rows, 8, .i32), tensor(rows, 8, .bf16), tensor(rows, 4096, .bf16), tensor(rows, 16384, .bf16), tensor(rows, 2048, .bf16));
        try t.expectEqual(@as(usize, 9), record.count);
        const ps = record.passes[0..record.count];
        for (ps, [_]usize{ 84, 5, 0, 0, 1, 2, 2, 3, 85 }) |p, id| try t.expectEqual(id, p.pipe);
        for ([_]usize{ 2, 3, 5, 6 }, [_]usize{ 144, 32, 96, 112 }) |i, at| try t.expectEqual(@as(?usize, at), ps[i].indirect_offset);
        try t.expectEqual(@as(usize, 0), ps[2].bindings[6].offset);
        try t.expectEqual(@as(usize, 2048), ps[3].bindings[6].offset);
        try t.expectEqual(rows * 9, ps[4].grid.height);
        try t.expectEqual(plan.scaleOffset(rows), ps[4].bindings[9].offset);
        try t.expectEqual(ps[2].barrier, ps[3].barrier);
        try t.expect(ps[4].barrier > ps[3].barrier);
        try t.expect(ps[5].barrier > ps[4].barrier);
        try t.expect(ps[7].barrier > ps[6].barrier);
        try t.expect(state.pending == null);
        try t.expect(ex.waiting == .slice2);
    }
    // A wider or single-row pass uses the original shared/projection kernels and keeps its owned state.
    for ([_]usize{ 1, 17 }) |rows| {
        record = .{};
        try ex.shared(&g, 0, tensor(rows, 2048, .bf16), tensor(rows, 512, .bf16), tensor(rows, 2048, .bf16));
        try ex.forward(&g, 0, tensor(rows, 2048, .bf16), tensor(rows, 256, .bf16), tensor(rows, 1, .bf16), tensor(rows, 2048, .bf16), tensor(rows, 8, .i32), tensor(rows, 8, .bf16), tensor(rows, 4096, .bf16), tensor(rows, 16384, .bf16), tensor(rows, 2048, .bf16));
        try t.expectEqual(@as(usize, 8), record.count);
        try t.expect(ex.waiting == .slice2);
    }
}

test "Qwen4 TFP6 load: Slice 2: fused router and Wave 11B bindings, layer-local arguments and pre-dispatch refusals" {
    var backend: M.Backend = .{};
    const state = try S.create(t.allocator, &backend);
    defer state.destroy(t.allocator);
    var layers: [64]Layer = @splat(layer());
    var ex = expert(state, &layers);
    var record: M.Record = .{};
    var session: M.Session = .{ .record = &record };
    var g: Gpu = .{ .backend = .{ .commands = &session } };
    for ([_]usize{ 2, 8, 16 }) |rows| {
        record = .{};
        try t.expect(ex.canFuseRouter(rows));
        const x = tensor(rows, 2048, .bf16);
        try ex.shared(&g, 63, x, tensor(rows, 512, .bf16), x);
        if (rows <= 8) {
            const fused = try ex.forwardWithRouterWbNorm(&g, 63, weights(), x, tensor(rows, 256, .bf16), tensor(rows, 1, .bf16), x, tensor(rows, 8, .i32), tensor(rows, 8, .bf16), tensor(rows, 4096, .bf16), tensor(rows, 16384, .bf16), x, wbNorm(rows));
            try t.expect(fused);
        } else {
            try t.expect(!try ex.forwardWithRouterWbNorm(&g, 63, weights(), x, tensor(rows, 256, .bf16), tensor(rows, 1, .bf16), x, tensor(rows, 8, .i32), tensor(rows, 8, .bf16), tensor(rows, 4096, .bf16), tensor(rows, 16384, .bf16), x, wbNorm(rows)));
        }
        try t.expectEqual(@as(usize, 7), record.count);
        const ps = record.passes[0..record.count];
        try t.expectEqual(@as(usize, if (rows <= 8) 6 else 7), ps[0].pipe);
        try t.expectEqual(@as(usize, 257), ps[0].grid.width);
        try t.expectEqual(@as(usize, 63 * 4), ps[0].bindings[7].offset);
        try t.expectEqual(@as(usize, 63 * 256), ps[0].bindings[11].offset);
        try t.expectEqual(@as(?usize, 63 * 256 + 144), ps[1].indirect_offset);
        if (rows <= 8) {
            try t.expectEqual(@as(usize, 4), ps[6].pipe);
            try t.expectEqual(@as(usize, 288), ps[6].threads.width);
            try t.expectEqual(@as(usize, 14), ps[6].data_index);
            try t.expectEqual(@as(u32, 1), std.mem.bytesToValue(u32, ps[6].data[28..32]));
            try t.expectEqual(@as(usize, 256), ps[6].bindings[8].offset);
            try t.expectEqual(@as(usize, 512), ps[6].bindings[11].offset);
        }
    }
    record = .{};
    const x = tensor(8, 2048, .bf16);
    const route = @import("metal_experts.zig").Route{ .rows = 8, .width = 256, .top = 8, .logits = 2048, .picks = 64, .weights = 64 };
    try t.expectError(error.Qwen4RouterShape, state.run(&g, 0, layers[0], ex.pipes[4], route, null, null, x, tensor(8, 256, .bf16), tensor(8, 1, .bf16), x, tensor(8, 8, .i32), tensor(8, 8, .bf16), tensor(8, 16384, .bf16)));
    state.pending = .{ .layer = 0, .rows = 8, .out = x.buffer, .offset = x.offset, .x = x.buffer, .x_offset = x.offset };
    var bad = wbNorm(8);
    bad.ss_next = .{ .bytes = memory[0..124] };
    try t.expectError(error.Qwen4RouterShape, state.run(&g, 0, layers[0], ex.pipes[4], route, weights(), bad, x, tensor(8, 256, .bf16), tensor(8, 1, .bf16), x, tensor(8, 8, .i32), tensor(8, 8, .bf16), tensor(8, 16384, .bf16)));
    var bad_weights = weights();
    bad_weights.w_router_off = 1;
    try t.expectError(error.Qwen4RouterShape, state.run(&g, 0, layers[0], ex.pipes[4], route, bad_weights, null, x, tensor(8, 256, .bf16), tensor(8, 1, .bf16), x, tensor(8, 8, .i32), tensor(8, 8, .bf16), tensor(8, 16384, .bf16)));
    try t.expectEqual(@as(usize, 0), record.count);
    try t.expect(state.pending != null);
    state.pending.?.x_offset += 8;
    try t.expectError(error.Qwen4RouterShape, state.run(&g, 0, layers[0], ex.pipes[4], route, null, null, x, tensor(8, 256, .bf16), tensor(8, 1, .bf16), x, tensor(8, 8, .i32), tensor(8, 8, .bf16), tensor(8, 16384, .bf16)));
    try t.expectEqual(@as(usize, 0), record.count);
    try t.expectError(error.Qwen4Slice2Unsupported, S.validateWb(wbNorm(16), 16));
}
