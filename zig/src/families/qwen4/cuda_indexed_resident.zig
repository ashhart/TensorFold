//! Resident indexed attention with its existing decode-graph plan and trace path.
const std = @import("std");
const cfg = @import("config.zig");
const core = @import("core");
fn view(comptime V: type, t: anytype) !V {
    return .{ .buffer = &t.buffer, .offset = t.offset, .len = try t.bytes() };
}
fn raw(comptime C: type, comptime V: type, b: *const C.DeviceBuffer) V {
    return .{ .buffer = b, .len = b.len };
}
pub fn indexed(comptime C: type, comptime DecodeGraph: type, g: anytype, scratch: anytype, w: anytype, state: anytype, layer: usize, x: anytype, output: ?@TypeOf(x)) !void {
    const B = @TypeOf(g.*).Storage;
    const Tensor = @TypeOf(x);
    const Attention = @import("cuda_attention.zig").Kernels(C);
    const Pointwise = core.hc_pointwise_cuda_adapter(core.hc_pointwise, C);
    var problem: cfg.Problem = .{};
    const geometry = try @import("cuda_attention.zig").Geometry.of(g.c, &problem);
    const dg_on = (DecodeGraph != void) and if (g.decode_graph) |*dg| dg.active and x.rows == 1 else false;
    const plan_start = if (dg_on) @import("cuda_decode_graph.zig").bucketStart(state.base_pos, state.layout.capacity, geometry.top, geometry.ratio) else state.base_pos;
    const p: @import("cuda_attention.zig").Call = .{ .rows = x.rows, .start = plan_start, .capacity = state.layout.capacity, .eps = g.c.eps, .gate = false, .cache_only = output == null, .phase_scratch = true, .retain_scratch = g.trace != null };
    const z = try @import("cuda_attention.zig").sizes(geometry, p);
    const l = state.layout.layers[layer];
    const mark = scratch.used;
    defer scratch.rewind(mark) catch unreachable;
    var buffers: [23]C.DeviceBuffer = undefined;
    var views: [23]Attention.View = undefined;
    const layout = try @import("cuda_scratch.zig").layout(z, p);
    const workspace = try scratch.take(1, (try std.math.add(usize, layout.stats.peak, 3)) / 4, .f32);
    for (@import("cuda_scratch.zig").transient, layout.offsets, layout.requests) |i, offset, request| {
        buffers[i] = workspace.buffer;
        views[i] = .{ .buffer = &buffers[i], .offset = workspace.offset + offset, .len = request.bytes };
    }
    buffers[0] = x.buffer;
    views[0] = try view(Attention.View, &x);
    for ([_]C.DeviceBuffer{ w.qn.buffer, w.kn.buffer, w.iqn.buffer, w.ikn.buffer, g.rope.? }, 2..) |buf, i| {
        buffers[i] = buf;
        views[i] = raw(C, Attention.View, &buffers[i]);
    }
    const kv = [_]@import("state.zig").State(B).View{ try state.kv(l.key), try state.kv(l.value), try state.kv(l.index), try state.kv(l.pooled) };
    for (kv, [_]usize{ 8, 9, 11, 12 }) |span, i| {
        buffers[i] = span.buffer;
        views[i] = .{ .buffer = &buffers[i], .offset = span.offset, .len = span.len };
    }
    if (dg_on) {
        buffers[1] = g.decode_graph.?.d_pos;
        views[1] = .{ .buffer = &buffers[1], .offset = 0, .len = 4 };
    } else {
        const start: i32 = @intCast(state.base_pos);
        try g.backend.write(buffers[1], views[1].offset, std.mem.asBytes(&start));
    }
    try g.attention.?.encode(g.backend.stream, geometry, p, views, null);
    const y = output orelse return;
    if (g.trace != null) try @import("cuda_attention.zig").traceIndexed(g, layer, geometry, p, z, state.base_pos, x.rows, y.width, views);
    const attn_out: Tensor = .{ .buffer = views[20].buffer.*, .offset = views[20].offset, .rows = x.rows, .width = y.width, .kind = .bf16 };
    var from: usize = 0;
    while (from < x.rows) : (from += 128) {
        const chunk = @min(@as(usize, 128), x.rows - from);
        const ao, const xs, const ys = .{ try attn_out.subRows(from, chunk), try x.subRows(from, chunk), try y.subRows(from, chunk) };
        try g.pointwise.?.encode(g.backend.stream, .{ .rows = @intCast(chunk), .hidden = @intCast(y.width), .streams = 1, .op = .output_gate, .round_mid = g.rounding, .gate_stride = @intCast(x.width), .gate_dim = 256 }, .{ try view(Pointwise.View, &ao), try view(Pointwise.View, &xs), raw(C, Pointwise.View, &w.qn.buffer), try view(Pointwise.View, &ys) });
    }
}
