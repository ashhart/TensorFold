//! CUDA GDN forward and accepted-prefix replay share the same launch and FP32 recurrence.
const std = @import("std");
pub fn Frames(comptime C: type, comptime Self: type, comptime B: type, comptime Model: type, comptime Tensor: type, comptime Scratch: type) type {
    return struct {
        fn saveConv(g: *Self, p: @import("cuda_gdn.zig").Params, dest: anytype, projection: anytype, prior: anytype) !void {
            const gdn = @import("cuda_gdn.zig");
            const f = g.gdn_save orelse return gdn.saveConvCols(C, g.copy_cols, g.backend, p, dest, projection, prior);
            const z = try gdn.sizes(p);
            const bytes = try gdn.convExtent(p, z.conv_state);
            if (dest.len < bytes or projection.len < z.projection or prior.len < z.conv_state) return error.Qwen4GdnBuffer;
            const d = try g.range(dest.buffer, dest.offset, bytes);
            const x = try g.range(projection.buffer, projection.offset, z.projection);
            const c = try g.range(prior.buffer, prior.offset, z.conv_state);
            const plan = gdn.savePlan(p, z, d, x, c) orelse return gdn.saveConvCols(C, g.copy_cols, g.backend, p, dest, projection, prior);
            var args: C.Args = .{};
            args.add(@as(u64, @intCast(d.address)));
            args.add(@as(u64, @intCast(x.address)));
            args.add(@as(u64, @intCast(c.address)));
            args.add(plan.stride);
            args.add(plan.input_stride);
            args.add(plan.width);
            try C.launch.launch(f, .{ .grid = .{ .x = @intCast(p.rows) }, .block = .{ .x = 1024 } }, g.backend.stream, &args);
        }
        fn encodeGdn(g: *Self, w: Model.Linear, p: @import("cuda_gdn.zig").Params, projection: anytype, conv: anytype, input: anytype, output: anytype, y: Tensor, sums: Tensor) !void {
            try g.gdn.?.encode(g.backend.stream, p, .{
                try g.range(projection.buffer, projection.offset, projection.len),
                try g.range(conv.buffer, conv.offset, conv.len),
                try g.range(w.conv, 0, w.conv.len),
                try g.range(input.buffer, input.offset, input.len),
                try g.range(w.alog, 0, w.alog.len),
                try g.range(w.dt, 0, w.dt.len),
                try g.range(w.norm.buffer, 0, w.norm.buffer.len),
                try g.range(y.buffer, y.offset, try y.bytes()),
                try g.range(sums.buffer, sums.offset, try sums.bytes()),
                try g.range(output.buffer, output.offset, output.len),
            });
        }
        pub fn delta(g: *Self, w: Model.Linear, state: anytype, layer: usize, x: Tensor, y: Tensor, sums: Tensor) !void {
            const l = state.layout.layers[layer];
            const cs = try state.current(l.conv);
            const split = state.hasFrameRotation();
            if (split and g.trace != null and !state.last_only_run) return error.Qwen4FrameRotationTraceUnsupported;
            const input = if (split) try state.recurrentCurrent(l.recurrent) else try state.current(l.recurrent);
            const out = if (split)
                try state.recurrentSpare(l.recurrent)
            else
                try state.rowSpan(l.recurrent);
            const p: @import("cuda_gdn.zig").Params = .{
                .rows = x.rows,
                .keys = g.c.key_heads,
                .values = g.c.value_heads,
                .eps = g.c.eps,
                .gate = if (g.c.gate == .silu) .silu else .sigmoid,
                .row_stride = if (state.last_only_run) 0 else state.layout.state_bytes,
                .state_stride = if (split or state.last_only_run) 0 else null,
                .weight_flags = @import("cuda_gdn.zig").weightFlags(w.conv_bf16, w.norm.mid_bf16),
            };
            if (split and !state.last_only_run and state.commitsArbitraryPrefix() and x.rows > 1)
                try state.saveGdnProjection(layer, x.rows, .{ .buffer = x.buffer, .offset = x.offset, .len = try x.bytes() });
            try encodeGdn(g, w, p, .{ .buffer = x.buffer, .offset = x.offset, .len = try x.bytes() }, cs, input, out, y, sums);
            const stored_rows = if (split or state.last_only_run) @as(usize, 1) else x.rows;
            state.noteRecurrentKernelStore(try std.math.mul(usize, stored_rows, l.recurrent.bytes));
            const projection: @import("state.zig").State(B).View = .{ .buffer = x.buffer, .offset = x.offset, .len = try x.bytes() };
            if (state.last_only_run) {
                try @import("cuda_gdn.zig").saveConvMode(g.backend, p, try state.rowSpan(l.conv), projection, cs, true);
            } else {
                try saveConv(g, p, try state.rowSpan(l.conv), projection, cs);
            }
            if (g.trace != null) for (0..x.rows) |r| {
                const conv = try state.row(r, l.conv);
                try g.note(layer, "linear_attn", "conv_tail", conv, 1, conv.len / 2, .bf16, r);
                if (split or state.last_only_run) {
                    const prefix: @import("state.zig").State(B).View = if (!split or state.last_only_run)
                        .{ .buffer = x.buffer, .offset = x.offset, .len = (r + 1) * x.width * 2 }
                    else
                        try state.gdnProjection(layer, r + 1);
                    var trace_params = p;
                    trace_params.rows = r + 1;
                    try encodeGdn(g, w, trace_params, prefix, cs, input, out, y, sums);
                    const recurrent = if (split) try state.recurrentSpare(l.recurrent) else try state.row(0, l.recurrent);
                    try g.note(layer, "linear_attn", "recurrent", recurrent, 1, recurrent.len / 4, .f32, r);
                } else {
                    const recurrent = try state.row(r, l.recurrent);
                    try g.note(layer, "linear_attn", "recurrent", recurrent, 1, recurrent.len / 4, .f32, r);
                }
            };
        }
        pub fn prepareRecurrent(g: *Self, model: *const Model, state: anytype, count: usize, scratch: *Scratch) !void {
            if (!state.hasFrameRotation() or state.frameRotation().?.recurrent_bytes == 0 or count == 0) return;
            if (count > state.rows) return error.Qwen4StatePhase;
            if (count == state.rows) {
                try state.prepareRecurrentCommit(count);
                return;
            }
            if (state.last_only_run) return error.Qwen4StatePhase;
            try state.validateGdnProjections(count);
            const mark = scratch.used;
            defer scratch.rewind(mark) catch unreachable;
            const width = g.c.valueWidth();
            const output = try scratch.take(count, width, .bf16);
            const sums = try scratch.take(count, width / 32, .f32);
            for (model.layers[0..state.layout.count], 0..) |layer, i| switch (layer.mixer) {
                .linear => |w| {
                    const slots = state.layout.layers[i];
                    const projection = try state.gdnProjection(i, count);
                    const conv = try state.current(slots.conv);
                    const input = try state.recurrentCurrent(slots.recurrent);
                    const spare = try state.recurrentSpare(slots.recurrent);
                    const p: @import("cuda_gdn.zig").Params = .{
                        .rows = count,
                        .keys = g.c.key_heads,
                        .values = g.c.value_heads,
                        .eps = g.c.eps,
                        .gate = if (g.c.gate == .silu) .silu else .sigmoid,
                        .row_stride = state.layout.state_bytes,
                        .state_stride = 0,
                        .weight_flags = @import("cuda_gdn.zig").weightFlags(w.conv_bf16, w.norm.mid_bf16),
                    };
                    try encodeGdn(g, w, p, projection, conv, input, spare, output, sums);
                    state.noteRecurrentKernelStore(slots.recurrent.bytes);
                    state.noteRecurrentReplay(state.rows, count);
                },
                .indexed => {},
            };
            try state.prepareRecurrentCommit(count);
        }
    };
}
