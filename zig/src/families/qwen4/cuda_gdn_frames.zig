//! CUDA GDN forward and accepted-prefix replay share the same launch and FP32 recurrence.
const std = @import("std");
pub fn Frames(comptime C: type, comptime Self: type, comptime B: type, comptime Model: type, comptime Tensor: type, comptime Scratch: type) type {
    return struct {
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
