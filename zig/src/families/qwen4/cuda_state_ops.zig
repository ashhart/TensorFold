//! CUDA recurrent, attention and lexical state launches on the owning stream.
const std = @import("std");
const core = @import("core");
const cfg = @import("config.zig");
pub fn Operations(comptime C: type, comptime Self: type) type {
    const B = Self.Storage;
    const Tensor = @import("arena.zig").Arena(B).Tensor;
    const Scratch = @import("arena.zig").Arena(B);
    const Model = @import("model.zig").Model(B);
    const Attention = @import("cuda_attention.zig").Kernels(C);
    const Pointwise = core.hc_pointwise_cuda_adapter(core.hc_pointwise, C);
    const Ple = @import("cuda_ple.zig").Kernels(C);
    const HcOpt = @import("cuda_hc_opt.zig").HcOpt(C);
    const DecodeGraph = if (@hasDecl(C, "keyed_graph") and @hasDecl(C, "HostBuffer")) @import("cuda_decode_graph.zig").DecodeGraph(C) else void;
    return struct {
        fn view(comptime V: type, t: *const Tensor) !V {
            return .{ .buffer = &t.buffer, .offset = t.offset, .len = try t.bytes() };
        }
        fn raw(comptime V: type, b: *const C.DeviceBuffer) V {
            return .{ .buffer = b, .len = b.len };
        }
        pub fn delta(g: *Self, w: Model.Linear, state: anytype, layer: usize, x: Tensor, y: Tensor, sums: Tensor) !void {
            return deltaStrip(g, w, state, layer, x, y, sums, null);
        }
        pub fn deltaStrip(g: *Self, w: Model.Linear, state: anytype, layer: usize, x: Tensor, y: Tensor, sums: Tensor, strip: ?Tensor) !void {
            const l = state.layout.layers[layer];
            const cs = try state.current(l.conv);
            const split = state.hasFrameRotation();
            const input = if (split) try state.recurrentCurrent(l.recurrent) else try state.current(l.recurrent);
            const out = if (split) try state.recurrentSpare(l.recurrent) else try state.rowSpan(l.recurrent);
            if (split and !state.last_only_run and state.commitsArbitraryPrefix() and x.rows > 1)
                try state.saveGdnProjection(layer, x.rows, .{ .buffer = x.buffer, .offset = x.offset, .len = try x.bytes() });
            const prompt = g.prompt_active;
            const last_only = g.last_state_only and x.rows > 1;
            const p: @import("cuda_gdn.zig").Params = .{ .final_only = prompt, .state_stride = if (split) 0 else null, .rows = x.rows, .keys = g.c.key_heads, .values = g.c.value_heads, .eps = g.c.eps, .gate = if (g.c.gate == .silu) .silu else .sigmoid, .row_stride = if (last_only) 0 else state.layout.state_bytes, .weight_flags = @import("cuda_gdn.zig").weightFlags(w.conv_bf16, w.norm.mid_bf16) };
            const gd = if (prompt) &g.prompt.?.gdn else &g.gdn.?;
            const ranges: [10]@import("core").weight_only.Range = .{
                try g.range(x.buffer, x.offset, try x.bytes()),          try g.range(cs.buffer, cs.offset, cs.len),    try g.range(w.conv, 0, w.conv.len),               try g.range(input.buffer, input.offset, input.len),
                try g.range(w.alog, 0, w.alog.len),                      try g.range(w.dt, 0, w.dt.len),               try g.range(w.norm.buffer, 0, w.norm.buffer.len), try g.range(y.buffer, y.offset, try y.bytes()),
                try g.range(sums.buffer, sums.offset, try sums.bytes()), try g.range(out.buffer, out.offset, out.len),
            };
            const cdest = try state.rowSpan(l.conv);
            if (!prompt and !last_only and x.rows == 1 and try gd.encodeM1Save(g.backend.stream, p, ranges, try g.range(cdest.buffer, cdest.offset, cdest.len))) {} else {
                const tmp = if (strip) |s| try g.range(s.buffer, s.offset, try s.bytes()) else null;
                const wide = if (prompt) g.prompt.?.wide_gdn else null;
                if (!(if (wide != null and tmp != null) try wide.?.encode(g.backend.stream, p, ranges, tmp.?) else false))
                    try gd.encodeStrip(g.backend.stream, p, ranges, last_only, tmp);
                if (last_only) try @import("cuda_gdn.zig").saveConvMode(g.backend, p, cdest, .{ .buffer = x.buffer, .offset = x.offset, .len = try x.bytes() }, cs, last_only) else try g.saveConv(p, cdest, .{ .buffer = x.buffer, .offset = x.offset, .len = try x.bytes() }, cs);
            }
            if (state.metricsEnabled()) state.noteRecurrentKernelStore(try std.math.mul(usize, if (split or last_only) 1 else x.rows, l.recurrent.bytes));
            if (g.trace != null) for (0..x.rows) |r| {
                const conv = try state.row(r, l.conv);
                const recurrent = try state.row(r, l.recurrent);
                try g.note(layer, "linear_attn", "conv_tail", conv, 1, conv.len / 2, .bf16, r);
                try g.note(layer, "linear_attn", "recurrent", recurrent, 1, recurrent.len / 4, .f32, r);
            };
        }
        pub fn indexedImpl(g: *Self, scratch: *Scratch, w: Model.Indexed, state: anytype, layer: usize, x: Tensor, output: ?Tensor) !void {
            var problem: cfg.Problem = .{};
            const geometry = try @import("cuda_attention.zig").Geometry.of(g.c, &problem);
            const dg_on = (DecodeGraph != void) and if (g.decode_graph) |*dg| dg.active and x.rows <= @import("cuda_decode_graph.zig").max_rows else false;
            const plan_start = if (dg_on) @import("cuda_decode_graph.zig").bucketStartRows(state.base_pos, x.rows, state.layout.capacity, geometry.top, geometry.ratio) else state.base_pos;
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
                views[i] = raw(Attention.View, &buffers[i]);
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
            try g.attention.?.encode(g.backend.stream, geometry, p, views);
            const y = output orelse return;
            if (g.trace != null) try @import("cuda_attention.zig").traceIndexed(g, layer, geometry, p, z, state.base_pos, x.rows, y.width, views);
            const attn_out: Tensor = .{ .buffer = views[20].buffer.*, .offset = views[20].offset, .rows = x.rows, .width = y.width, .kind = .bf16 };
            if (!g.prompt_active and try HcOpt.launchWidePointwise(g, attn_out, x, w.qn.buffer.ptr, y, y.width, 1, 1, x.width, 256)) return;
            var from: usize = 0;
            while (from < x.rows) : (from += 128) {
                const chunk = @min(@as(usize, 128), x.rows - from);
                const ao, const xs, const ys = .{ try attn_out.subRows(from, chunk), try x.subRows(from, chunk), try y.subRows(from, chunk) };
                try g.pointwise.?.encode(g.backend.stream, .{ .rows = @intCast(chunk), .hidden = @intCast(y.width), .streams = 1, .op = .output_gate, .round_mid = g.rounding, .gate_stride = @intCast(x.width), .gate_dim = 256 }, .{ try view(Pointwise.View, &ao), try view(Pointwise.View, &xs), raw(Pointwise.View, &w.qn.buffer), try view(Pointwise.View, &ys) });
            }
        }
        pub fn ple(g: *Self, scratch: *Scratch, w: Model.Ple, state: anytype, layer: usize, projections: Tensor, h: Tensor, gated: Tensor, normed: Tensor, cin: Tensor) !void {
            const l = state.layout.layers[layer];
            const tail = try state.current(l.ple);
            const kept = try state.rowSpan(l.ple);
            const last_only = g.last_state_only and h.rows > 1;
            const sums = try scratch.take(h.rows, g.c.streams, .f32);
            const buffers = [_]C.DeviceBuffer{ projections.buffer, h.buffer, w.key_norm.buffer, w.query_norm.buffer, w.conv_norm.buffer, gated.buffer, normed.buffer, sums.buffer, w.conv, tail.buffer, cin.buffer, kept.buffer };
            var views: [12]Ple.View = undefined;
            for (&views, &buffers) |*v, *b| v.* = raw(Ple.View, b);
            for ([_]struct { usize, *const Tensor }{ .{ 0, &projections }, .{ 1, &h }, .{ 5, &gated }, .{ 6, &normed }, .{ 7, &sums }, .{ 10, &cin } }) |it| views[it[0]] = try view(Ple.View, it[1]);
            views[9] = .{ .buffer = &buffers[9], .offset = tail.offset, .len = tail.len };
            views[11] = .{ .buffer = &buffers[11], .offset = kept.offset, .len = kept.len };
            if (g.prompt_active) return g.lexical.?.encodePrompt(g.backend, h.rows, views, state.layout.state_bytes);
            try g.lexical.?.encodeLastOnly(g.backend, h.rows, views, if (last_only) 0 else state.layout.state_bytes, last_only);
        }
    };
}
