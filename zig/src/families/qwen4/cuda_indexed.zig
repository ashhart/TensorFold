//! Indexed attention dispatch and the resident or paged cache view assembly.
const std = @import("std");
const cfg = @import("config.zig");
const core = @import("core");
fn view(comptime V: type, t: anytype) !V {
    return .{ .buffer = &t.buffer, .offset = t.offset, .len = try t.bytes() };
}
fn raw(comptime C: type, comptime V: type, b: *const C.DeviceBuffer) V {
    return .{ .buffer = b, .len = b.len };
}
pub fn indexed(comptime C: type, g: anytype, scratch: anytype, w: anytype, state: anytype, layer: usize, x: anytype, output: ?@TypeOf(x)) !void {
    if (output == null and state.kvPages() != null) return error.Qwen4PagedCacheOnlyUnsupported;
    const B = @TypeOf(g.*).Storage;
    const Tensor = @TypeOf(x);
    const Attention = @import("cuda_attention.zig").Kernels(C);
    const Pointwise = core.hc_pointwise_cuda_adapter(core.hc_pointwise, C);
    var problem: cfg.Problem = .{};
    const geometry = try @import("cuda_attention.zig").Geometry.of(g.c, &problem);
    const p: @import("cuda_attention.zig").Call = .{ .rows = x.rows, .start = state.base_pos, .capacity = state.layout.capacity, .eps = g.c.eps, .gate = false, .cache_only = output == null, .phase_scratch = true, .retain_scratch = g.trace != null };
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
    buffers[2] = w.qn.buffer;
    buffers[3] = w.kn.buffer;
    buffers[4] = w.iqn.buffer;
    buffers[5] = w.ikn.buffer;
    buffers[6] = g.rope.?;
    for (2..7) |i| views[i] = raw(C, Attention.View, &buffers[i]);
    const paged = state.kvPages();
    var page_arg: ?@import("cuda_attention.zig").Pg = null;
    if (paged) |page| {
        const owner = state.paged orelse return error.Qwen4AttentionPages;
        const live_end = try std.math.add(usize, state.base_pos, x.rows);
        const live_pages = page.layout.pages(@intCast(live_end));
        if (owner.pages.ids(owner.lane).len < live_pages) return error.Qwen4PagedUncovered;
        const covered = (p.capacity + page.layout.page_tokens - 1) / page.layout.page_tokens;
        const table_need = try std.math.mul(usize, covered, @sizeOf(u32));
        if (table_need > page.table_bytes or page.table_offset > page.table.len or page.table_bytes > page.table.len - page.table_offset) return error.Qwen4AttentionPages;
        if (layer >= page.layout.component_layers.len) return error.Qwen4AttentionPages;
        const segments = page.layout.component_layers[layer];
        const cache = [_]@TypeOf(segments.key){ segments.key, segments.value, segments.index, segments.pooled };
        const indices = [_]usize{ 8, 9, 11, 12 };
        const arena_bytes = std.math.cast(usize, page.page_bytes) orelse return error.Qwen4AttentionPages;
        for (cache, indices) |segment, i| {
            if (!segment.present()) return error.Qwen4AttentionPages;
            const segment_bytes = try std.math.mul(usize, segment.rows, segment.row_bytes);
            if (segment.offset > arena_bytes or segment_bytes > arena_bytes - segment.offset) return error.Qwen4AttentionPages;
            buffers[i] = page.arena;
            views[i] = .{ .buffer = &buffers[i], .offset = segment.offset, .len = segment_bytes };
        }
        const table_ptr = try std.math.add(usize, @intCast(page.table.ptr), page.table_offset);
        page_arg = .{ .pt = @intCast(table_ptr), .ps = @intCast(page.page_bytes / 2), .ptok = @intCast(page.layout.page_tokens) };
    } else {
        const kv = [_]@import("state.zig").State(B).View{ try state.kv(l.key), try state.kv(l.value), try state.kv(l.index), try state.kv(l.pooled) };
        for (kv, [_]usize{ 8, 9, 11, 12 }) |span, i| {
            buffers[i] = span.buffer;
            views[i] = .{ .buffer = &buffers[i], .offset = span.offset, .len = span.len };
        }
    }
    const start: i32 = @intCast(state.base_pos);
    try g.backend.write(buffers[1], views[1].offset, std.mem.asBytes(&start));
    try g.attention.?.encode(g.backend.stream, geometry, p, views, page_arg);
    const y = output orelse return;
    if (g.trace != null) {
        try g.note(layer, "self_attn", "rotary_frequencies", views[6], 1, @max(@as(usize, 1), g.c.rotary / 2), .f32, 0);
        try g.note(layer, "self_attn", "position_base", views[1], 1, 1, .i32, 0);
        try g.note(layer, "self_attn", "query", views[7], x.rows, g.c.heads * 256, .bf16, state.base_pos);
        if (paged) |page| {
            for (0..x.rows) |r| {
                const row = state.base_pos + r;
                const key_at = try state.paged.?.pages.address(page.lane, layer, .key, row);
                const value_at = try state.paged.?.pages.address(page.lane, layer, .value, row);
                try g.note(layer, "self_attn", "key", .{ .buffer = &buffers[8], .offset = key_at.offset, .len = key_at.bytes }, 1, g.c.kv_heads * 256, .bf16, row);
                try g.note(layer, "self_attn", "value", .{ .buffer = &buffers[9], .offset = value_at.offset, .len = value_at.bytes }, 1, g.c.kv_heads * 256, .bf16, row);
            }
        } else {
            var key = views[8];
            key.offset += state.base_pos * g.c.kv_heads * 256 * 2;
            try g.note(layer, "self_attn", "key", key, x.rows, g.c.kv_heads * 256, .bf16, state.base_pos);
            var value = views[9];
            value.offset += state.base_pos * g.c.kv_heads * 256 * 2;
            try g.note(layer, "self_attn", "value", value, x.rows, g.c.kv_heads * 256, .bf16, state.base_pos);
        }
        try g.note(layer, "self_attn", "index_query", views[10], x.rows, g.c.index_heads * g.c.index_dim, .bf16, state.base_pos);
        const plan = try @import("attention_plan.zig").Plan.init(geometry, p);
        const id_width = try geometry.ids();
        for (0..x.rows) |r| {
            const row = state.base_pos + r;
            if (paged) |page| {
                const address = try state.paged.?.pages.address(page.lane, layer, .index, row);
                try g.note(layer, "self_attn", "index_key", .{ .buffer = &buffers[11], .offset = address.offset, .len = address.bytes }, 1, g.c.index_dim, .bf16, row);
            } else {
                var index = views[11];
                index.offset += row * g.c.index_dim * 2;
                try g.note(layer, "self_attn", "index_key", index, 1, g.c.index_dim, .bf16, row);
            }
        }
        for (0..plan.pool_count) |i| {
            const row = plan.first_pool + i;
            if (paged) |page| {
                const address = try state.paged.?.pages.address(page.lane, layer, .pooled, row);
                try g.note(layer, "self_attn", "pooled", .{ .buffer = &buffers[12], .offset = address.offset, .len = address.bytes }, 1, g.c.index_dim, .bf16, (row + 1) * g.c.index_ratio - 1);
            } else {
                var pooled = views[12];
                pooled.offset += row * g.c.index_dim * 2;
                try g.note(layer, "self_attn", "pooled", pooled, 1, g.c.index_dim, .bf16, (row + 1) * g.c.index_ratio - 1);
            }
        }
        for (0..x.rows) |r| if (plan.needs_scores and plan.sparse[r] != 0) {
            var scores = views[13];
            scores.offset += r * z.score_stride * 4;
            const position = state.base_pos + r;
            try g.note(layer, "self_attn", "scores", scores, 1, @intCast(plan.complete[r]), .f32, position);
            var ids = views[14];
            ids.offset += r * id_width * 4;
            try g.note(layer, "self_attn", "selected_ids", ids, 1, @intCast(plan.keys[r]), .i32, position);
        };
        try g.note(layer, "self_attn", "parts_output", views[17], x.rows, g.c.heads * z.chunks * 256, .f32, state.base_pos);
        try g.note(layer, "self_attn", "parts_max", views[18], x.rows, g.c.heads * z.chunks, .f32, state.base_pos);
        try g.note(layer, "self_attn", "parts_denominator", views[19], x.rows, g.c.heads * z.chunks, .f32, state.base_pos);
        try g.note(layer, "self_attn", "attention", views[20], x.rows, y.width, .bf16, state.base_pos);
    }
    const attn_out: Tensor = .{ .buffer = views[20].buffer.*, .offset = views[20].offset, .rows = x.rows, .width = y.width, .kind = .bf16 };
    var from: usize = 0;
    while (from < x.rows) : (from += 128) {
        const chunk = @min(@as(usize, 128), x.rows - from);
        const ao = try attn_out.subRows(from, chunk);
        const xs = try x.subRows(from, chunk);
        const ys = try y.subRows(from, chunk);
        try g.pointwise.?.encode(g.backend.stream, .{ .rows = @intCast(chunk), .hidden = @intCast(y.width), .streams = 1, .op = .output_gate, .round_mid = g.rounding, .gate_stride = @intCast(x.width), .gate_dim = 256 }, .{ try view(Pointwise.View, &ao), try view(Pointwise.View, &xs), raw(C, Pointwise.View, &w.qn.buffer), try view(Pointwise.View, &ys) });
    }
}
