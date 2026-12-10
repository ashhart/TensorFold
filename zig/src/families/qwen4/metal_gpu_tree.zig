//! Tree-verify QSA dispatch and KV/index compaction helpers for Qwen4 Metal GPU.
const std = @import("std");
const core = @import("core");

pub fn encodeIndexedTree(
    g: anytype,
    comptime Pointwise: type,
    k: anytype,
    w: anytype,
    p: anytype,
    v: anytype,
    cache_pipe: anytype,
    merge_pipe: anytype,
    gated_view: anytype,
    fuse_gate: bool,
    x: anytype,
    y: anytype,
    tree: anytype,
) !void {
    try k.encodeTree(g.backend.commands.?, p, v, cache_pipe, merge_pipe, gated_view, @intFromBool(g.rounding == .hf), tree);
    if (!fuse_gate) {
        const pt: core.hc_pointwise.Params = .{ .rows = @intCast(x.rows), .hidden = @intCast(y.width), .streams = 1, .op = .output_gate, .round_mid = g.rounding, .gate_stride = @intCast(x.width), .gate_dim = 256 };
        try g.pointwise.?.encode(
            try g.encoder(),
            pt,
            .{
                .{ .buffer = v[17].buffer, .offset = v[17].offset, .len = v[17].len },
                .{ .buffer = x.buffer, .offset = x.offset, .len = try x.bytes() },
                @as(Pointwise.View, .{ .buffer = w.qn.buffer, .len = w.qn.buffer.length() }),
                .{ .buffer = y.buffer, .offset = y.offset, .len = try y.bytes() },
            },
        );
    }
}

pub fn compactTreeKeep(g: anytype, comptime Attention: type, model: anytype, state: anytype, path: []const u32) !void {
    if (path.len == 0) return;
    const c = g.c;
    const base = state.base_pos;
    var need_compact = false;
    for (path, 0..) |row_idx, k| {
        if (row_idx != k) {
            need_compact = true;
            break;
        }
    }
    const first_pool = base / c.index_ratio;
    const new_blocks = (base + path.len) / c.index_ratio - first_pool;
    if (!need_compact and new_blocks == 0) return;
    const kv_row = c.kv_heads * c.head_dim * 2;
    const ik_row = c.index_dim * 2;
    try g.begin();
    errdefer g.discard();
    const session = g.backend.commands orelse return error.Qwen4CommandSessionMissing;
    if (need_compact) {
        // Ascending k guarantees dst (base + k) <= src (base + path[k]) with strictly increasing path[k].
        for (path, 0..) |row_idx, k| {
            if (row_idx == k) continue;
            for (0..state.layout.count) |slot_idx| {
                const l = state.layout.layers[slot_idx];
                if (l.key.bytes == 0) continue;
                const kv_k = try state.kv(l.key);
                const kv_v = try state.kv(l.value);
                const kv_ik = try state.kv(l.index);
                try session.copy(kv_k.buffer, kv_k.offset + (base + k) * kv_row, kv_k.buffer, kv_k.offset + (base + row_idx) * kv_row, kv_row);
                try session.copy(kv_v.buffer, kv_v.offset + (base + k) * kv_row, kv_v.buffer, kv_v.offset + (base + row_idx) * kv_row, kv_row);
                try session.copy(kv_ik.buffer, kv_ik.offset + (base + k) * ik_row, kv_ik.buffer, kv_ik.offset + (base + row_idx) * ik_row, ik_row);
            }
        }
    }
    if (new_blocks > 0) {
        const attn = &g.attention.?;
        for (0..state.layout.count) |slot_idx| {
            const l = state.layout.layers[slot_idx];
            if (l.key.bytes == 0) continue;
            const phys_layer = if (slot_idx < model.layers.len) slot_idx else continue;
            const w_idx = switch (model.layers[phys_layer].mixer) {
                .indexed => |idx| idx,
                else => continue,
            };
            const kv_ik = try state.kv(l.index);
            const kv_pool = try state.kv(l.pooled);
            try attn.encodePoolRange(
                session,
                @as(Attention.View, .{ .buffer = kv_ik.buffer, .offset = kv_ik.offset, .len = kv_ik.len }),
                @as(Attention.View, .{ .buffer = w_idx.ikn.buffer, .len = w_idx.ikn.buffer.length() }),
                @as(Attention.View, .{ .buffer = g.rope.?, .len = g.rope.?.length() }),
                @as(Attention.View, .{ .buffer = kv_pool.buffer, .offset = kv_pool.offset, .len = kv_pool.len }),
                first_pool,
                new_blocks,
                c.eps,
            );
        }
    }
    try g.submit();
}
