//! Tree-verify QSA dispatch, opt-in loading, readiness and KV/index compaction for the Qwen4 Metal GPU.
const std = @import("std");
const core = @import("core");

pub fn encodeIndexedTree(
    g: anytype,
    comptime Pointwise: type,
    k: anytype,
    w: anytype,
    state: anytype,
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
    // Vision keeps its M-RoPE chain path: tree rows use scalar start + depth positions.
    if (comptime @hasField(@TypeOf(state.*), "vision")) if (state.vision != null) return error.Qwen4TreeVision;
    if (g.trace != null) return error.Qwen4TreeUnsupported;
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

/// TF_QWEN4_TREE=1 only: compiles the tree GDN, PLE and QSA pipelines; without it no tree pipeline exists.
pub fn enableTree(g: anytype, a: std.mem.Allocator) void {
    if (g.gdn) |*k| k.loadTree(a);
    if (g.lexical) |*k| k.loadTree(a);
    if (g.attention) |*k| k.loadTree(a);
}

/// Trees run only where plain decode takes the same reduction bodies: no fast GDN rows, no NAX attention, no trace.
pub fn treeReady(g: anytype) bool {
    const gdn = g.gdn orelse return false;
    const ple = g.lexical orelse return false;
    const attn = g.attention orelse return false;
    if (gdn.pipe_tree == null or ple.conv_tree == null or attn.tree.select_tree == null or attn.tree.parts_tree == null) return false;
    if (gdn.fast_r1 != null or gdn.fast_step != null) return false;
    if (attn.flash_nax != null or attn.sparse_nax != null or attn.idx_scores_nax != null) return false;
    return g.trace == null;
}

/// Moves a kept non-prefix path's K, V and index-key rows down to base + i; admitted trees complete no index block.
pub fn compactTreeKeep(g: anytype, state: anytype, path: []const u32) !void {
    if (path.len == 0) return;
    const c = g.c;
    const base = state.base_pos;
    if ((base + path.len) / c.index_ratio != base / c.index_ratio) return error.Qwen4TreeUnsupported;
    var prefix = true;
    for (path, 0..) |row_idx, i| prefix = prefix and row_idx == i;
    if (prefix) return;
    const kv_row = c.kv_heads * c.head_dim * 2;
    const ik_row = c.index_dim * 2;
    const session = g.backend.commands orelse return error.Qwen4CommandSessionMissing;
    const own = session.active == null;
    if (own) try g.begin();
    errdefer if (own) g.discard();
    // Ascending i with strictly increasing path[i] keeps every destination at or below its source.
    for (path, 0..) |row_idx, i| {
        if (row_idx == i) continue;
        for (0..state.layout.count) |slot_idx| {
            const l = state.layout.layers[slot_idx];
            if (l.key.bytes == 0) continue;
            const kv_k = try state.kv(l.key);
            const kv_v = try state.kv(l.value);
            const kv_ik = try state.kv(l.index);
            try session.copy(kv_k.buffer, kv_k.offset + (base + i) * kv_row, kv_k.buffer, kv_k.offset + (base + row_idx) * kv_row, kv_row);
            try session.copy(kv_v.buffer, kv_v.offset + (base + i) * kv_row, kv_v.buffer, kv_v.offset + (base + row_idx) * kv_row, kv_row);
            try session.copy(kv_ik.buffer, kv_ik.offset + (base + i) * ik_row, kv_ik.buffer, kv_ik.offset + (base + row_idx) * ik_row, ik_row);
        }
    }
    if (own) try g.submit();
}
