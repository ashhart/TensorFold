//! Multi-stream batched Metal dispatch helpers for Qwen4 GDN, QSA, and PLE (2..64 concurrent streams).
const std = @import("std");
const gdn_mod = @import("metal_gdn.zig");
const ple_mod = @import("metal_ple.zig");
const qsa_batch = @import("metal_attention_batch.zig");

fn addRes(comptime Id: type, list: *[384]Id, n: *usize, id: Id) void {
    if (std.mem.indexOfScalar(Id, list[0..n.*], id) == null and n.* < list.len) {
        list[n.*] = id;
        n.* += 1;
    }
}

/// Batched multi-stream GDN recurrence + RMSNorm/gate in 2 dispatches (2..64 streams, 0-ULP exact).
pub fn deltaBatch(g: anytype, w: anytype, segments: anytype, layer: usize, x: anytype, y: anytype) !bool {
    const M = @TypeOf(g.*).Metal;
    if (comptime !(@hasDecl(M.ComputeEncoder, "useResources") and @hasField(M.Buffer, "id"))) return false;
    const B = segments.len;
    if (B < 2 or B > 64 or g.trace != null) return false;
    const k = if (g.gdn) |*gv| gv else return false;
    var slots: [64]gdn_mod.BatchSlot = undefined;
    var res_ids: [384]M.objc.Id = undefined;
    var n_ids: usize = 0;
    var all_single = true;
    var row_off: usize = 0;
    const stride = segments[0].state.layout.state_bytes;
    for (segments, 0..) |seg, i| {
        const rows = seg.tokens.len;
        if (rows == 0 or rows > 16 or seg.state.layout.state_bytes != stride) return false;
        if (rows > 1) all_single = false;
        const l = seg.state.layout.layers[layer];
        const cs = try seg.state.current(l.conv);
        const s = try seg.state.current(l.recurrent);
        const cso = try seg.state.rowSpan(l.conv);
        const so = try seg.state.rowSpan(l.recurrent);
        slots[i] = .{
            .cs = cs.buffer.gpuAddress() + cs.offset,
            .s = s.buffer.gpuAddress() + s.offset,
            .cso = cso.buffer.gpuAddress() + cso.offset,
            .so = so.buffer.gpuAddress() + so.offset,
            .row0 = @intCast(row_off),
            .rows = @intCast(rows),
        };
        row_off += rows;
        for ([_]M.objc.Id{ cs.buffer.id, s.buffer.id, cso.buffer.id, so.buffer.id }) |bid| {
            addRes(M.objc.Id, &res_ids, &n_ids, bid);
        }
    }
    const p: @import("cuda_gdn.zig").Params = .{
        .rows = row_off,
        .keys = g.c.key_heads,
        .values = g.c.value_heads,
        .eps = g.c.eps,
        .gate = if (g.c.gate == .silu) .silu else .sigmoid,
        .row_stride = stride,
        .weight_flags = @import("cuda_gdn.zig").weightFlags(w.conv_bf16, w.norm.mid_bf16),
    };
    return k.encodeBatch(try g.encoder(), p, .{
        .{ .buffer = x.buffer, .offset = x.offset, .len = try x.bytes() },
        .{ .buffer = w.conv, .len = w.conv.length() },
        .{ .buffer = w.alog, .len = w.alog.length() },
        .{ .buffer = w.dt, .len = w.dt.length() },
        .{ .buffer = w.norm.buffer, .len = w.norm.buffer.length() },
        .{ .buffer = y.buffer, .offset = y.offset, .len = try y.bytes() },
    }, slots[0..B], res_ids[0..n_ids], all_single);
}

/// Batched multi-stream QSA prep+cache and in-TG 16-part attention (2..64 streams, 0-ULP exact).
pub fn indexedBatch(g: anytype, scratch: anytype, w: anytype, segments: anytype, layer: usize, x: anytype, y: anytype) !bool {
    const G = @TypeOf(g.*);
    const M = G.Metal;
    const Attention = @import("metal_attention.zig").Kernels(M);
    const Scratch = @TypeOf(scratch.*);
    return qsa_batch.encodeBatch(M, Attention, Scratch, g, scratch, w, segments, layer, x, y);
}

/// Batched multi-stream PLE gate + conv in 2 total dispatches (2..64 streams, 0-ULP exact).
pub fn pleBatch(g: anytype, w: anytype, segments: anytype, layer: usize, projections: anytype, h: anytype, gated: anytype, normed: anytype) !bool {
    const M = @TypeOf(g.*).Metal;
    if (comptime !(@hasDecl(M.ComputeEncoder, "useResources") and @hasField(M.Buffer, "id"))) return false;
    const B = segments.len;
    if (B < 2 or B > 64 or g.trace != null) return false;
    const k = if (g.lexical) |*lv| lv else return false;
    const Ple = ple_mod.Kernels(M);
    var streams: [64]ple_mod.BatchStream = undefined;
    var res_ids: [384]M.objc.Id = undefined;
    var n_ids: usize = 0;
    var row_off: usize = 0;
    for (segments, 0..) |seg, i| {
        const rows = seg.tokens.len;
        if (rows == 0 or seg.state.layout.state_bytes % 16 != 0) return false;
        const l = seg.state.layout.layers[layer];
        const cur = try seg.state.current(l.ple);
        const span = try seg.state.rowSpan(l.ple);
        streams[i] = .{
            .tail = cur.buffer.gpuAddress() + cur.offset,
            .tail_out = span.buffer.gpuAddress() + span.offset,
            .stride_el = seg.state.layout.state_bytes / 2,
            .row0 = @intCast(row_off),
            .rows = @intCast(rows),
        };
        row_off += rows;
        addRes(M.objc.Id, &res_ids, &n_ids, cur.buffer.id);
        addRes(M.objc.Id, &res_ids, &n_ids, span.buffer.id);
    }
    return k.encodeBatch(g.backend.commands.?, row_off, .{
        Ple.View{ .buffer = projections.buffer, .offset = projections.offset, .len = try projections.bytes() },
        Ple.View{ .buffer = h.buffer, .offset = h.offset, .len = try h.bytes() },
        Ple.View{ .buffer = w.key_norm.buffer, .len = w.key_norm.buffer.length() },
        Ple.View{ .buffer = w.query_norm.buffer, .len = w.query_norm.buffer.length() },
        Ple.View{ .buffer = w.conv_norm.buffer, .len = w.conv_norm.buffer.length() },
        Ple.View{ .buffer = gated.buffer, .offset = gated.offset, .len = try gated.bytes() },
        Ple.View{ .buffer = normed.buffer, .offset = normed.offset, .len = try normed.bytes() },
        Ple.View{ .buffer = w.conv, .len = w.conv.length() },
    }, streams[0..B], res_ids[0..n_ids]);
}
