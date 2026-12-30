//! Batched multi-stream DFlash2 helpers for Qwen4 ops (`tapViewStacked`, `attentionStreams`, `lattices`).
const std = @import("std");
const op = @import("qwen27_dflash").operators;
const dcfg = @import("qwen27_dflash").config;
const max_streams = @import("dflash2_drafter.zig").max_streams;

/// Pack multiple streams' tapped spans contiguously into `o.taps` for a single batched absorb pass.
pub fn tapViewStacked(
    o: anytype,
    comptime absorb_rows: usize,
    slots: []const *const @TypeOf(o.*).Slot,
    starts: []const u64,
    counts: []const u32,
) !op.View {
    if (slots.len == 0 or slots.len > max_streams or slots.len != starts.len or slots.len != counts.len) return error.DFlash2AbsorbRows;
    const row_bytes = @as(usize, o.c.tapWidth()) * 2;
    if (o.e.featureRowBytes() != row_bytes) return error.DFlash2TapWidth;
    o.pending_taps = null;
    var total: usize = 0;
    for (slots, starts, counts) |slot, start, count| {
        if (count == 0 or total + count > absorb_rows) return error.DFlash2AbsorbRows;
        try o.e.copyTaps(slot, start, count, o.taps.buffer, total * row_bytes);
        total += count;
    }
    return .{ .handle = 1, .rows = @intCast(total), .width = o.c.tapWidth(), .stride = o.c.tapWidth(), .dtype = .bf16 };
}

/// Run batched multi-stream draft attention across `s.streams`, slicing each stream's `s.block` rows.
pub fn attentionStreams(o: anytype, s: op.Attention) !op.View {
    const c = o.c;
    const q_all = try o.get(s.query);
    const k_all = try o.get(s.keys);
    const v_all = try o.get(s.values);
    if (s.block == 0 or q_all.rows != s.streams.len * s.block) return error.BadDraftContext;
    const y_all = try o.take(q_all.rows, c.qWidth());
    const window = c.layerWindow(s.layer);
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim)));
    for (s.streams, 0..) |ctx, idx| {
        const x = try o.cacheOf(ctx.cache);
        const begin_ = @max(ctx.begin, ctx.end -| (@as(u64, window) - 1));
        if (x.end != ctx.end or begin_ < x.begin) return error.BadDraftContext;
        const row0 = idx * s.block;
        try o.k.attend(.{
            .q = try q_all.subRows(row0, s.block),
            .k = try k_all.subRows(row0, s.block),
            .v = try v_all.subRows(row0, s.block),
            .keys = x.keys[s.layer],
            .values = x.values[s.layer],
            .cap = o.cap,
            .begin = begin_,
            .end = ctx.end,
            .heads = c.heads,
            .kv_heads = c.kv_heads,
            .dim = c.head_dim,
            .window = window - 1,
            .causal = false,
            .scale = scale,
        }, &o.scratch, try y_all.subRows(row0, s.block));
    }
    return o.view(y_all);
}

/// Submit the batched frame and read back top-k candidates and projected hidden rows for each stream.
pub fn lattices(
    o: anytype,
    comptime has_quant: bool,
    comptime fused_head_handle: u64,
    h: op.Head,
    projected: op.View,
    c: dcfg.Config,
    block: u32,
    out: []op.Lattice,
) !void {
    const Self = @TypeOf(o.*);
    const T = Self.T;
    const K = @TypeOf(o.k.*);
    const has_pruned = comptime @hasField(@TypeOf(o.*), "pruned_plan");
    const pruned_plan = if (has_pruned) o.pruned_plan else null;
    const fused = (comptime has_quant) and h.logits.handle == fused_head_handle;
    if (fused or (h.token_ids != null and pruned_plan == null) or block < 2 or out.len == 0 or out.len > o.batch_caches.len) {
        return error.DraftOperatorShape;
    }
    const logits = try o.get(h.logits);
    const hidden = try o.get(projected);
    const total_rows = out.len * block;
    if (logits.rows != total_rows or hidden.rows != total_rows or hidden.width != c.rank) {
        return error.DraftOperatorShape;
    }
    try o.submit();
    const depth: usize = block - 1;
    var made: usize = 0;
    errdefer for (out[0..made]) |*l| l.deinit();
    var sub_logits: [max_streams]T = undefined;
    var ids_slices: [max_streams][]u32 = undefined;
    var vals_slices: [max_streams][]f32 = undefined;
    for (out, 0..) |*slot, idx| {
        sub_logits[idx] = try logits.subRows(idx * block + 1, depth);
        slot.* = .{
            .gpa = o.a,
            .depth = @intCast(depth),
            .topk = c.topk,
            .rank = c.rank,
            .candidates = try o.a.alloc(u32, depth * c.topk),
            .unary = &.{},
            .projected = &.{},
        };
        made += 1;
        slot.unary = try o.a.alloc(f32, slot.candidates.len);
        slot.projected = try o.a.alloc(f32, depth * c.rank);
        ids_slices[idx] = slot.candidates;
        vals_slices[idx] = slot.unary;
    }
    if (comptime @hasDecl(K, "topkBatch")) {
        try o.k.topkBatch(sub_logits[0..out.len], c.topk, ids_slices[0..out.len], vals_slices[0..out.len]);
    } else {
        for (0..out.len) |idx| try o.k.topk(sub_logits[idx], c.topk, ids_slices[idx], vals_slices[idx]);
    }
    if (pruned_plan) |plan| {
        for (out) |*slot| try @import("dflash2_pruned_head.zig").remap(plan, slot.candidates);
    }
    if (out.len == 1) {
        const raw = try o.a.alloc(u16, depth * c.rank);
        defer o.a.free(raw);
        const sub_hidden = try hidden.subRows(1, depth);
        try o.e.backend.read(sub_hidden.buffer, sub_hidden.offset, std.mem.sliceAsBytes(raw));
        for (out[0].projected, raw) |*f, r| f.* = @bitCast(@as(u32, r) << 16);
        var hash: std.hash.Wyhash = .init(o.digest);
        for ([_][]const u8{
            std.mem.sliceAsBytes(out[0].candidates),
            std.mem.sliceAsBytes(out[0].unary),
            std.mem.sliceAsBytes(raw),
        }) |bytes| hash.update(bytes);
        o.digest = hash.final();
    } else {
        const raw_all = try o.a.alloc(u16, total_rows * c.rank);
        defer o.a.free(raw_all);
        try o.e.backend.read(hidden.buffer, hidden.offset, std.mem.sliceAsBytes(raw_all));
        for (out, 0..) |*slot, idx| {
            const raw = raw_all[(idx * block + 1) * c.rank ..][0 .. depth * c.rank];
            for (slot.projected, raw) |*f, r| f.* = @bitCast(@as(u32, r) << 16);
            var hash: std.hash.Wyhash = .init(o.digest);
            for ([_][]const u8{
                std.mem.sliceAsBytes(slot.candidates),
                std.mem.sliceAsBytes(slot.unary),
                std.mem.sliceAsBytes(raw),
            }) |bytes| hash.update(bytes);
            o.digest = hash.final();
        }
    }
}
