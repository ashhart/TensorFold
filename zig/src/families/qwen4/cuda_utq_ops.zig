//! The decode partial buffer holds the grouped expert schedule during prompt evaluation.
const std = @import("std");
const route = @import("cuda_experts.zig");
const moe = @import("moe_quant.zig");
const format = @import("core").utq;

const Group = struct {
    ids: u64,
    tokens: u64 = 0,
    slot_map: u64 = 0,
    tiles: u64 = 0,
    count: u32 = 0,
};

fn group(comptime C: type, u: anytype, stream: C.Stream, ids: u64, slots: u32) !Group {
    if (u.in_verify) return .{ .ids = ids };
    const uc = C.utq.Backend(format);
    const count = uc.maxExpertTiles(slots, moe.experts);
    const plane = moe.experts * @sizeOf(u32);
    const bytes = @as(usize, slots) * @sizeOf(u32);
    const start = 4 * plane + count * @sizeOf(uc.ExpertTile);
    if (start + 3 * bytes > u.partial.len) return error.ScratchCapacityExceeded;
    const base = u.partial.ptr;
    const g: Group = .{ .tiles = base + 4 * plane, .count = count, .tokens = base + start, .ids = base + start + bytes, .slot_map = base + start + 2 * bytes };
    var a: C.Args = .{};
    inline for (.{ ids, slots, @as(u32, moe.top), @as(u32, moe.experts), count, base, base + plane, base + 2 * plane, base + 3 * plane, g.tiles, g.tokens, g.ids, g.slot_map }) |v| a.add(v);
    try C.launch.launch(u.kernels.build_expert_tiles, .{ .grid = .{ .x = 1 }, .block = .{ .x = 256 } }, stream, &a);
    return g;
}

fn expertRaw(comptime C: type, u: anytype, stream: C.Stream, w: anytype, g: Group, slots: u32, src: u64, dst: u64, gather: bool, rotate: bool, split: u32) !void {
    if (w.pair_mask == 0) return error.InvalidUtqDispatch;
    if (rotate) {
        const token_map: u64 = if (gather) g.tokens else 0;
        const top: u32 = if (gather) moe.top else 1;
        var prep: C.Args = .{};
        inline for (.{ src, w.signs, g.ids, u.x_rot.ptr, w.k, slots, @as(u32, @intFromBool(w.signs_shared)), token_map, top }) |v| prep.add(v);
        try C.launch.launch(u.kernels.prep_bf16, .{ .grid = .{ .x = w.k / 128, .y = (slots + 3) / 4 }, .block = .{ .x = 128 } }, stream, &prep);
    }
    const uc = C.utq.Backend(format);
    const lut_base = w.lut_i8 - w.codebook.offset();
    if (g.count == 0 and try u.kernels.tryMixedLookup(stream, w, u.x_rot.ptr, g.ids, dst, slots, split)) return;
    var mask = w.pair_mask;
    while (mask != 0) : (mask &= mask - 1) {
        const pair = uc.valid_pairs[@ctz(mask)];
        const lut = lut_base + pair.cb.offset();
        if (g.count != 0) {
            try u.kernels.launchPrefillBf16(stream, pair.cb, pair.bpw_x2, w.words, w.scales, u.x_rot.ptr, g.tiles, dst, lut, w.n, w.k, g.count, 0, 0, w.e_rate_cb, w.e_word_off);
        } else {
            try u.kernels.launchDecodeSk(stream, pair.cb, pair.bpw_x2, w.words, w.scales, u.x_rot.ptr, g.ids, dst, lut, w.n, w.k, slots, 1, split, w.e_rate_cb, w.e_word_off);
        }
    }
}

fn expert(comptime C: type, u: anytype, stream: C.Stream, w: anytype, g: Group, slots: u32, src: u64, dst: u64, gather: bool, rotate: bool) !void {
    const uc = C.utq.Backend(format);
    const split = if (g.count == 0) uc.pickMoeSplitK(w.n, w.k, moe.top) else 1;
    const out = if (split > 1) u.partial.ptr else dst;
    try expertRaw(C, u, stream, w, g, slots, src, out, gather, rotate, split);
    // Each slot has exactly one matching pair. Reduce the shared partials once after all pairs.
    if (split > 1) {
        var args: C.Args = .{};
        inline for (.{ out, w.scales, g.ids, dst, w.n, slots, @as(u32, 1), split }) |v| args.add(v);
        try C.launch.launch(u.kernels.splitk_reduce, .{ .grid = .{ .x = (w.n + 255) / 256, .z = slots }, .block = .{ .x = 256 } }, stream, &args);
    }
}

fn forwardSlice(comptime C: type, u: anytype, stream: C.Stream, layer: usize, x: anytype, logits: anytype, gate: anytype, shared: anytype, picks: anytype, weights: anytype, y: anytype) !void {
    const rows = x.rows;
    if (rows > u.max_rows or rows > 8192) return error.ScratchCapacityExceeded;
    const slots: u32 = @intCast(rows * moe.top);
    const h: u32 = @intCast(u.hidden);
    const src = try route.bind(x, rows, h, .bf16);
    const ids = try route.bind(picks, rows, moe.top, .i32);
    const scores = try route.bind(weights, rows, moe.top, .bf16);
    const s = try route.bind(shared, rows, h, .bf16);
    const gate_in = try route.bind(gate, rows, 1, .bf16);
    const dst = try route.bind(y, rows, h, .bf16);
    const ws = try u.expertWeights(layer);
    try route.dispatchRoute(C, u.ranked.?, stream, try route.bind(logits, rows, moe.experts, .bf16), ids, scores, rows);
    const g = try group(C, u, stream, ids.addr, slots);
    const reuse = ws[0].signs == ws[1].signs and ws[0].signs_shared == ws[1].signs_shared;
    const fast_gu_ok = ws[0].e_rate_cb == 0 and ws[1].e_rate_cb == 0 and ws[2].e_rate_cb == 0 and ws[0].codebook == ws[1].codebook and ws[0].bpw_x2 == ws[1].bpw_x2;
    const cap_rows: usize = @min(u.max_rows, 16);
    const cap_slots: usize = cap_rows * moe.top;
    const gu_sk = @TypeOf(u.kernels.fast).pickMoeGuSplitK(ws[0].k);
    const gu_part_bytes = @as(usize, gu_sk) * cap_slots * @as(usize, ws[0].n) * @sizeOf(f32);
    if (u.in_verify and rows <= 16 and reuse and fast_gu_ok and ws[0].n == ws[1].n and ws[0].k == ws[1].k and
        ws[0].k <= 2048 and ws[0].k / gu_sk <= 1024 and ws[2].k <= 512 and
        (src.addr & 7) == 0 and (u.inter_buf.ptr & 7) == 0 and
        (gu_sk == 1 or (gu_part_bytes <= u.gate_buf.len and gu_part_bytes <= u.up_buf.len)))
    {
        try u.kernels.fast.launchMoeGuSwigluM1(u.kernels.splitk_reduce_swiglu, stream, ws[0], ws[1], src.addr, g.ids, u.gate_buf.ptr, u.up_buf.ptr, u.inter_buf.ptr, slots, moe.top, gu_sk);
        try u.kernels.fast.launchMoeDownRotM1(stream, ws[2], u.inter_buf.ptr, g.ids, u.slot_out.ptr, slots);
        var mix: C.Args = .{};
        inline for (.{ u.slot_out.ptr, scores.addr, s.addr, gate_in.addr, dst.addr, h, g.slot_map }) |v| mix.add(v);
        return C.launch.launch(u.mix.?, .{ .grid = .{ .x = (h + 127) / 128, .y = @intCast(rows) }, .block = .{ .x = 128 } }, stream, &mix);
    }
    if ((src.addr & 7) != 0) return error.InvalidUtqAlignment;
    const uc = C.utq.Backend(format);
    const g_split = if (g.count == 0) uc.pickMoeSplitK(ws[0].n, ws[0].k, moe.top) else 1;
    const part_bytes = @as(usize, g_split) * cap_slots * @as(usize, ws[0].n) * @sizeOf(f32);
    if (g.count == 0 and g_split > 1 and ws[0].n == ws[1].n and ws[0].k == ws[1].k and
        part_bytes <= u.gate_buf.len and part_bytes <= u.up_buf.len)
    {
        try expertRaw(C, u, stream, ws[0], g, slots, src.addr, u.gate_buf.ptr, true, true, g_split);
        try expertRaw(C, u, stream, ws[1], g, slots, src.addr, u.up_buf.ptr, true, !reuse, g_split);
        var act: C.Args = .{};
        inline for (.{ u.gate_buf.ptr, u.up_buf.ptr, ws[0].scales, ws[1].scales, g.ids, u.inter_buf.ptr, ws[0].n, slots, g_split }) |v| act.add(v);
        try C.launch.launch(u.kernels.splitk_reduce_swiglu, .{ .grid = .{ .x = (ws[0].n + 255) / 256, .z = slots }, .block = .{ .x = 256 } }, stream, &act);
    } else {
        try expert(C, u, stream, ws[0], g, slots, src.addr, u.gate_buf.ptr, true, true);
        try expert(C, u, stream, ws[1], g, slots, src.addr, u.up_buf.ptr, true, !reuse);
        const n = try std.math.mul(u32, slots, ws[0].n);
        var act: C.Args = .{};
        inline for (.{ u.gate_buf.ptr, u.up_buf.ptr, u.inter_buf.ptr, n, @as(u32, 1), @as(f32, 0), @as(f32, 0) }) |v| act.add(v);
        try C.launch.launch(u.kernels.swiglu, .{ .grid = .{ .x = (n + 255) / 256 }, .block = .{ .x = 256 } }, stream, &act);
    }
    try expert(C, u, stream, ws[2], g, slots, u.inter_buf.ptr, u.slot_out.ptr, false, true);
    var mix: C.Args = .{};
    inline for (.{ u.slot_out.ptr, scores.addr, s.addr, gate_in.addr, dst.addr, h, g.slot_map }) |v| mix.add(v);
    try C.launch.launch(u.mix.?, .{ .grid = .{ .x = (h + 127) / 128, .y = @intCast(rows) }, .block = .{ .x = 128 } }, stream, &mix);
}

pub fn forward(comptime C: type, u: anytype, stream: C.Stream, layer: usize, x: anytype, logits: anytype, gate: anytype, shared: anytype, picks: anytype, weights: anytype, y: anytype) !void {
    if (u.in_verify and x.rows > 16) {
        var from: usize = 0;
        while (from < x.rows) : (from += 16) {
            const rows = @min(@as(usize, 16), x.rows - from);
            try forwardSlice(C, u, stream, layer, try x.subRows(from, rows), try logits.subRows(from, rows), try gate.subRows(from, rows), try shared.subRows(from, rows), try picks.subRows(from, rows), try weights.subRows(from, rows), try y.subRows(from, rows));
        }
        return;
    }
    return forwardSlice(C, u, stream, layer, x, logits, gate, shared, picks, weights, y);
}
