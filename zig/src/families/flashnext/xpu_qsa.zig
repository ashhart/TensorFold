//! Sparse attention over a rank's query heads and row-sharded Qwen4 prefill indices.
const std = @import("std");
const images = @import("xpu_flashnext_kernels");
const ld = @import("xpu_load.zig");
const ops = @import("xpu_ops.zig");
const ctrl_fast = @import("xpu_ctrl_fast.zig");
const Runner = @import("xpu_forward.zig").Runner;
const RankActs = @import("xpu_state.zig").RankActs;
const LayerW = ld.LayerW;
const eps = ld.eps;
const off = ld.off;
const index_ratio = ld.index_ratio;
const tile = ld.attn_tile_rows;
const exchange = @import("xpu_qsa_exchange.zig");
const tile_bytes = exchange.tile_bytes;
const tileOffset = exchange.tileOffset;
pub const shardBytes = exchange.shardBytes;
pub fn allocShard(d: *@import("xpu_store.zig").Dev, shp: ld.TpShape, chunk_cap: usize) !?*anyopaque {
    return if (shp.model.format == .fp8 and shp.tp == 4 and chunk_cap >= tile * shp.tp) try d.allocZero(shardBytes(chunk_cap, shp.tp)) else null;
}
comptime {
    if (tile != exchange.tile_rows or ld.index_idw != exchange.id_width) @compileError("QSA exchange shape differs from selector");
}

const Index = struct {
    ids: *anyopaque,
    nkr: *anyopaque,
    spr: *anyopaque,

    fn local(a: *const RankActs) Index {
        return .{ .ids = a.qsa_ids, .nkr = a.qsa_nkr, .spr = a.qsa_spr };
    }

    fn at(p: *anyopaque) Index {
        const counts = off(p, tile * ld.index_idw * 4);
        return .{ .ids = p, .nkr = counts, .spr = off(counts, tile * 4) };
    }
};

pub fn useShards(r: *const Runner, pos: usize, rows: usize) bool {
    // The replicated indexer is cheaper than exchanging its results on short prefixes.
    return r.acts[0].qsa_shard != null and rows >= tile * r.tp and pos >= 8192;
}

fn prepare(r: *Runner, rk: usize, lw: *const LayerW, kc: *anyopaque, vc: *anyopaque, ikc: *anyopaque, pooled: *anyopaque, pos0: usize, rows: usize) !void {
    const d = &r.devs[rk];
    const a = &r.acts[rk];
    const shp = r.shp;
    const nq_i: i32 = @intCast(shp.nq);
    const nkv_i: i32 = @intCast(shp.nkv);
    const pw_i: i32 = @intCast(shp.attn_pw);
    const pos0_i: i32 = @intCast(pos0);
    const r_i: i32 = @intCast(rows);

    try ops.linearBf16(d, lw.proj, a.mixed, a.proj, rows);
    try d.launch(d.k.attn_prep, .{ .x = @intCast(rows), .y = @intCast(shp.nq + shp.nkv + 5) }, .{
        a.proj, pos0_i, lw.q_scale.?, lw.k_scale.?, lw.i_scale.?, r.weights[rk].inv_freq,
        a.q,    kc,     vc,           a.iq,         ikc,          eps,
        pw_i,   nq_i,   nkv_i,
    });

    const pool_groups = (pos0 + rows) / index_ratio - pos0 / index_ratio;
    if (pool_groups > 0) {
        try d.launch(d.k.qsa_pool, .{ .x = @intCast(pool_groups) }, .{
            ikc, pooled, pos0_i, lw.ik_scale.?, r.weights[rk].inv_freq, eps, r_i,
        });
    }
}

fn select(r: *Runner, rk: usize, pooled: *anyopaque, pos: usize, row: usize, sub: usize, index: Index) !void {
    const d = &r.devs[rk];
    const a = &r.acts[rk];
    const sub_pos0 = pos + row;
    const sub_pos0_i: i32 = @intCast(sub_pos0);
    const nb_max: i32 = @intCast(@max((r.max_len + index_ratio - 1) / index_ratio, 64));
    const iq_s = off(a.iq, row * ld.index_heads * ld.index_dim * 2);
    const complete_max = (sub_pos0 + sub) / index_ratio;
    if (complete_max > ld.index_top) {
        try d.launch(d.k.qsa_scores, .{ .x = @intCast((sub + 15) / 16), .y = @intCast((complete_max + 63) / 64) }, .{
            iq_s, pooled, sub_pos0_i, a.qsa_sc, nb_max, @as(i32, @intCast(sub)),
        });
    }
    try ctrl_fast.qsaSelect(d, a.qsa_sc, sub_pos0, sub, index.ids, index.nkr, index.spr, nb_max);
}

fn attend(r: *Runner, rk: usize, kc: *anyopaque, vc: *anyopaque, pos: usize, row: usize, sub: usize, index: Index) !void {
    const d = &r.devs[rk];
    const a = &r.acts[rk];
    const shp = r.shp;
    const nq_i: i32 = @intCast(shp.nq);
    const nkv_i: i32 = @intCast(shp.nkv);
    const pw_i: i32 = @intCast(shp.attn_pw);
    const sub_pos0 = pos + row;
    const q_s = off(a.q, row * shp.nq * ld.head_dim * 2);
    const ao_s = off(a.ao, row * shp.nq * ld.head_dim * 2);
    const proj_s = off(a.proj, row * shp.attn_pw * 2);
    const ag_s = off(a.agated, row * shp.attn_odim * 2);

    const max_nkeys = @min(sub_pos0 + sub, 2051);
    const ns = if (d.tfq != null) 16 else @max((max_nkeys + 31) / 32, 1);
    const ns_i: i32 = @intCast(ns);

    try d.launch(d.k.attn_sparse, .{ .x = @intCast(ns), .y = @intCast(shp.nq), .z = @intCast(sub) }, .{
        q_s, kc, vc, index.ids, index.nkr, index.spr, a.pm, a.pl, a.po, ns_i, nq_i, nkv_i,
    });
    try d.launch(d.k.attn_merge, .{ .x = @intCast(shp.nq), .y = @intCast(sub) }, .{
        a.pm, a.pl, a.po, index.nkr, ao_s, ns_i, nq_i,
    });
    try d.launch(d.k.attn_gate, .{ .x = @intCast(sub), .y = @intCast(shp.nq) }, .{
        ao_s, proj_s, ag_s, pw_i, nq_i,
    });
}

pub fn attnRank(r: *Runner, rk: usize, lw: *const LayerW, kc: *anyopaque, vc: *anyopaque, ikc: *anyopaque, pooled: *anyopaque, pos0: usize, rows: usize, out_f32: *anyopaque) !void {
    if (r.devs[rk].graph_dpos != null) {
        try ops.linearBf16(&r.devs[rk], lw.proj, r.acts[rk].mixed, r.acts[rk].proj, rows);
        if (!try @import("xpu_graph.zig").attnRank(r, rk, lw, kc, vc, ikc, pooled, rows, eps)) return error.ReplayUnavailable;
        try ops.outputPartials(r, rk, lw.out, r.acts[rk].agated, out_f32, rows);
        return;
    }
    try prepare(r, rk, lw, kc, vc, ikc, pooled, pos0, rows);
    const index = Index.local(&r.acts[rk]);
    var row: usize = 0;
    while (row < rows) : (row += tile) {
        const sub = @min(tile, rows - row);
        try select(r, rk, pooled, pos0, row, sub, index);
        try attend(r, rk, kc, vc, pos0, row, sub, index);
    }
    try ops.outputPartials(r, rk, lw.out, r.acts[rk].agated, out_f32, rows);
}

fn compareTile(r: *Runner, rk: usize, pool: *anyopaque, pos: usize, row: usize, sub: usize, received: *anyopaque, host: *anyopaque) !usize {
    const dev = &r.devs[rk];
    const oracle = Index.local(&r.acts[rk]);
    try select(r, rk, pool, pos, row, sub, oracle);
    try dev.copy(host, received, tile_bytes);
    const golden = off(host, tile_bytes);
    try dev.copy(golden, oracle.ids, sub * ld.index_idw * 4);
    try dev.copy(Index.at(golden).nkr, oracle.nkr, sub * 4);
    try dev.copy(Index.at(golden).spr, oracle.spr, sub * 4);
    try dev.sync();
    const a: [*]const u32 = @ptrCast(@alignCast(host));
    const b: [*]const u32 = @ptrCast(@alignCast(golden));
    var checked: usize = 0;
    for (0..sub) |j| {
        const nk = tile * ld.index_idw + j;
        if (a[nk] != b[nk] or a[nk + tile] != b[nk + tile]) return error.IndexFlagsDiffer;
        if (a[nk + tile] == 0) continue;
        if (a[nk] > ld.index_idw) return error.InvalidSelectedCount;
        const start = j * ld.index_idw;
        if (!std.mem.eql(u32, a[start..][0..a[nk]], b[start..][0..a[nk]])) return error.SelectedOrderDiffers;
        checked += a[nk];
    }
    return checked;
}

pub fn prefill(r: *Runner, layer: usize, pos: usize, rows: usize) !void {
    const ai = ld.attnIndex(layer);
    const audit = @hasDecl(images, "check_qsa_indices") and images.check_qsa_indices;
    const host: ?*anyopaque = if (audit) try r.devs[0].g.hostAlloc(tile_bytes * 2) else null;
    defer if (host) |ptr| r.devs[0].g.free(ptr);
    var checked: usize = 0;
    var shards: [ld.max_tp]*anyopaque = undefined;
    for (0..r.tp) |rk| {
        const rs = &r.cur.ranks[rk];
        try prepare(r, rk, &r.weights[rk].layers[layer], rs.kc[ai], rs.vc[ai], rs.ikc[ai], rs.pooled[ai], pos, rows);
        shards[rk] = r.acts[rk].qsa_shard.?;
        var row = rk * tile;
        while (row < rows) : (row += tile * r.tp) {
            const dst = off(shards[rk], tileOffset(row, r.tp));
            try select(r, rk, rs.pooled[ai], pos, row, @min(tile, rows - row), Index.at(dst));
        }
    }
    try r.comm.barrier(r.gpus[0..r.tp], r.lists[0..r.tp]);
    for (0..r.tp) |rk| {
        const rs = &r.cur.ranks[rk];
        var row: usize = 0;
        while (row < rows) : (row += tile) {
            const dst = try exchange.pull(&r.devs[rk], shards[0..r.tp], rk, row, r.chunk_cap);
            if (host) |ptr| checked += try compareTile(r, rk, rs.pooled[ai], pos, row, @min(tile, rows - row), dst, ptr);
            try attend(r, rk, rs.kc[ai], rs.vc[ai], pos, row, @min(tile, rows - row), Index.at(dst));
        }
        try ops.outputPartials(r, rk, r.weights[rk].layers[layer].out, r.acts[rk].agated, r.comm.currentSendBuf(rk), rows);
    }
    if (audit) std.debug.print("QSA_EXACT layer={d} pos={d} rows={d} ranks={d} indices={d} flags=match order=match\n", .{ layer, pos, rows, r.tp, checked });
}

test "sharded prefill tiles fit before the receive buffer including a partial final tile" {
    const testing = @import("std").testing;
    const tp = 4;
    for ([_]usize{ 256, 257, 4095, 4096, 4097 }) |rows| {
        const scratch = shardBytes(rows, tp) - tile_bytes;
        var used: [tp]usize = @splat(0);
        var row: usize = 0;
        while (row < rows) : (row += tile) {
            const owner = row / tile % tp;
            try testing.expectEqual(used[owner] * tile_bytes, tileOffset(row, tp));
            try testing.expect(tileOffset(row, tp) + tile_bytes <= scratch);
            used[owner] += 1;
        }
        try testing.expectEqual(scratch, used[0] * tile_bytes);
    }
}
