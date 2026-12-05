//! Sparse attention over a rank's query heads and row-sharded Qwen4 prefill indices.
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
const tile_bytes = tile * (ld.index_idw + 2) * @sizeOf(u32);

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

// A complete tile belongs to one rank. Its slot can be reused after the layer's output all-reduce.
fn tileOffset(row: usize, tp: usize) usize {
    return row / (tile * tp) * tile_bytes;
}

fn ownerTiles(rows: usize, tp: usize) usize {
    return (rows + tile * tp - 1) / (tile * tp);
}

pub fn shardBytes(rows: usize, tp: usize) usize {
    return (ownerTiles(rows, tp) + 1) * tile_bytes;
}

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
    try ctrl_fast.qsaSelect(d, a.qsa_fast, a.qsa_sc, sub_pos0, sub, index.ids, index.nkr, index.spr, nb_max);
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

pub fn prefill(r: *Runner, layer: usize, pos: usize, rows: usize) !void {
    const ai = ld.attnIndex(layer);
    for (0..r.tp) |rk| {
        const rs = &r.cur.ranks[rk];
        try prepare(r, rk, &r.weights[rk].layers[layer], rs.kc[ai], rs.vc[ai], rs.ikc[ai], rs.pooled[ai], pos, rows);
        var row = rk * tile;
        while (row < rows) : (row += tile * r.tp) {
            const dst = off(r.acts[rk].qsa_shard.?, tileOffset(row, r.tp));
            try select(r, rk, rs.pooled[ai], pos, row, @min(tile, rows - row), Index.at(dst));
        }
    }
    try r.comm.barrier(r.gpus[0..r.tp], r.lists[0..r.tp]);
    for (0..r.tp) |rk| {
        const rs = &r.cur.ranks[rk];
        const scratch = off(r.acts[rk].qsa_shard.?, ownerTiles(r.chunk_cap, r.tp) * tile_bytes);
        var row: usize = 0;
        while (row < rows) : (row += tile) {
            const owner = row / tile % r.tp;
            const src = off(r.acts[owner].qsa_shard.?, tileOffset(row, r.tp));
            const dst = if (rk == owner) src else scratch;
            if (rk != owner) try r.devs[rk].copy(dst, src, tile_bytes);
            try attend(r, rk, rs.kc[ai], rs.vc[ai], pos, row, @min(tile, rows - row), Index.at(dst));
        }
        try ops.outputPartials(r, rk, r.weights[rk].layers[layer].out, r.acts[rk].agated, r.comm.currentSendBuf(rk), rows);
    }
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
