//! Alias-free 256-byte-aligned phase overlay arena for Flash Next XPU rank activations.
const std = @import("std");
const ld = @import("xpu_load.zig");
const TpShape = ld.TpShape;

pub const alignment: usize = 256;

/// Largest safe chunk width for `model`, keeping `chunk * model.topk <= 65536` for 16-bit `EXP_GRP` pair offsets.
pub fn maxChunkRows(model: ld.geometry.Shape) usize {
    const pair_cap = (65536 / model.topk) & ~@as(usize, ld.attn_tile_rows - 1);
    return @min(ld.max_chunk_rows, pair_cap);
}

pub const Region = struct {
    ptr: *anyopaque,
    bytes: usize,
};

fn bump(cursor: *usize, bytes: usize) usize {
    const start = std.mem.alignForward(usize, cursor.*, alignment);
    cursor.* = start + @max(bytes, 1);
    return start;
}

/// Byte offsets of phase-disjoint buffers inside one shared device allocation.
pub const Layout = struct {
    ple_emb: usize,
    ple_keys: usize,
    ple_vals: usize,
    ple_gated: usize,
    ple_pss: usize,
    ple_nrow: usize,
    gq: usize,
    gk: usize,
    gv: usize,
    ggb: usize,
    ys: usize,
    gout: usize,
    q: usize,
    iq: usize,
    qsa_sc: usize,
    qsa_ids: usize,
    qsa_nkr: usize,
    qsa_spr: usize,
    pm: usize,
    pl: usize,
    po: usize,
    ao: usize,
    agated: usize,
    router_l: usize,
    picks: usize,
    wts: usize,
    active: usize,
    exp_grp: usize,
    row_list: usize,
    moe_act: usize,
    sh_act: usize,
    sh_out: usize,
    ple_bytes: usize,
    gdn_bytes: usize,
    qsa_bytes: usize,
    moe_bytes: usize,
    total_bytes: usize,
    sum_bytes: usize,

    /// Compute disjoint per-phase offsets so the four non-overlapping phases share max(A, B, C, D) bytes.
    pub fn compute(shp: TpShape, chunk_cap: usize, nb_max: usize, mtp_fc_rows: usize) Layout {
        const model = shp.model;
        const tile = ld.attn_tile_rows;

        var c_ple: usize = 0;
        const ple_emb = bump(&c_ple, chunk_cap * model.hidden * 2);
        const ple_keys = bump(&c_ple, chunk_cap * model.wide() * 2);
        const ple_vals = bump(&c_ple, chunk_cap * model.hidden * 2);
        const ple_gated = bump(&c_ple, mtp_fc_rows * model.hidden * 2);
        const ple_pss = bump(&c_ple, chunk_cap * ld.streams * 4);
        const ple_nrow = bump(&c_ple, chunk_cap * model.wide() * 2);
        const ple_bytes = std.mem.alignForward(usize, c_ple, alignment);

        var c_gdn: usize = 0;
        const gq = bump(&c_gdn, chunk_cap * shp.nk * 128 * 4);
        const gk = bump(&c_gdn, chunk_cap * shp.nk * 128 * 4);
        const gv = bump(&c_gdn, chunk_cap * shp.nv * 128 * 4);
        const ggb = bump(&c_gdn, chunk_cap * shp.nv * 2 * 4);
        const ys = bump(&c_gdn, chunk_cap * shp.nv * 128 * 4);
        const gout = bump(&c_gdn, chunk_cap * shp.gdn_vdim * 2);
        const gdn_bytes = std.mem.alignForward(usize, c_gdn, alignment);

        var c_qsa: usize = 0;
        const q = bump(&c_qsa, chunk_cap * shp.nq * ld.head_dim * 2);
        const iq = bump(&c_qsa, chunk_cap * ld.index_heads * ld.index_dim * 2);
        const qsa_sc = bump(&c_qsa, tile * nb_max * 4);
        const qsa_ids = bump(&c_qsa, tile * ld.index_idw * 4);
        const qsa_nkr = bump(&c_qsa, tile * 4);
        const qsa_spr = bump(&c_qsa, tile * 4);
        const pm = bump(&c_qsa, tile * shp.nq * ld.max_attn_slices * 4);
        const pl = bump(&c_qsa, tile * shp.nq * ld.max_attn_slices * 4);
        const po = bump(&c_qsa, tile * shp.nq * ld.max_attn_slices * ld.head_dim * 4);
        const ao = bump(&c_qsa, chunk_cap * shp.nq * ld.head_dim * 2);
        const agated = bump(&c_qsa, chunk_cap * shp.attn_odim * 2);
        const qsa_bytes = std.mem.alignForward(usize, c_qsa, alignment);

        var c_moe: usize = 0;
        const router_l = bump(&c_moe, chunk_cap * (model.experts + 1) * 4);
        const picks = bump(&c_moe, chunk_cap * (model.topk + 1) * 4);
        const wts = bump(&c_moe, chunk_cap * (model.topk + 1) * 4);
        const active = bump(&c_moe, chunk_cap * model.topk * 4);
        const exp_grp = bump(&c_moe, chunk_cap * model.topk * 4);
        const row_list = bump(&c_moe, chunk_cap * (model.topk + 1) * 4);
        const moe_act = bump(&c_moe, chunk_cap * model.topk * model.expert_width * 2);
        const sh_act = bump(&c_moe, chunk_cap * @max(shp.sh_w, 16) * 2);
        const sh_out = bump(&c_moe, chunk_cap * model.hidden * 4);
        const moe_bytes = std.mem.alignForward(usize, c_moe, alignment);

        return .{
            .ple_emb = ple_emb,
            .ple_keys = ple_keys,
            .ple_vals = ple_vals,
            .ple_gated = ple_gated,
            .ple_pss = ple_pss,
            .ple_nrow = ple_nrow,
            .gq = gq,
            .gk = gk,
            .gv = gv,
            .ggb = ggb,
            .ys = ys,
            .gout = gout,
            .q = q,
            .iq = iq,
            .qsa_sc = qsa_sc,
            .qsa_ids = qsa_ids,
            .qsa_nkr = qsa_nkr,
            .qsa_spr = qsa_spr,
            .pm = pm,
            .pl = pl,
            .po = po,
            .ao = ao,
            .agated = agated,
            .router_l = router_l,
            .picks = picks,
            .wts = wts,
            .active = active,
            .exp_grp = exp_grp,
            .row_list = row_list,
            .moe_act = moe_act,
            .sh_act = sh_act,
            .sh_out = sh_out,
            .ple_bytes = ple_bytes,
            .gdn_bytes = gdn_bytes,
            .qsa_bytes = qsa_bytes,
            .moe_bytes = moe_bytes,
            .total_bytes = @max(@max(ple_bytes, gdn_bytes), @max(qsa_bytes, moe_bytes)),
            .sum_bytes = ple_bytes + gdn_bytes + qsa_bytes + moe_bytes,
        };
    }
};

/// Bind every phase-disjoint pointer on `acts` to its offset inside `arena`.
pub fn bind(acts: anytype, arena: *anyopaque, lay: Layout) void {
    acts.ple_emb = ptrAt(arena, lay.ple_emb);
    acts.ple_keys = ptrAt(arena, lay.ple_keys);
    acts.ple_vals = ptrAt(arena, lay.ple_vals);
    acts.ple_gated = ptrAt(arena, lay.ple_gated);
    acts.ple_pss = ptrAt(arena, lay.ple_pss);
    acts.ple_nrow = ptrAt(arena, lay.ple_nrow);
    acts.gq = ptrAt(arena, lay.gq);
    acts.gk = ptrAt(arena, lay.gk);
    acts.gv = ptrAt(arena, lay.gv);
    acts.ggb = ptrAt(arena, lay.ggb);
    acts.ys = ptrAt(arena, lay.ys);
    acts.gout = ptrAt(arena, lay.gout);
    acts.q = ptrAt(arena, lay.q);
    acts.iq = ptrAt(arena, lay.iq);
    acts.qsa_sc = ptrAt(arena, lay.qsa_sc);
    acts.qsa_ids = ptrAt(arena, lay.qsa_ids);
    acts.qsa_nkr = ptrAt(arena, lay.qsa_nkr);
    acts.qsa_spr = ptrAt(arena, lay.qsa_spr);
    acts.pm = ptrAt(arena, lay.pm);
    acts.pl = ptrAt(arena, lay.pl);
    acts.po = ptrAt(arena, lay.po);
    acts.ao = ptrAt(arena, lay.ao);
    acts.agated = ptrAt(arena, lay.agated);
    acts.router_l = ptrAt(arena, lay.router_l);
    acts.picks = ptrAt(arena, lay.picks);
    acts.wts = ptrAt(arena, lay.wts);
    acts.active = ptrAt(arena, lay.active);
    acts.exp_grp = ptrAt(arena, lay.exp_grp);
    acts.row_list = ptrAt(arena, lay.row_list);
    acts.moe_act = ptrAt(arena, lay.moe_act);
    acts.sh_act = ptrAt(arena, lay.sh_act);
    acts.sh_out = ptrAt(arena, lay.sh_out);
    acts.phase_arena = .{ .ptr = arena, .bytes = lay.total_bytes };
}

/// Offset a device pointer by `byte_off` bytes inside the shared phase arena.
pub fn ptrAt(base: *anyopaque, byte_off: usize) *anyopaque {
    return @ptrFromInt(@intFromPtr(base) + byte_off);
}

fn expectDisjoint(spans: []const [2]usize, limit: usize) !void {
    for (spans, 0..) |a, i| {
        try std.testing.expectEqual(@as(usize, 0), a[0] % alignment);
        try std.testing.expect(a[0] + a[1] <= limit);
        for (spans[i + 1 ..]) |b| {
            try std.testing.expect(a[0] + a[1] <= b[0] or b[0] + b[1] <= a[0]);
        }
    }
}

test "PhaseArena phases are 256-byte aligned, internally disjoint, and strictly smaller than sum" {
    const shapes = [_]ld.geometry.Shape{ ld.geometry.flash_next, ld.geometry.qwen4_q4g32 };
    for (shapes) |model| {
        for ([_]usize{ 1, 2 }) |tp| {
            const shp = try TpShape.forModel(model, tp);
            for ([_]usize{ 64, 2048, 8192 }) |cap| {
                const nb_max: usize = 65536;
                const lay = Layout.compute(shp, cap, nb_max, ld.streams * cap);
                try std.testing.expect(lay.total_bytes < lay.sum_bytes);
                try std.testing.expectEqual(@as(usize, 0), lay.total_bytes % alignment);
                try expectDisjoint(&.{
                    .{ lay.ple_emb, cap * model.hidden * 2 },
                    .{ lay.ple_keys, cap * model.wide() * 2 },
                    .{ lay.ple_vals, cap * model.hidden * 2 },
                    .{ lay.ple_gated, ld.streams * cap * model.hidden * 2 },
                    .{ lay.ple_pss, cap * ld.streams * 4 },
                    .{ lay.ple_nrow, cap * model.wide() * 2 },
                }, lay.total_bytes);
                try expectDisjoint(&.{
                    .{ lay.gq, cap * shp.nk * 128 * 4 },
                    .{ lay.gk, cap * shp.nk * 128 * 4 },
                    .{ lay.gv, cap * shp.nv * 128 * 4 },
                    .{ lay.ggb, cap * shp.nv * 2 * 4 },
                    .{ lay.ys, cap * shp.nv * 128 * 4 },
                    .{ lay.gout, cap * shp.gdn_vdim * 2 },
                }, lay.total_bytes);
                const tile = ld.attn_tile_rows;
                try expectDisjoint(&.{
                    .{ lay.q, cap * shp.nq * ld.head_dim * 2 },
                    .{ lay.iq, cap * ld.index_heads * ld.index_dim * 2 },
                    .{ lay.qsa_sc, tile * nb_max * 4 },
                    .{ lay.qsa_ids, tile * ld.index_idw * 4 },
                    .{ lay.qsa_nkr, tile * 4 },
                    .{ lay.qsa_spr, tile * 4 },
                    .{ lay.pm, tile * shp.nq * ld.max_attn_slices * 4 },
                    .{ lay.pl, tile * shp.nq * ld.max_attn_slices * 4 },
                    .{ lay.po, tile * shp.nq * ld.max_attn_slices * ld.head_dim * 4 },
                    .{ lay.ao, cap * shp.nq * ld.head_dim * 2 },
                    .{ lay.agated, cap * shp.attn_odim * 2 },
                }, lay.total_bytes);
                try expectDisjoint(&.{
                    .{ lay.router_l, cap * (model.experts + 1) * 4 },
                    .{ lay.picks, cap * (model.topk + 1) * 4 },
                    .{ lay.wts, cap * (model.topk + 1) * 4 },
                    .{ lay.active, cap * model.topk * 4 },
                    .{ lay.exp_grp, cap * model.topk * 4 },
                    .{ lay.row_list, cap * (model.topk + 1) * 4 },
                    .{ lay.moe_act, cap * model.topk * model.expert_width * 2 },
                    .{ lay.sh_act, cap * @max(shp.sh_w, 16) * 2 },
                    .{ lay.sh_out, cap * model.hidden * 4 },
                }, lay.total_bytes);
            }
        }
    }
}

test "SIMD PLE dequantRow matches scalar MLX affine Q4-G32 bit-for-bit" {
    const ple = @import("xpu_ple.zig");
    const toBf16 = @import("core").bf16_round.bits;
    const dims: usize = 64;
    var w: [dims / 2]u8 = undefined;
    for (&w, 0..) |*b, idx| b.* = @intCast((idx * 17 + 3) & 0xFF);
    const sc = [_]u16{ toBf16(0.125), toBf16(-0.375) };
    const bi = [_]u16{ toBf16(-1.5), toBf16(0.25) };
    for ([_]f32{ 1.0, 0.70710678 }) |w_scale| {
        var got: [dims]u16 = undefined;
        try ple.dequantRow(&w, std.mem.sliceAsBytes(&sc), std.mem.sliceAsBytes(&bi), dims, 0, w_scale, &got);
        for (0..2) |g| {
            const scale: f32 = @bitCast(@as(u32, sc[g]) << 16);
            const bias: f32 = @bitCast(@as(u32, bi[g]) << 16);
            for (0..4) |i| {
                const word = std.mem.readInt(u32, w[(g * 4 + i) * 4 ..][0..4], .little);
                for (0..8) |j| {
                    const q: f32 = @floatFromInt((word >> @intCast(j * 4)) & 0xF);
                    const raw = toBf16(q * scale + bias);
                    const want = if (w_scale == 1.0) raw else toBf16(@as(f32, @bitCast(@as(u32, raw) << 16)) * w_scale);
                    try std.testing.expectEqual(want, got[g * 32 + i * 8 + j]);
                }
            }
        }
    }
}

test "maxChunkRows fits 16-bit EXP_GRP pair offsets on both 35B and 125B shapes" {
    try std.testing.expectEqual(@as(usize, 8192), maxChunkRows(ld.geometry.qwen4_q4g32));
    try std.testing.expectEqual(@as(usize, 6528), maxChunkRows(ld.geometry.flash_next));
    for ([_]ld.geometry.Shape{ ld.geometry.qwen4_q4g32, ld.geometry.flash_next }) |model| {
        const cap = maxChunkRows(model);
        try std.testing.expect(cap >= ld.chunk_rows and cap <= ld.max_chunk_rows);
        try std.testing.expectEqual(@as(usize, 0), cap % ld.attn_tile_rows);
        try std.testing.expect(cap * model.topk <= 65536);
    }
}
