//! ERNIE 5.5 attention and dense work rows for a whole model, two virtual ranks or one real rank.
const std = @import("std");
const cuda = @import("cuda");
const config = @import("config.zig");
const forward = @import("forward.zig");
const hca_cuda = @import("cuda_hca.zig");
const window = @import("window.zig");

fn parts(m: anytype, count: usize, width: usize) !cuda.mla.Partials {
    return .{ .po = try m.buf(count * width * 4), .pm = try m.buf(count * 4), .pl = try m.buf(count * 4) };
}

pub fn init(m: anytype) !void {
    const c = &m.w.config;
    const rows = m.rows;
    const positions = m.store.positions;
    const split = m.split;
    const hidden: usize = c.hidden;
    const a = c.hca;
    const ml = c.mla;
    const ix = c.index;
    const hd: usize = a.head_dim;
    const g_wide: usize = @as(usize, a.o_groups) * a.o_lora;
    const mrow: usize = @as(usize, ml.kv_lora) + ml.rope;
    const list = window.topk + window.window;
    const width = m.store.width();
    const hca_nch = (width + hca_cuda.hca.chunk - 1) / hca_cuda.hca.chunk;
    const hca_part = hca_nch * rows * a.heads;
    // the compressor's rows off their rings: a call's that wraps, a round's of several streams
    const wrapped: usize = if (m.store.stRing() < positions) rows else if (split) @min(rows, @import("batch.zig").max_rows) else 0;
    m.hb = .{
        .store = 0,
        .st = 0,
        .pos = 0,
        .block_pos = 0,
        .tok = try m.buf(rows * width * 4),
        .cnt = try m.buf(rows * 4),
        .freq = m.freq,
        .qr = try m.buf(rows * a.q_lora * 2),
        .kv = try m.buf(rows * hd * 2),
        .qrn = try m.buf(rows * a.q_lora * 2),
        .kvn = try m.buf(rows * hd * 2),
        .q = 0,
        .qn = 0,
        .o = 0,
        .ov = 0,
        .oi = 0,
        .zt = 0,
        .z = 0,
        .g = 0,
        .y = 0,
        .halves = 0,
        .parts = if (split) std.mem.zeroes(cuda.mla.Partials) else try parts(m, hca_part, hd),
        .st_wrap = if (wrapped > 0) try m.buf(wrapped * 2 * hd * 4) else 0,
    };
    if (!split) try fullHca(m, &m.hb, c, rows);
    const dsa_part = (list + 511) / 512 * rows * ml.heads;
    m.db = .{
        .cache = 0,
        .ixk = 0,
        .pos = 0,
        .icnt = 0,
        .inv = m.inv,
        .qr = try m.buf(rows * ml.q_lora * 2),
        .qrn = try m.buf(rows * ml.q_lora * 2),
        .kv = try m.buf(rows * mrow * 2),
        .kvc = try m.buf(rows * ml.kv_lora * 2),
        .kvn = try m.buf(rows * ml.kv_lora * 2),
        .q = if (split) 0 else try m.buf(rows * ml.heads * (@as(usize, ml.nope) + ml.rope) * 2),
        .qa = if (split) 0 else try m.buf(rows * ml.heads * mrow * 2),
        .ixk_raw = try m.buf(rows * ix.dim * 2),
        .qi_raw = try m.buf(rows * @as(usize, ix.heads) * ix.dim * 2),
        .qi = try m.buf(rows * @as(usize, ix.heads) * ix.dim * 2),
        .wts = try m.buf(rows * @as(usize, ix.heads) * 4),
        .scores = try m.buf(@min(rows, forward.score_rows) * positions * 4),
        .picks = try m.buf((rows + 1) / 2 * 2 * window.topk * 4), // two ranks' ceil(n / 2) rows (indexRows)
        .picked = try m.buf((rows + 1) / 2 * 2 * 4),
        .tok = try m.buf(rows * list * 4),
        .cnt = try m.buf(rows * 4),
        .ol = if (split) 0 else try m.buf(rows * ml.heads * ml.kv_lora * 2),
        .o = if (split) 0 else try m.buf(rows * ml.heads * ml.value * 2),
        .ov = if (split) 0 else try m.buf(rows * ml.heads * ml.value * 2),
        .g = if (split) 0 else try m.buf(rows * ml.heads * ml.value * 2),
        .y = if (split) 0 else try m.buf(rows * ml.heads * ml.value * 2),
        .halves = if (split) 0 else try m.buf(2 * rows * hidden * 4),
        .parts = if (split) std.mem.zeroes(cuda.mla.Partials) else try parts(m, dsa_part, ml.kv_lora),
    };
    const inter: usize = c.moe.dense_inter;
    m.fb = if (split) std.mem.zeroes(forward.DenseBufs) else .{
        .g = try m.buf(rows * inter * 2),
        .u = try m.buf(rows * inter * 2),
        .a = try m.buf(rows * inter * 2),
        .halves = try m.buf(2 * rows * hidden * 4),
    };
    if (split) {
        const z: usize = rows * @max(hd, ml.value) * hca_cuda.hca.vha_rank * 4;
        m.sb = .{ .zparts = try m.buf(2 * z), .zsum = try m.buf(z), .halves = try m.buf(2 * rows * hidden * 4) };
        const rh: usize = a.heads / 2;
        const hp = hca_nch * rows * rh;
        // The peer is attached later. Half weights fix the local rank. Full weights can run both.
        const first: usize = m.w.half orelse 0;
        const end = if (m.w.half == null) m.hr.len else first + 1;
        m.hr = std.mem.zeroes(@TypeOf(m.hr));
        m.dr = std.mem.zeroes(@TypeOf(m.dr));
        m.fr = std.mem.zeroes(@TypeOf(m.fr));
        for (m.hr[first..end]) |*r| r.* = .{
            .q = try m.buf(rows * rh * hd * 2),
            .qn = try m.buf(rows * rh * hd * 2),
            .o = try m.buf(rows * rh * hd * 2),
            .ov = try m.buf(rows * rh * hd * 2),
            .oi = try m.buf(rows * rh * hd * 2),
            .zt = try m.buf(rows * a.o_lora * 2),
            .z = try m.buf(rows * g_wide / 2 * 2),
            .g = try m.buf(rows * g_wide / 2 * 2),
            .y = try m.buf(rows * g_wide / 2 * 2),
            .parts = try parts(m, hp, hd),
        };
        const mh: usize = ml.heads / 2;
        const dp = (list + 511) / 512 * rows * mh;
        for (m.dr[first..end]) |*r| r.* = .{
            .q = try m.buf(rows * mh * (@as(usize, ml.nope) + ml.rope) * 2),
            .qa = try m.buf(rows * mh * mrow * 2),
            .ol = try m.buf(rows * mh * ml.kv_lora * 2),
            .o = try m.buf(rows * mh * ml.value * 2),
            .ov = try m.buf(rows * mh * ml.value * 2),
            .g = try m.buf(rows * mh * ml.value * 2),
            .y = try m.buf(rows * mh * ml.value * 2),
            .parts = try parts(m, dp, ml.kv_lora),
        };
        for (m.fr[first..end]) |*r| r.* = .{
            .g = try m.buf(rows * inter / 2 * 2),
            .u = try m.buf(rows * inter / 2 * 2),
            .a = try m.buf(rows * inter / 2 * 2),
        };
    }
}

/// DSpark attends with all heads even on a split target, but needs only its own block of work rows.
pub fn fullHca(owner: anytype, b: *forward.HcaBufs, c: *const config.Config, rows: usize) !void {
    const a = c.hca;
    const hd: usize = a.head_dim;
    const g_wide: usize = @as(usize, a.o_groups) * a.o_lora;
    const hidden: usize = c.hidden;
    const head_bytes = rows * a.heads * hd * 2;
    b.q = try owner.buf(head_bytes);
    b.qn = try owner.buf(head_bytes);
    b.o = try owner.buf(head_bytes);
    b.ov = try owner.buf(head_bytes);
    b.oi = try owner.buf(head_bytes);
    b.zt = try owner.buf(rows * a.o_lora * 2);
    b.z = try owner.buf(rows * g_wide * 2);
    b.g = try owner.buf(rows * g_wide * 2);
    b.y = try owner.buf(rows * g_wide * 2);
    b.halves = try owner.buf(2 * rows * hidden * 4);
}
