//! Ling's MLA prompt rows expanded: kv_b over cache rows, flash tiles.

// Per head 192 q.k dims and 128 v dims a key instead of the absorbed 576 + 512; decode windows stay absorbed.
const std = @import("std");
const cuda = @import("cuda");
const graph = @import("graph.zig");
const weights = @import("weights.zig");
const state = @import("state.zig");
const block_kda = @import("block_kda.zig");

const Ops = graph.Ops;
const latent = graph.latent;
const kw = state.cache_width;

/// tf_ling_pattn's dynamic shared bytes: two stages of 64 keys, 192 + 128 bf16 dims each.
pub const smem: u32 = 2 * 64 * (24 + 16) * 16;
/// Query rows a tf_ling_pattn block takes.
pub const block_rows = 128;
/// The fp32 carry a row and head keeps between key blocks: o [128], then m and l.
pub const carry_bytes = 128 * 4 + 2 * 4;

comptime {
    std.debug.assert(carry_bytes <= state.ol_head_bytes); // the carry fits b.ol's share of a row and head
}

/// Whether the fp32 carry of `rows` x `heads` at `ol` overlaps the bf16 output rows at `vn`.
pub fn carryOverlaps(ol: u64, vn: u64, rows: usize, heads: usize) bool {
    return ol < vn + rows * heads * 128 * 2 and vn < ol + rows * heads * carry_bytes;
}

/// Whether MLA rows take the expanded form: prompt rows (a split cache's need a 1,024-row scratch: two pages).
pub fn takes(o: Ops, b: *const state.Buffers, split: bool) bool {
    return o.prompt and b.prompt and (!split or b.rows >= 2 * latent.chunk);
}

/// Keys one expansion holds: the scratch's absorbed-query area (rows x heads x 576 bf16) as [2 rows][heads][256] bf16.
pub fn blockKeys(b: *const state.Buffers) usize {
    return 2 * b.rows;
}

/// Keys and values [n][heads][256] from latent rows through kv_b's bf16 copies (tf_ling_kvb), TF_LING_MLA_FAST=1.
pub fn keys(o: Ops, rows_at: u64, n: usize, ab: graph.Absorb, heads: usize, out: u64) !void {
    var x: cuda.Args = .{};
    inline for (.{ rows_at, ab.wk, ab.wv, out }) |v| x.add(v);
    inline for (.{ n, kw, heads }) |v| x.add(@as(c_int, @intCast(v)));
    const grid: cuda.launch.Dim3 = .{ .x = @intCast((n + 127) / 128), .y = @intCast(2 * heads) };
    try cuda.launch.launch(o.m.kvb, .{ .grid = grid, .block = .{ .x = 256 } }, o.s, &x);
}

/// Segment `sg`'s rows (q roped in b.q) over its cache through its own rows into b.vn.
pub fn attend(o: Ops, b: *const state.Buffers, a: weights.Mla, g: *const graph.Graph, mi: usize, sg: block_kda.Seg, scale: f32) !void {
    const H: usize = g.w.config.mla_heads;
    const st = sg.st;
    const end = st.pos + sg.rows;
    const split = g.split;
    if (split) |s| if (s.world != 2 or g.tp == null) return error.BadWorld;
    const kb = if (split != null) 2 * latent.chunk else blockKeys(b);
    // b.ol is a buffer of its own, apart from b.vn; the expanded form runs no absorbed attention or expand_v on it
    const co = b.ol; // fp32 carry o [rows][heads][128], then m and l [rows][heads]
    const cm = co + b.rows * H * 128 * 4;
    const cl = cm + b.rows * H * 4;
    if (carryOverlaps(co, b.vn, b.rows, H)) return error.CarryOverlapsOutput;
    const cache = st.cacheAt(mi);
    var k0: usize = 0;
    while (k0 < end) : (k0 += kb) {
        const n = @min(kb, end - k0);
        var rows_at = cache + k0 * kw * 2;
        if (split != null) { // page k0 / 1,024 of each rank: chunks 2j and 2j + 1, positions k0 .. k0 + 1,024, in b.lat
            const page = latent.chunk * kw * 2;
            try g.tp.?.allGather(o.s, cache + (k0 / kb) * page, b.lat, page);
            rows_at = b.lat;
        }
        // b.qa holds this block's n keys and values; the kernel zero-fills keys past n and masks rows past sg.rows
        if (o.m.ling.path.keys == .kvb) try keys(o, rows_at, n, g.absorb[mi], H, b.qa) else {
            var j: usize = 0; // kv_b on the decode lane, as the absorbed copies were made
            while (j < n) : (j += b.rows) {
                try o.lane(a.kv_b, rows_at + j * kw * 2, kw, @min(b.rows, n - j), b.qa + j * H * 256 * 2);
            }
        }
        var x: cuda.Args = .{};
        inline for (.{ b.q + sg.row0 * H * 192 * 2, b.qa, rows_at, co, cm, cl, b.vn + sg.row0 * H * 128 * 2 }) |v| x.add(v);
        inline for (.{ sg.rows, H, n, k0, st.pos }) |v| x.add(@as(c_int, @intCast(v)));
        x.add(scale);
        x.add(@as(c_int, @intFromBool(k0 == 0)));
        x.add(@as(c_int, @intFromBool(k0 + kb >= end)));
        const grid: cuda.launch.Dim3 = .{ .x = @intCast((sg.rows + block_rows - 1) / block_rows), .y = @intCast(H) };
        try cuda.launch.launch(o.m.pattn, .{ .grid = grid, .block = .{ .x = 256 }, .shared = smem }, o.s, &x);
    }
}
