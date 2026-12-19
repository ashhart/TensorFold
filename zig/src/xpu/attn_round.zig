//! One rank's decode attention launches: main's attn_decode and attn_merge, or XPU_ATTN_PREF's prefix composition.
const ze = @import("ze");
const q = @import("qwen27.zig");
const fwd = @import("forward.zig");
const Dev = @import("dev.zig").Dev;

pub const PREMIN = 1024; // decode.cl's PREMIN: XPU_ATTN_PREF leaves rows below it on the slices
const SPLIT = q.SPLIT;
const scale: f32 = 1.0 / 16.0;

/// A round's rows and positions, its tree or chain tables, and the multi-stream tables (null for one stream).
pub const Round = struct {
    T: u32,
    p0: u32,
    ns: u32, // attn_decode's slices over the round's context
    multi_max_pos: ?u32,
    tree_mode: bool,
    tree: ?*anyopaque,
    table: *anyopaque,
    mt: ?*anyopaque,
    mpos: ?*anyopaque,
};

/// The chunk size a round uses: XPU_ATTN_PREF, except on multi-stream tree rounds (0: main's pair).
pub fn chunkSize(r: Round) u32 {
    return if (r.multi_max_pos == null or !r.tree_mode) q.attn_pref else 0;
}

/// Prefix chunks a round launches when its rows reach `last`; 0 keeps main's attn_decode and attn_merge.
pub fn chunks(pre: u32, last: u32) u32 {
    return if (pre != 0 and last >= PREMIN + 16) (last - 16) / pre else 0;
}

/// The highest position a row of the round reads: no row is past it.
pub fn topOf(r: Round) u32 {
    return if (r.multi_max_pos) |mp| mp else r.p0 + 15;
}

/// A row's slices past its prefix, at chunk size `pre`.
pub fn tailSlices(pre: u32) u32 {
    return (@max(pre, PREMIN) + 16 + SPLIT - 1) / SPLIT;
}

/// The round's attention into a.y from the cache rows kc and vc; arguments as forward.zig set them before the split.
pub fn decode(d: *Dev, a: *const fwd.Acts, kc: *anyopaque, vc: *anyopaque, r: Round) !void {
    const sh = q.tpShape();
    const multi = r.multi_max_pos != null;
    const pre = chunkSize(r);
    const nch = chunks(pre, topOf(r));
    const t32: i32 = @intCast(r.T);
    const p0: i32 = @intCast(r.p0);
    if (nch == 0) {
        // One stream, bf16 cache, TP 1: attn_decode's bytes with those branches fixed at compile time
        const k = if (!multi and fwd.kvCap() == 0 and q.TP == 1) d.k.attn_decode1 else d.k.attn_decode;
        try d.launch(k, .{ .x = r.T, .y = sh.akv, .z = r.ns }, .{ a.q, kc, vc, a.pm, a.pl, a.po, p0, @as(i32, @intCast(r.ns)), scale, if (multi) r.tree else r.table, r.mt, r.mpos, fwd.kvCap() });
        return d.launch(d.k.attn_merge, .{ .x = sh.aq * 16, .y = r.T }, .{ a.pm, a.pl, a.po, a.y, p0, @as(i32, @intCast(r.ns)), r.table, r.mpos });
    }
    const npc: i32 = @intCast(q.MAX_CTX / pre + 1);
    const nst = tailSlices(pre);
    const ch: i32 = @intCast(pre);
    const pg: ze.GroupCount = .{ .x = if (multi) r.T else (r.T * 6 + 7) / 8, .y = sh.akv, .z = nch };
    if (q.kv_i8)
        try d.launch(d.k.attn_pref8, pg, .{ a.q, kc, vc, a.pmp, a.plp, a.pop, t32, npc, ch, scale, r.mt, r.mpos, fwd.kvCap() })
    else
        try d.launch(d.k.attn_pref, pg, .{ a.q, kc, vc, a.pmp, a.plp, a.pop, t32, npc, ch, scale, r.mt, r.mpos });
    try d.launch(d.k.attn_tail, .{ .x = r.T, .y = sh.akv, .z = nst }, .{ a.q, kc, vc, a.pm, a.pl, a.po, p0, @as(i32, @intCast(nst)), scale, if (multi) r.tree else r.table, r.mt, r.mpos, fwd.kvCap(), ch });
    try d.launch(d.k.attn_merge2, .{ .x = sh.aq, .y = r.T }, .{ a.pmp, a.plp, a.pop, a.pm, a.pl, a.po, a.y, p0, npc, ch, @as(i32, @intCast(nst)), r.table, r.mpos });
}
