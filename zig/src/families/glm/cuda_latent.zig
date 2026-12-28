//! GLM's MLA on the latent cache (DSA layers), BF16 row by row: 512 wide, or 576 with full GLM-5.3's roped key columns.

const std = @import("std");
const cuda = @import("cuda");
const cuda_pdl = @import("cuda_pdl.zig");
const glue = @import("cuda_glue.zig");

/// latent.CHUNK, KT, HB, HB_WIDE, PROMPT_ROWS, PROMPT_RB.
pub const chunk = 512;
pub const key_tile = 32;
pub const heads_tile = 16;
pub const heads_tile_wide = 32;
pub const prompt_rows = 64;
pub const prompt_rb = 64;

/// latent.head_block: a rank's 32 heads a program in prompt chunks (each key read once), 16 in decode windows.
pub fn headBlock(rows: usize) usize {
    return if (rows >= 64) heads_tile_wide else heads_tile;
}

/// The latent's width, and the roped key columns a full GLM-5.3 row carries past it (cuda.mla's).
pub const latent_width = 512;
pub const rope_width = cuda.mla.rope_width;
pub const roped_row = latent_width + rope_width;

/// headBlock for rows `row` wide: roped rows keep 16 heads, as wide_smem<32, 64>() is past a block's shared memory.
pub fn headBlockFor(rows: usize, row: usize) usize {
    return if (row == roped_row) heads_tile else headBlock(rows);
}

/// The roped key columns of a q and key row: none at 512 (GLM-5.3-Flash), 64 at 576 (full GLM-5.3).
fn ropeOf(row: usize) !usize {
    return switch (row) {
        latent_width => 0,
        roped_row => rope_width,
        else => error.LatentShape,
    };
}

/// The roped image a roped row's call takes.
fn roped(set: glue.Set) !*const cuda.mla.Mla {
    return set.mla orelse error.NoRopedKernels;
}

/// latent.chunks_for: 512-key chunks to cover `length` keys.
pub fn chunksFor(length: usize) usize {
    return (length + chunk - 1) / chunk;
}

fn cdiv(a: usize, b: usize) u32 {
    return @intCast((a + b - 1) / b);
}

/// latent.absorb_q (BF16 kv_b): out [rows][heads][lw + rd] = q [rows][heads][d + rd] . wk, fp32; rd roped columns.
pub fn absorbQ(set: glue.Set, stream: cuda.Stream, q: u64, wk: u64, out: u64, rows: usize, heads: usize, d: usize, rd: usize, lw: usize) !void {
    if (rd != 0) {
        if (rd != rope_width or d != cuda.mla.glm_nope) return error.LatentShape;
        return (try roped(set)).absorbQ(stream, q, d + rd, wk, out, lw + rd, rows, heads, d, lw);
    }
    if (d != 256 or lw != 512) return error.LatentShape;
    try rowBlocks(set.glue.absorb_q, stream, q, wk, out, rows, heads, lw / 32);
}

/// Where rope turns a row's 64 columns: from x + r x_row + h x_head into out + r o_row + h o_head (bf16 elements).
pub const RopeRows = cuda.mla.RopeRows;

/// The GPT-J pairs of `heads` heads a row at device i32 pos + r, fp32 frequencies `inv` [32] (no YaRN factor).
pub fn rope(set: glue.Set, stream: cuda.Stream, v: RopeRows, rows: usize, heads: usize, pos: u64, inv: u64) !void {
    if (inv == 0) return error.NoRopeFreqs;
    try (try roped(set)).rope(stream, v, rows, heads, pos, inv, 1);
}

/// The absorb and expand launches: rows in one block in decode windows, prompt_rb a block in prompt chunks.
fn rowBlocks(f: cuda.Function, stream: cuda.Stream, in: u64, w: u64, out: u64, rows: usize, heads: usize, cols: usize) !void {
    const rb = if (rows >= prompt_rows) prompt_rb else rows;
    var a: cuda.Args = .{};
    inline for (.{ in, w, out, @as(i64, @intCast(rows)), @as(i64, @intCast(heads)), @as(i64, @intCast(rb)) }) |v| a.add(v);
    try cuda_pdl.launch(f, .{ .grid = .{ .x = @intCast(heads), .y = @intCast(cols), .z = cdiv(rows, rb) }, .block = .{ .x = 128 } }, stream, &a);
}

/// latent.expand_v (BF16 kv_b): out [rows][heads][dv] bf16 = o_lat [rows][heads][lw] . wv [heads][dv][lw].
pub fn expandV(set: glue.Set, stream: cuda.Stream, ol: u64, wv: u64, out: u64, rows: usize, heads: usize, dv: usize, lw: usize) !void {
    if (dv != 256 or lw != 512) return error.LatentShape;
    try rowBlocks(set.glue.expand_v, stream, ol, wv, out, rows, heads, dv / 16);
}

/// A latent cache holds BF16 rows, or E4M3 rows followed by one FP32 scale per row.
pub fn cacheBytes(capacity: usize, lw: usize, kv8: bool) !usize {
    if (kv8 and lw != 512) return error.LatentShape;
    const row = if (kv8) try std.math.add(usize, lw, 4) else try std.math.mul(usize, lw, 2);
    return std.math.mul(usize, capacity, row);
}

/// On pages: table (i32 page ids), byte/row page steps, and `logical` (sparse lists stay positions for paged E4M3).
pub const Table = struct { pt: u64 = 0, ps: u64 = 0, page_rows: u64 = 0, logical: bool = false };

/// BF16 rows through `t`, or E4M3 codes and scales (scales nonzero), contiguous or on KV pages (`t.pt` nonzero).
pub fn latentWriteFormat(set: glue.Set, stream: cuda.Stream, lat: u64, lat_stride: usize, cache: u64, scales: u64, t: Table, pos: u64, rows: usize, lw: usize) !void {
    if (scales == 0) return latentWrite(set, stream, lat, lat_stride, cache, t, pos, rows, lw);
    if (lw != 512) return error.LatentShape;
    var a: cuda.Args = .{};
    inline for (.{ lat, @as(i64, @intCast(lat_stride)), cache, scales, pos }) |v| a.add(v);
    if (t.pt != 0) {
        a.add(t.pt);
        a.add(@as(i64, @intCast(t.ps)));
    }
    const f = if (t.pt != 0) set.glue.lat_write_fp8_paged else set.glue.lat_write_fp8;
    try cuda_pdl.launch(f, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 512 } }, stream, &a);
}

/// latent.latent_write: rows of `lat` (stride `lat_stride`) into slots pos .. pos + rows - 1 (pos an i32 on device).
pub fn latentWrite(set: glue.Set, stream: cuda.Stream, lat: u64, lat_stride: usize, cache: u64, t: Table, pos: u64, rows: usize, lw: usize) !void {
    var a: cuda.Args = .{};
    inline for (.{ lat, @as(i64, @intCast(lat_stride)), cache, pos, @as(i64, @intCast(lw)), t.pt, @as(i64, @intCast(t.ps)) }) |v| a.add(v);
    try cuda_pdl.launch(set.glue.lat_write, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 128 } }, stream, &a);
}

/// The chunk partials of one attention call: po fp32 [nch][rows][heads][512], pm and pl fp32 [nch][rows][heads].
pub const Partials = struct { po: u64, pm: u64, pl: u64 };

/// latent.attention: causal qa over the cache in `nch` 512-key chunks into out bf16; `dummy`: the merge's count i32.
pub fn attention(set: glue.Set, stream: cuda.Stream, qa: u64, cache: u64, t: Table, pos: u64, p: Partials, out: u64, dummy: u64, rows: usize, heads: usize, lw: usize, nch: usize, scale: f32, hb: usize) !void {
    return attentionFormat(set, stream, qa, cache, 0, t, pos, p, out, dummy, rows, heads, lw, nch, scale, hb);
}

pub fn attentionFormat(set: glue.Set, stream: cuda.Stream, qa: u64, cache: u64, scales: u64, t: Table, pos: u64, p: Partials, out: u64, dummy: u64, rows: usize, heads: usize, lw: usize, nch: usize, scale: f32, hb: usize) !void {
    if (fuses(set.mla_ovn, rows, hb, lw, scales, t, false)) return fused(set, stream, qa, cache, scales, t, pos, 0, 0, out, rows, heads, lw, nch, 0, scale, false);
    try chunks(set, stream, qa, cache, scales, t, pos, 0, 0, p, rows, heads, lw, nch, 0, scale, hb, false);
    try merge(set, stream, p, out, dummy, rows, heads, lw, nch, false);
}

/// latent._dense_chunks/_sparse_chunks; BF16 and paged E4M3 pass page table `t.pt` and byte step `t.ps`.
fn chunks(set: glue.Set, stream: cuda.Stream, qa: u64, cache: u64, scales: u64, t: Table, pos: u64, tokens: u64, counts: u64, p: Partials, rows: usize, heads: usize, lw: usize, nch: usize, w: usize, scale: f32, hb: usize, sparse: bool) !void {
    const rope_cols = try ropeOf(lw);
    const kv8 = scales != 0;
    const paged8 = kv8 and t.pt != 0;
    if (rope_cols != 0) {
        if (kv8) return error.LatentShape; // the E4M3 cache holds the latent alone
        if (hb != heads_tile) return error.HeadBlock;
        const on: cuda.mla.On = .{ .pt = t.pt, .ps = t.ps, .tokens = tokens, .counts = counts, .w = w, .sparse = sparse };
        return (try roped(set)).chunksOn(stream, qa, cache, pos, on, .{ .po = p.po, .pm = p.pm, .pl = p.pl }, rows, heads, nch, scale);
    }
    // a paged sparse list's units are the kernel's: positions for E4M3 (Table.logical), the BF16 rows otherwise
    if (sparse and t.pt != 0 and t.logical != paged8) return error.TokenUnits;
    const s = set.mla_ovn.skip; // TF_GLM_OVN_MLA_FUSEMERGE: the same partials from the tiles up to each chunk's last key
    const f = switch (hb) {
        heads_tile => if (!kv8) (if (s) set.glue.chunks_16_skip else set.glue.chunks_16) else if (paged8) (if (s) set.glue.chunks_16_fp8_paged_skip else set.glue.chunks_16_fp8_paged) else if (s) set.glue.chunks_16_fp8_skip else set.glue.chunks_16_fp8,
        heads_tile_wide => if (!kv8) (if (s) set.glue.chunks_32_skip else set.glue.chunks_32) else if (paged8) (if (s) set.glue.chunks_32_fp8_paged_skip else set.glue.chunks_32_fp8_paged) else if (s) set.glue.chunks_32_fp8_skip else set.glue.chunks_32_fp8,
        else => return error.HeadBlock,
    };
    var a: cuda.Args = .{};
    a.add(qa);
    a.add(cache);
    if (kv8) a.add(scales);
    inline for (.{ pos, tokens, counts, p.po, p.pm, p.pl, @as(i64, @intCast(rows)), @as(i64, @intCast(heads)), @as(i64, @intCast(w)), scale, @as(c_int, @intFromBool(sparse)) }) |v| a.add(v);
    if (!kv8 or paged8) {
        a.add(t.pt);
        a.add(@as(i64, @intCast(t.ps)));
    }
    const shared = if (hb == heads_tile_wide) glue.chunksSmem(heads_tile_wide) else glue.chunksSmem(heads_tile);
    try cuda_pdl.launch(f, .{ .grid = .{ .x = @intCast(rows), .y = cdiv(heads, hb), .z = @intCast(nch) }, .block = .{ .x = 256 }, .shared = shared }, stream, &a);
}

/// latent.sparse_attention: rows with counts > 0 over their selected tokens (i32 [rows][w]); others left alone.
pub fn sparseAttention(set: glue.Set, stream: cuda.Stream, qa: u64, cache: u64, t: Table, tokens: u64, counts: u64, w: usize, p: Partials, out: u64, rows: usize, heads: usize, lw: usize, scale: f32) !void {
    return sparseAttentionFormat(set, stream, qa, cache, 0, t, tokens, counts, w, p, out, rows, heads, lw, scale);
}

pub fn sparseAttentionFormat(set: glue.Set, stream: cuda.Stream, qa: u64, cache: u64, scales: u64, t: Table, tokens: u64, counts: u64, w: usize, p: Partials, out: u64, rows: usize, heads: usize, lw: usize, scale: f32) !void {
    const nch = chunksFor(w);
    // A short TP=3 window fits one head block per row and chunk instead of two on GB10.
    const wide = set.mla_ovn.gb10 and !set.prompt and lw == latent_width and nch == 5 and
        rows >= 5 and rows <= 7 and heads > heads_tile and heads <= 24;
    const hb = if (wide) heads_tile_wide else headBlockFor(rows, lw);
    if (fuses(set.mla_ovn, rows, hb, lw, scales, t, true)) return fused(set, stream, qa, cache, scales, t, 0, tokens, counts, out, rows, heads, lw, nch, w, scale, true);
    try chunks(set, stream, qa, cache, scales, t, 0, tokens, counts, p, rows, heads, lw, nch, w, scale, hb, true);
    try merge(set, stream, p, out, counts, rows, heads, lw, nch, true);
}

/// TF_GLM_OVN_MLA_FUSEMERGE: whether this launch is one A covers; everything else keeps upstream's own kernels.
fn fuses(m: glue.Mla, rows: usize, hb: usize, lw: usize, scales: u64, t: Table, sparse: bool) bool {
    // the fused entry is 32-head, 512-wide, from fuse_rows rows: roped rows (576) keep 16-head tiles and the merge
    if (m.fuse_rows == 0 or rows < m.fuse_rows or hb != heads_tile_wide or lw != latent_width) return false;
    if (sparse and t.pt != 0 and t.logical != (scales != 0)) return false; // as chunks(): the sparse list's units
    return true;
}

/// Chunks and merge in one launch (glm_glue_attn_ovn.cuh): one block per row and 32 heads walks chunks.
fn fused(set: glue.Set, stream: cuda.Stream, qa: u64, cache: u64, scales: u64, t: Table, pos: u64, tokens: u64, counts: u64, out: u64, rows: usize, heads: usize, lw: usize, nch: usize, w: usize, scale: f32, sparse: bool) !void {
    if (lw != 512) return error.LatentShape;
    const f = if (scales == 0) set.glue.chunks_32_fused else if (t.pt != 0) set.glue.chunks_32_fp8_paged_fused else set.glue.chunks_32_fp8_fused;
    var a: cuda.Args = .{};
    a.add(qa);
    a.add(cache);
    if (scales != 0) a.add(scales);
    inline for (.{ pos, tokens, counts, out, @as(i64, @intCast(rows)), @as(i64, @intCast(heads)), @as(i64, @intCast(w)), scale, @as(c_int, @intFromBool(sparse)) }) |v| a.add(v);
    if (scales == 0 or t.pt != 0) {
        a.add(t.pt);
        a.add(@as(i64, @intCast(t.ps)));
    }
    a.add(@as(c_int, @intCast(nch)));
    try cuda_pdl.launch(f, .{ .grid = .{ .x = @intCast(rows), .y = cdiv(heads, heads_tile_wide) }, .block = .{ .x = 256 }, .shared = glue.chunksSmem(heads_tile_wide) }, stream, &a);
}

/// The partials and out hold the latent alone (the roped columns score, the values are the latent's).
pub fn merge(set: glue.Set, stream: cuda.Stream, p: Partials, out: u64, counts: u64, rows: usize, heads: usize, lw: usize, nch: usize, sparse: bool) !void {
    _ = try ropeOf(lw);
    var a: cuda.Args = .{};
    inline for (.{ p.po, p.pm, p.pl, out, counts, @as(i64, @intCast(rows)), @as(i64, @intCast(heads)), @as(c_int, @intCast(nch)), @as(c_int, @intFromBool(sparse)) }) |v| a.add(v);
    try cuda_pdl.launch(set.glue.merge, .{ .grid = .{ .x = @intCast(rows), .y = @intCast(heads) }, .block = .{ .x = 128 } }, stream, &a);
}

test "latent.py's tiling rules" {
    try std.testing.expectEqual(@as(usize, 16), headBlock(8));
    try std.testing.expectEqual(@as(usize, 32), headBlock(64));
    try std.testing.expectEqual(@as(usize, 3), chunksFor(1025));
    try std.testing.expectEqual(@as(usize, 1), chunksFor(512));
}
