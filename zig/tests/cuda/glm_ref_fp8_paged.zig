//! The knob's paged E4M3 forms against upstream's own kernels: one page table, one cache, byte-identical output.
const std = @import("std");
const glm = @import("glm_cuda");
const check = @import("check.zig");
const ref = @import("glm_ref_tests.zig");
const attn = @import("glm_ref_attn.zig");
const Rig = @import("quant_ref_tests.zig").RigT;
const latent = glm.latent;
const codec = glm.kv8_ref;
const lw = 512;
const heads = 32;

fn partials(r: *Rig, chunks: usize, rows: usize) !latent.Partials {
    return .{ .po = try r.zeros(chunks * rows * heads * lw * 4), .pm = try r.zeros(chunks * rows * heads * 4), .pl = try r.zeros(chunks * rows * heads * 4) };
}

fn position(r: *Rig, value: usize) !u64 {
    const p: i32 = @intCast(value);
    return r.dev(std.mem.asBytes(&p));
}

/// A paged E4M3 arena as Shape.placeCache lays it: page p's codes at cache + p*page_bytes, one fp32 scale a row after.
const Arena = struct {
    cache: u64,
    scales: u64,
    table: u64,
    page_bytes: u64,
    pages: usize,

    fn make(r: *Rig, rows: usize, ids: []const i32) !Arena {
        const pages = (rows + latent.chunk - 1) / latent.chunk;
        // 512 rows of codes then 512 fp32 scales, padded to whole latent rows (1024-byte units here)
        const page_bytes: u64 = @intCast(latent.chunk * (lw + 4));
        const cache = try r.zeros(@intCast((pages + 3) * page_bytes));
        return .{ .cache = cache, .scales = cache + latent.chunk * lw, .table = try r.dev(std.mem.sliceAsBytes(ids)), .page_bytes = page_bytes, .pages = pages };
    }

    fn table_of(self: Arena) latent.Table {
        return .{ .pt = self.table, .ps = self.page_bytes, .page_rows = latent.chunk };
    }

    /// A row's scale, read from the page its table entry names.
    fn scaleOf(self: Arena, r: *Rig, at: usize, ids: []const i32) !f32 {
        const page = @as(u64, @intCast(ids[at / latent.chunk])) * self.page_bytes;
        const row = at % latent.chunk;
        return std.mem.bytesToValue(f32, (try r.back(self.scales + page + @as(u64, @intCast(row)) * 4, 4))[0..4]);
    }
};

/// Page ids 0 .. pages + 2 shuffled: the table is out of order and skips some pages, as TF_KV_PAGES' pool is.
fn shuffledIds(r: *Rig, pages: usize) ![]i32 {
    const all = try r.a.alloc(i32, pages + 3);
    for (all, 0..) |*v, i| v.* = @intCast(i);
    r.rng.shuffle(i32, all);
    return all[0..pages];
}

/// `keys` logical rows of E4M3 codes and scales written through an out-of-order page table, host-decoded in f64.
const Paged = struct { arena: Arena, ids: []const i32, cd: []f64 };

fn pagedCache(r: *Rig, set: glm.glue.Set, keys: usize) !Paged {
    const pages = (keys + latent.chunk - 1) / latent.chunk;
    const ids = try shuffledIds(r, pages);
    const arena = try Arena.make(r, keys, ids);
    const x = try r.bfs(keys * lw, 1.0);
    const input = try r.dev(std.mem.sliceAsBytes(x));
    try latent.latentWriteFormat(set, r.s, input, lw, arena.cache, arena.scales, arena.table_of(), try position(r, 0), keys, lw);
    const codes = try r.back(arena.cache, (pages + 3) * @as(usize, @intCast(arena.page_bytes)));
    const cd = try r.a.alloc(f64, keys * lw);
    for (0..keys) |row| {
        const page = @as(usize, @intCast(ids[row / latent.chunk])) * @as(usize, @intCast(arena.page_bytes));
        const scale = try arena.scaleOf(r, row, ids);
        for (0..lw) |col| {
            const code = codes[page + (row % latent.chunk) * lw + col];
            cd[row * lw + col] = codec.bf(codec.decoded(code, scale));
        }
    }
    return .{ .arena = arena, .ids = ids, .cd = cd };
}

fn knobOn(ks: *const glm.glue.Kernels) glm.glue.Set {
    return .{ .glue = ks, .mla_ovn = .{ .fuse_rows = latent.prompt_rows, .skip = true } };
}

/// Upstream's `_fp8_paged` vs the knob's bounded and fused forms: the same output, keys through the page table.
pub fn run(r: *Rig, ks: *const glm.glue.Kernels) !void {
    const off: glm.glue.Set = .{ .glue = ks };
    const on = knobOn(ks);
    // 1,500 rows: three chunks, so a fused launch walks more than one; 70 prompt rows fuse (>= prompt_rows).
    const keys: usize = 1500;
    const c = try pagedCache(r, off, keys);
    const nch = latent.chunksFor(keys);

    // 1. a decode window (3 rows, 16-head blocks): upstream's chunks+merge vs the knob's bounded forms, same cache
    const q3 = try r.bfs(3 * heads * lw, 1.0);
    const dq3 = try r.dev(std.mem.sliceAsBytes(q3));
    const at3 = try position(r, keys - 3);
    const off3 = try r.zeros(3 * heads * lw * 2);
    const on3 = try r.zeros(3 * heads * lw * 2);
    try latent.attentionFormat(off, r.s, dq3, c.arena.cache, c.arena.scales, c.arena.table_of(), at3, try partials(r, nch, 3), off3, try r.zeros(4), 3, heads, lw, nch, 0.125, latent.heads_tile);
    try latent.attentionFormat(on, r.s, dq3, c.arena.cache, c.arena.scales, c.arena.table_of(), at3, try partials(r, nch, 3), on3, try r.zeros(4), 3, heads, lw, nch, 0.125, latent.heads_tile);
    try check.sameBytes("GLM paged FP8: the bounded chunk entry equals upstream's on a decode window", try r.back(on3, 3 * heads * lw * 2), try r.back(off3, 3 * heads * lw * 2));

    // 2. prompt rows (70, 32-head blocks): upstream's paged chunks+merge vs the knob's fused launch, both vs FP64
    const rows = 70;
    const pos70 = keys - rows;
    const q = try r.bfs(rows * heads * lw, 1.0);
    const dq = try r.dev(std.mem.sliceAsBytes(q));
    const at70 = try position(r, pos70);
    const sets = try r.a.alloc([]const u32, rows);
    for (sets, 0..) |*slot, row| {
        const ids = try r.a.alloc(u32, pos70 + row + 1);
        for (ids, 0..) |*id, i| id.* = @intCast(i);
        slot.* = ids;
    }
    const want = try attn.reference(r, q, c.cd, sets, 0.125);
    const off70 = try r.zeros(rows * heads * lw * 2);
    const on70 = try r.zeros(rows * heads * lw * 2);
    try latent.attentionFormat(off, r.s, dq, c.arena.cache, c.arena.scales, c.arena.table_of(), at70, try partials(r, nch, rows), off70, try r.zeros(4), rows, heads, lw, nch, 0.125, latent.heads_tile_wide);
    try latent.attentionFormat(on, r.s, dq, c.arena.cache, c.arena.scales, c.arena.table_of(), at70, try partials(r, nch, rows), on70, try r.zeros(4), rows, heads, lw, nch, 0.125, latent.heads_tile_wide);
    const on_bytes = try r.back(on70, rows * heads * lw * 2);
    try check.sameBytes("GLM paged FP8: the fused launch equals upstream's chunks and merge on 32-head prompt rows", on_bytes, try r.back(off70, rows * heads * lw * 2));
    try ref.closeCols(r, "GLM paged FP8 fused attention vs FP64", on70, false, want.want, want.tol, lw);

    // 3. the fused launch reads the page table, not row order: the identity table must give a different answer
    const identity = try r.a.alloc(i32, c.arena.pages);
    for (identity, 0..) |*v, i| v.* = @intCast(i);
    const ident_table = try r.dev(std.mem.sliceAsBytes(identity));
    const wrong = try r.zeros(rows * heads * lw * 2);
    try latent.attentionFormat(on, r.s, dq, c.arena.cache, c.arena.scales, .{ .pt = ident_table, .ps = c.arena.page_bytes, .page_rows = latent.chunk }, at70, try partials(r, nch, rows), wrong, try r.zeros(4), rows, heads, lw, nch, 0.125, latent.heads_tile_wide);
    try check.expect(!std.mem.eql(u8, try r.back(wrong, rows * heads * lw * 2), on_bytes), "GLM paged FP8: the fused launch reads keys through the page table, not in row order (a row-order read must differ)", .{});

    // 4. sparse over a logical token list: the fused entry's token units are positions, as the paged entries' are
    const tokens = [_]i32{ 0, -1, -1, -1, -1, -1, 0, 1, 2 };
    const counts = [_]i32{ 1, 0, 3 };
    const dt = try r.dev(std.mem.asBytes(&tokens));
    const dc = try r.dev(std.mem.asBytes(&counts));
    const logical = latent.Table{ .pt = c.arena.table, .ps = c.arena.page_bytes, .page_rows = latent.chunk, .logical = true };
    const sp_off = try r.zeros(3 * heads * lw * 2);
    const sp_on = try r.zeros(3 * heads * lw * 2);
    try latent.sparseAttentionFormat(off, r.s, dq3, c.arena.cache, c.arena.scales, logical, dt, dc, 3, try partials(r, 1, 3), sp_off, 3, heads, lw, 0.125);
    try latent.sparseAttentionFormat(on, r.s, dq3, c.arena.cache, c.arena.scales, logical, dt, dc, 3, try partials(r, 1, 3), sp_on, 3, heads, lw, 0.125);
    try check.sameBytes("GLM paged FP8: the bounded sparse entry equals upstream's over a logical token list", try r.back(sp_on, 3 * heads * lw * 2), try r.back(sp_off, 3 * heads * lw * 2));

    check.pass("GLM paged FP8: knob-on bounded and fused forms equal upstream's kernels byte for byte, read the page table, and stay within FP64 tolerance", .{});
}
