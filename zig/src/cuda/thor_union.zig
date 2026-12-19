//! Opt-in Thor (sm_110) exact 262K sparse block-union pre-pass: admission, layout, and bit-exact host oracle.
const std = @import("std");
const sys = @import("sys");

pub const flag = "TF_THOR_UNION";
pub const symbol: [:0]const u8 = "tf_thor_union";
pub const capability: u32 = 110;
pub const rows_per_group: usize = 10;
pub const row_slots: usize = rows_per_group + 1;
pub const block_keys: usize = 4;
pub const threads: u32 = 512;
pub const bitmap_words: usize = 2048;
pub const max_blocks: usize = bitmap_words * 32;
pub const max_keys: usize = max_blocks * block_keys;
pub const union_max_blocks: usize = 5136;
pub const union_max_keys: usize = union_max_blocks * block_keys;
pub const bit_words: usize = union_max_blocks / 8;

pub const Layout = struct {
    groups: usize,
    pt_len: usize,
    seqk_len: usize,
    cuq_len: usize,
    bits_len: usize,
};

pub const ReferenceOut = struct {
    pt: []i32,
    seqk: []i32,
    cuq: []i32,
    bits: []u32,
};

/// True only when TF_THOR_UNION=1 is explicitly opted in and dense/unbounded context fits the union capacity.
pub fn requested(cap: u32, rows: usize, total_keys: usize) !bool {
    return try sys.environment.read(bool, flag, false) and admits(cap, rows, total_keys);
}

/// True when TF_THOR_UNION=1 is opted in and a sparse batch fits sm_110's 262K index space and union block cap.
pub fn requestedSparse(cap: u32, rows: usize, total_keys: usize, max_union_blocks: usize) !bool {
    return try sys.environment.read(bool, flag, false) and admitsSparse(cap, rows, total_keys, max_union_blocks);
}

/// Admits sm_110 with at least one row when total context fits the 20,544-key union capacity without clipping.
pub fn admits(cap: u32, rows: usize, total_keys: usize) bool {
    return cap == capability and rows > 0 and total_keys <= union_max_keys;
}

/// Admits sm_110 sparse batches up to 262,144 keys when each group's union stays within 5,136 blocks.
pub fn admitsSparse(cap: u32, rows: usize, total_keys: usize, max_union_blocks: usize) bool {
    return cap == capability and rows > 0 and total_keys <= max_keys and max_union_blocks <= union_max_blocks;
}

/// Rejects negative CUDA overflow sentinels or out-of-range group key counts reported in `SEQK`.
pub fn checkSeqk(seqk: []const i32) error{UnionOverflow}!void {
    const max_i32: i32 = @intCast(union_max_keys);
    const blk_i32: i32 = @intCast(block_keys);
    for (seqk) |s| {
        if (s < 0 or s > max_i32 or @mod(s, blk_i32) != 0) return error.UnionOverflow;
    }
}

/// Output buffer element counts for `rows` prompt rows grouped in 10-row tiles.
pub fn layout(rows: usize) Layout {
    const g = (rows + rows_per_group - 1) / rows_per_group;
    return .{
        .groups = g,
        .pt_len = g * union_max_blocks,
        .seqk_len = g,
        .cuq_len = g + 1,
        .bits_len = g * row_slots * bit_words,
    };
}

/// Number of page-table entries written (union blocks plus zero-padded tile tail) for `union_blocks`.
pub fn paddedBlocks(union_blocks: usize) usize {
    return @min(union_max_blocks, ((union_blocks + 31) & ~@as(usize, 31)) + 32);
}

/// Number of u32 bitmask words written per row slot (including 128-key lookahead tail) for `union_blocks`.
pub fn writtenBitWords(union_blocks: usize) usize {
    return @min(bit_words, ((block_keys * union_blocks + 127) >> 5) + 4);
}

/// Exact integer reference for `tf_thor_union`: builds sorted 4-key block unions and per-row union bitmasks.
pub fn referenceAll(
    ids: []const i32,
    nkr: []const i32,
    spr: []const i32,
    pos0: i32,
    rows: usize,
    idw: usize,
    out: ReferenceOut,
) !void {
    const lay = layout(rows);
    if (rows == 0 or nkr.len < rows or spr.len < rows) return error.InvalidShape;
    if (out.pt.len < lay.pt_len or out.seqk.len < lay.seqk_len or out.cuq.len < lay.cuq_len or out.bits.len < lay.bits_len) {
        return error.BufferTooSmall;
    }
    var bm: [bitmap_words]u32 = undefined;
    var pre: [bitmap_words]usize = undefined;
    var rb: [row_slots][bit_words]u32 = undefined;
    for (0..lay.groups) |g| {
        @memset(&bm, 0);
        for (&rb) |*row| @memset(row, 0);
        const r0 = g * rows_per_group;
        const nr = @min(rows_per_group, rows - r0);
        for (0..nr) |j| {
            const r = r0 + j;
            if (spr[r] != 0) {
                if (nkr[r] < 0) return error.InvalidShape;
                const n: usize = @intCast(nkr[r]);
                if (r * idw + n > ids.len) return error.InvalidShape;
                var i: usize = 0;
                while (i < n) : (i += block_keys) {
                    const key = ids[r * idw + i];
                    if (key < 0) return error.InvalidKey;
                    const blk: usize = @intCast(key >> 2);
                    if (blk >= max_blocks) return error.KeyOutOfRange;
                    bm[blk >> 5] |= @as(u32, 1) << @intCast(blk & 31);
                }
            } else {
                const end_key: i64 = @as(i64, pos0) + @as(i64, @intCast(r)) + 1;
                if (end_key < 0) return error.InvalidKey;
                const nb: usize = @intCast((end_key + 3) >> 2);
                if (nb > max_blocks) return error.KeyOutOfRange;
                for (0..bitmap_words) |w| {
                    if (32 * w >= nb) break;
                    const rem = nb - 32 * w;
                    bm[w] |= if (rem >= 32) 0xffffffff else (@as(u32, 1) << @intCast(rem)) - 1;
                }
            }
        }
        var total_blocks: usize = 0;
        for (0..bitmap_words) |w| {
            pre[w] = total_blocks;
            total_blocks += @popCount(bm[w]);
        }
        if (total_blocks > union_max_blocks) return error.UnionOverflow;
        const pt = out.pt[g * union_max_blocks .. (g + 1) * union_max_blocks];
        var run: usize = 0;
        for (0..bitmap_words) |w| {
            var mask = bm[w];
            while (mask != 0) {
                const bit: usize = @ctz(mask);
                pt[run] = @intCast(32 * w + bit);
                run += 1;
                mask &= mask - 1;
            }
        }
        const u_blocks = total_blocks;
        const pad = paddedBlocks(u_blocks);
        for (u_blocks..pad) |k| pt[k] = 0;
        for (0..nr) |j| {
            const r = r0 + j;
            if (spr[r] != 0) {
                const n: usize = @intCast(nkr[r]);
                for (0..n) |i| {
                    const key = ids[r * idw + i];
                    if (key < 0) return error.InvalidKey;
                    const blk: usize = @intCast(key >> 2);
                    if (blk >= max_blocks) return error.KeyOutOfRange;
                    const w = blk >> 5;
                    const lower_mask: u32 = (@as(u32, 1) << @intCast(blk & 31)) - 1;
                    const rank = pre[w] + @popCount(bm[w] & lower_mask);
                    if (rank < u_blocks) {
                        const u_key = block_keys * rank + @as(usize, @intCast(key & 3));
                        rb[j][u_key >> 5] |= @as(u32, 1) << @intCast(u_key & 31);
                    }
                }
            } else {
                const last = pos0 + @as(i32, @intCast(r));
                for (0..u_blocks) |s| {
                    const kmax = last - @as(i32, @intCast(block_keys)) * pt[s];
                    if (kmax >= 0) {
                        const valid: u5 = @intCast(@min(@as(i32, 4), kmax + 1));
                        const nib: u32 = (@as(u32, 1) << valid) - 1;
                        const shift: u5 = @intCast(4 * (s & 7));
                        rb[j][s >> 3] |= nib << shift;
                    }
                }
            }
        }
        const words = writtenBitWords(u_blocks);
        const dst = out.bits[g * row_slots * bit_words .. (g + 1) * row_slots * bit_words];
        for (0..row_slots) |j| {
            @memcpy(dst[j * bit_words .. j * bit_words + words], rb[j][0..words]);
        }
        out.seqk[g] = @intCast(block_keys * u_blocks);
        out.cuq[g] = @intCast(r0);
        if (r0 + nr == rows) out.cuq[g + 1] = @intCast(rows);
    }
}

test "Thor union: admits only sm_110 within union capacity and sparse 262K bounds" {
    const t = std.testing;
    try t.expect(admits(110, 1, 0));
    try t.expect(admits(110, 10, union_max_keys));
    try t.expect(!admits(110, 1, union_max_keys + 1));
    try t.expect(!admits(110, 1, max_keys));
    try t.expect(admitsSparse(110, 10, max_keys, union_max_blocks));
    try t.expect(!admitsSparse(110, 10, max_keys, union_max_blocks + 1));
    try t.expect(!admitsSparse(110, 10, max_keys + 1, 1));
    try t.expect(!admits(121, 10, 4096));
    try t.expect(!admits(80, 10, 4096));
    try t.expect(!admits(110, 0, 4096));
    try t.expect(!admitsSparse(121, 10, 4096, 1024));
    try t.expect(!admitsSparse(110, 0, 4096, 1024));
    try checkSeqk(&.{ 0, 4, @intCast(union_max_keys) });
    try t.expectError(error.UnionOverflow, checkSeqk(&.{-5137}));
    try t.expectError(error.UnionOverflow, checkSeqk(&.{-65536}));
    try t.expectError(error.UnionOverflow, checkSeqk(&.{@intCast(union_max_keys + 4)}));
}

test "Thor union: reference handles dense causal, sparse unsorted, mixed, partial tail, and 262K boundary" {
    const t = std.testing;
    const a = t.allocator;
    const rows: usize = 13;
    const idw: usize = 12;
    const lay = layout(rows);
    try t.expectEqual(@as(usize, 2), lay.groups);
    const ids = try a.alloc(i32, rows * idw);
    defer a.free(ids);
    @memset(ids, 0);
    var nkr: [rows]i32 = @splat(0);
    var spr: [rows]i32 = @splat(0);
    // Group 0: rows 0..8 dense from pos0=3 (last keys 3..11 -> blocks 0..2); row 9 sparse with blocks 10 and 1.
    spr[9] = 1;
    nkr[9] = 6;
    const row9 = [_]i32{ 40, 41, 42, 43, 4, 5 };
    @memcpy(ids[9 * idw .. 9 * idw + row9.len], &row9);
    // Group 1 (partial 3-row tail): sparse keys hitting block 0 and final 262K boundary block 65,535.
    spr[10] = 1;
    nkr[10] = 5;
    const row10 = [_]i32{ 262140, 262141, 262142, 262143, 0 };
    @memcpy(ids[10 * idw .. 10 * idw + row10.len], &row10);
    spr[11] = 1;
    nkr[11] = 4;
    const row11 = [_]i32{ 262140, 262141, 262142, 262143 };
    @memcpy(ids[11 * idw .. 11 * idw + row11.len], &row11);
    spr[12] = 1;
    nkr[12] = 1;
    ids[12 * idw] = 2;
    const pt = try a.alloc(i32, lay.pt_len);
    defer a.free(pt);
    @memset(pt, -1);
    const seqk = try a.alloc(i32, lay.seqk_len);
    defer a.free(seqk);
    const cuq = try a.alloc(i32, lay.cuq_len);
    defer a.free(cuq);
    const bits = try a.alloc(u32, lay.bits_len);
    defer a.free(bits);
    @memset(bits, 0xdeadbeef);
    try referenceAll(ids, &nkr, &spr, 3, rows, idw, .{ .pt = pt, .seqk = seqk, .cuq = cuq, .bits = bits });
    // Group 0 sorted union blocks: {0, 1, 2, 10} -> seqk = 16, padded tail zeroed.
    try t.expectEqual(@as(i32, 16), seqk[0]);
    try t.expectEqual(@as(i32, 0), cuq[0]);
    try t.expectEqualSlices(i32, &.{ 0, 1, 2, 10 }, pt[0..4]);
    try t.expectEqual(@as(i32, 0), pt[4]);
    // Dense row 0 (last=3): keys 0..3 -> union keys 0..3 -> 0x000f.
    try t.expectEqual(@as(u32, 0x000f), bits[0]);
    // Sparse row 9: keys 4,5 (block 1 -> rank 1 -> u=4,5) and 40..43 (block 10 -> rank 3 -> u=12..15) -> 0xf030.
    try t.expectEqual(@as(u32, 0xf030), bits[9 * bit_words]);
    // Sentinel row 10 is all zero across written words.
    try t.expectEqual(@as(u32, 0), bits[10 * bit_words]);
    // Group 1 sorted union blocks: {0, 65535} -> seqk = 8, cuq = [0, 10, 13].
    try t.expectEqual(@as(i32, 8), seqk[1]);
    try t.expectEqual(@as(i32, 10), cuq[1]);
    try t.expectEqual(@as(i32, 13), cuq[2]);
    const g1_pt = pt[union_max_blocks .. union_max_blocks + 2];
    try t.expectEqualSlices(i32, &.{ 0, 65535 }, g1_pt);
    const g1_bits = bits[row_slots * bit_words ..];
    // Row 10: key 0 (u=0) + keys 262140..262143 (rank 1 -> u=4..7) -> 0xf1.
    try t.expectEqual(@as(u32, 0xf1), g1_bits[0]);
    // Row 11: keys 262140..262143 -> 0xf0.
    try t.expectEqual(@as(u32, 0xf0), g1_bits[bit_words]);
    // Row 12: key 2 (u=2) -> 0x04.
    try t.expectEqual(@as(u32, 0x04), g1_bits[2 * bit_words]);
}

test "Thor union: reference refuses overflowing dense, mixed, and sparse unions fail-closed" {
    const t = std.testing;
    const a = t.allocator;
    const pt = try a.alloc(i32, union_max_blocks);
    defer a.free(pt);
    var seqk = [_]i32{-1};
    var cuq = [_]i32{ -1, -1 };
    const bits = try a.alloc(u32, row_slots * bit_words);
    defer a.free(bits);

    // Exact dense boundary: 20,544 keys (5,136 blocks) succeeds without clipping.
    @memset(pt, -1);
    @memset(bits, 0);
    try referenceAll(&.{}, &.{0}, &.{0}, @intCast(union_max_keys - 1), 1, 0, .{ .pt = pt, .seqk = &seqk, .cuq = &cuq, .bits = bits });
    try t.expectEqual(@as(i32, @intCast(union_max_keys)), seqk[0]);
    try t.expectEqual(@as(i32, 0), pt[0]);
    try t.expectEqual(@as(i32, @intCast(union_max_blocks - 1)), pt[union_max_blocks - 1]);
    try t.expectEqual(@as(u32, 0xffffffff), bits[bit_words - 1]);

    // Dense 1 key past limit (5,137 blocks) and dense 262K (65,536 blocks) must fail closed.
    for ([_]i32{ @intCast(union_max_keys), @intCast(max_keys - 1) }) |pos0| {
        @memset(pt, -1);
        seqk = .{-1};
        cuq = .{ -1, -1 };
        try t.expectError(error.UnionOverflow, referenceAll(&.{}, &.{0}, &.{0}, pos0, 1, 0, .{
            .pt = pt,
            .seqk = &seqk,
            .cuq = &cuq,
            .bits = bits,
        }));
        try t.expectEqual(@as(i32, -1), seqk[0]);
        try t.expectEqual(@as(i32, -1), pt[0]);
    }

    // Mixed boundary: dense 0..5134 (5,135 blocks) + 1 high sparse block (65,535) = 5,136 blocks succeeds.
    const idw: usize = 8;
    const mixed_ids = [_]i32{ 0, 0, 0, 0, 0, 0, 0, 0, 262140, 262141, 262142, 262143, 262136, 262137, 262138, 262139 };
    const dense_5135_pos0: i32 = @intCast((union_max_blocks - 1) * block_keys - 1);
    @memset(pt, -1);
    seqk = .{-1};
    try referenceAll(&mixed_ids, &.{ 0, 4 }, &.{ 0, 1 }, dense_5135_pos0, 2, idw, .{
        .pt = pt,
        .seqk = &seqk,
        .cuq = &cuq,
        .bits = bits,
    });
    try t.expectEqual(@as(i32, @intCast(union_max_keys)), seqk[0]);
    try t.expectEqual(@as(i32, 65535), pt[union_max_blocks - 1]);

    // Mixed overflow: adding a second high sparse block (65,534) reaches 5,137 blocks -> UnionOverflow.
    @memset(pt, -1);
    seqk = .{-1};
    try t.expectError(error.UnionOverflow, referenceAll(&mixed_ids, &.{ 0, 8 }, &.{ 0, 1 }, dense_5135_pos0, 2, idw, .{
        .pt = pt,
        .seqk = &seqk,
        .cuq = &cuq,
        .bits = bits,
    }));
    try t.expectEqual(@as(i32, -1), seqk[0]);

    // Pure sparse overflow: 5,137 distinct 4-key blocks across two rows -> UnionOverflow.
    const sp_idw: usize = (union_max_blocks / 2 + 1) * block_keys;
    const sp_ids = try a.alloc(i32, 2 * sp_idw);
    defer a.free(sp_ids);
    @memset(sp_ids, 0);
    for (0..union_max_blocks + 1) |blk| {
        const row: usize = if (blk < union_max_blocks / 2) 0 else 1;
        const off = if (row == 0) blk else blk - union_max_blocks / 2;
        for (0..block_keys) |lane| {
            sp_ids[row * sp_idw + off * block_keys + lane] = @intCast(blk * block_keys + lane);
        }
    }
    const nkr_sp = [_]i32{ @intCast((union_max_blocks / 2) * block_keys), @intCast((union_max_blocks / 2 + 1) * block_keys) };
    seqk = .{-1};
    try t.expectError(error.UnionOverflow, referenceAll(sp_ids, &nkr_sp, &.{ 1, 1 }, 0, 2, sp_idw, .{
        .pt = pt,
        .seqk = &seqk,
        .cuq = &cuq,
        .bits = bits,
    }));
    try t.expectEqual(@as(i32, -1), seqk[0]);
}
