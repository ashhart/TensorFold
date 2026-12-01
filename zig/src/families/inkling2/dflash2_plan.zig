//! Host launch plans, ABI structs and arithmetic checks for DFlash2 batch attend, fast top-k and Q4/Q8 linears.
const std = @import("std");

pub const q8_group: usize = 64;
pub const q8_reg_rows: usize = 128;
pub const tg_mem_limit: usize = 32768;
pub const max_held_slots: usize = 64;
pub const seq_slot_stride: usize = 16;

/// Logits scratch width: shortlist rows aligned to 32 when set, else full padded vocab.
pub fn logitsVocab(vocab: usize, unpadded_vocab: usize, shortlist: ?usize) usize {
    if (shortlist) |k| return std.mem.alignForward(usize, k, 32);
    return @max(vocab, std.mem.alignForward(usize, unpadded_vocab, 32));
}

/// Byte offset of `slot`'s first drafted token (seq[slot * 16 + 1]) in the drafter seq buffer.
pub fn heldDraftsByteOffset(slot: usize) usize {
    return (slot * seq_slot_stride + 1) * @sizeOf(u32);
}

/// Byte offset of `slot_base`'s block input ids in the drafter ids buffer.
pub fn idsPassByteOffset(slot_base: usize, block_rows: usize) usize {
    return slot_base * block_rows * @sizeOf(u32);
}

/// Per-block attention descriptor read by df_prep_batch, df_draft_vec_batch and df_merge_vec_batch.
pub const BlkDesc = extern struct {
    k_ptr: u64,
    v_ptr: u64,
    anchor: u32,
    first: u32,
    blocks: u32,
    hi: u32,
    from: u32,
    row_base: u32,
};

pub const PrepBatchArgs = extern struct {
    rows: u32,
    heads: u32,
    kv_heads: u32,
    stride: u32,
    q_off: u32,
    k_off: u32,
    v_off: u32,
    ring: u32,
    n_blocks: u32,
    eps: f32,
    theta: f32,
};

pub const DvecBatchArgs = extern struct {
    rows: u32,
    heads: u32,
    groups: u32,
    max_blocks: u32,
    window: u32,
    ring: u32,
    n_blocks: u32,
    scale: f32,
};

pub const MvecBatchArgs = extern struct {
    rows: u32,
    heads: u32,
    max_blocks: u32,
    n_blocks: u32,
};

pub const TopkShardArgs = extern struct { n: u32, stride: u32, shards: u32, from_map: u32 };
pub const TopkMergeArgs = extern struct { shards: u32 };

comptime {
    if (@sizeOf(BlkDesc) != 40 or @offsetOf(BlkDesc, "anchor") != 16 or @offsetOf(BlkDesc, "row_base") != 36)
        @compileError("dflash2 BlkDesc ABI drift");
    if (@sizeOf(PrepBatchArgs) != 44 or @sizeOf(DvecBatchArgs) != 32 or @sizeOf(MvecBatchArgs) != 16)
        @compileError("dflash2 batch args ABI drift");
    if (@sizeOf(TopkShardArgs) != 16 or @sizeOf(TopkMergeArgs) != 4)
        @compileError("dflash2 topk args ABI drift");
}

/// Builds one block descriptor matching serial attend's exact ring bounds.
pub fn blkDesc(k_ptr: u64, v_ptr: u64, anchor: u64, lane_from: u64, block_rows: usize, window: u32, from_clamp: bool, row_base: usize) BlkDesc {
    const lo = @max((anchor + 1) -| window, lane_from);
    const hi = anchor + block_rows;
    const first = lo / 128;
    const last = (hi - 1) / 128;
    const blocks = if (last >= first) last - first + 1 else 1;
    return .{
        .k_ptr = k_ptr,
        .v_ptr = v_ptr,
        .anchor = @intCast(anchor),
        .first = @intCast(first),
        .blocks = @intCast(blocks),
        .hi = @intCast(hi),
        .from = if (from_clamp) @intCast(lane_from) else 0,
        .row_base = @intCast(row_base),
    };
}

/// Shard count for df_topk_shard: 1 when n <= 2048, 16 for shortlists up to 32K, 32 otherwise, capped by max_chunks.
pub fn topkShards(n: u32, max_chunks: u32) u32 {
    const want: u32 = if (n <= 2048) 1 else if (n <= 32768) 16 else 32;
    return @min(want, @max(@as(u32, 1), max_chunks));
}

/// Whether [n, k] satisfies MLX affine-8 g64 tensor-unit and portable alignment.
pub fn q8Eligible(n: usize, k: usize) bool {
    return n > 0 and n % 32 == 0 and k > 0 and k % q8_group == 0;
}

/// Schedule parameters for one MLX affine-8 g64 DFlash2 linear or head projection.
pub const Q8Plan = struct {
    n_pad: usize,
    k: usize,
    sk: usize,
    inline_sums: bool,
    rows: usize,

    pub fn threadgroupBytes(p: Q8Plan) usize {
        const part = @max(p.sk -| 1, 1) * 16 * 32 * @sizeOf(f32);
        const xs = if (p.inline_sums) p.sk * ((p.k / q8_group + p.sk - 1) / p.sk) * 16 * @sizeOf(f32) else 0;
        return part + xs;
    }

    pub fn laneCheckBytes(p: Q8Plan) usize {
        return p.sk * 32 * q8_group + @max(p.sk -| 1, 1) * 16 * 32 * @sizeOf(f32);
    }
};

/// Linear projection schedule: split-K matches dflash2_q8.Store and enables inline sums within 32 KB threadgroup RAM.
pub fn q8LinearPlan(n: usize, k: usize) Q8Plan {
    const sk: usize = if (k < 2048) 2 else if (k <= 4096) 4 else 8;
    const kg = k / q8_group;
    const xs = sk * ((kg + sk - 1) / sk) * 16 * @sizeOf(f32);
    const part = @max(sk -| 1, 1) * 16 * 32 * @sizeOf(f32);
    return .{ .n_pad = n, .k = k, .sk = sk, .inline_sums = xs + part <= tg_mem_limit, .rows = q8_reg_rows };
}

/// Head projection schedule: sk = 1 with precomputed sums shared across all vocabulary tiles.
pub fn q8HeadPlan(vocab: usize, k: usize, tensor_units: bool) Q8Plan {
    const align_n: usize = if (tensor_units) 32 else 8;
    return .{ .n_pad = std.mem.alignForward(usize, vocab, align_n), .k = k, .sk = 1, .inline_sums = false, .rows = q8_reg_rows };
}

/// Selects quantized DFlash2 bit width from default-off env switches; 4-bit takes precedence over 8-bit.
pub fn selectBits(q4_on: bool, q8_on: bool) ?u8 {
    if (q4_on) return 4;
    if (q8_on) return 8;
    return null;
}

fn bf16Value(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

fn bf16Round(x: f32) u16 {
    const u: u32 = @bitCast(x);
    return @intCast((u +% 0x7fff +% ((u >> 16) & 1)) >> 16);
}

fn rint(x: f32) f32 {
    if (@abs(x - @trunc(x)) == 0.5) return 2 * @round(x / 2);
    return @round(x);
}

/// mx.quantize(group_size=64, bits=4) of a BF16 [n, k] matrix: eight codes a word, low nibble first; BF16 scale/bias.
pub fn quantize4(src: []const u16, n: usize, k: usize, words: []u32, scales: []u16, biases: []u16) void {
    const groups = k / q8_group;
    for (0..n) |r| for (0..groups) |g| {
        const base = r * k + g * q8_group;
        var lo: f32 = std.math.inf(f32);
        var hi: f32 = -std.math.inf(f32);
        for (src[base..][0..q8_group]) |h| {
            const v = bf16Value(h);
            lo = @min(lo, v);
            hi = @max(hi, v);
        }
        var scale = @max((hi - lo) / 15.0, 1e-7);
        const side = @abs(lo) > @abs(hi);
        if (!side) scale = -scale;
        const edge = if (side) lo else hi;
        const q0 = rint(edge / scale);
        var bias: f32 = 0;
        if (q0 != 0) {
            scale = edge / q0;
            bias = edge;
        }
        scales[r * groups + g] = bf16Round(scale);
        biases[r * groups + g] = bf16Round(bias);
        const row_words = r * (k / 8) + g * (q8_group / 8);
        for (0..q8_group / 8) |wi| {
            var word: u32 = 0;
            for (0..8) |ni| {
                const v = bf16Value(src[base + wi * 8 + ni]);
                const code: u32 = @intFromFloat(std.math.clamp(rint((v - bias) / scale), 0, 15));
                word |= code << @intCast(4 * ni);
            }
            words[row_words + wi] = word;
        }
    };
}

/// Quantizes one 32-row tile to 4-bit g64 tile order [ng][32][8] words and interleaved [ng][n_pad][2] metadata.
pub fn packTile4(
    src: []const u16,
    vocab: usize,
    n_pad: usize,
    k: usize,
    tile: usize,
    tile_src: []u16,
    tile_words: []u32,
    tile_scales: []u16,
    tile_biases: []u16,
    out_tiled: []u32,
    out_sb: []u16,
) void {
    const ng = k / q8_group;
    const wp = q8_group / 8;
    const row_words = k / 8;
    const n0 = tile * 32;
    const live = @min(32, vocab -| n0);
    const tile_in: []const u16 = if (live == 32) src[n0 * k ..][0 .. 32 * k] else blk: {
        @memcpy(tile_src[0 .. live * k], src[n0 * k ..][0 .. live * k]);
        @memset(tile_src[live * k .. 32 * k], 0);
        break :blk tile_src[0 .. 32 * k];
    };
    quantize4(tile_in, 32, k, tile_words, tile_scales, tile_biases);
    for (0..ng) |g| for (0..32) |col| {
        @memcpy(out_tiled[(g * 32 + col) * wp ..][0..wp], tile_words[col * row_words + g * wp ..][0..wp]);
        const sb = (g * n_pad + n0 + col) * 2;
        out_sb[sb] = tile_scales[col * ng + g];
        out_sb[sb + 1] = tile_biases[col * ng + g];
    };
}

fn dfBefore(a: f32, ia: u32, b: f32, ib: u32) bool {
    return a > b or (a == b and ia < ib);
}

fn simBitonicMerge32(v: *[32]f32, id: *[32]u32, desc: bool) void {
    var j: usize = 16;
    while (j > 0) : (j >>= 1) {
        const pv = v.*;
        const pi = id.*;
        for (0..32) |lane| {
            const p = lane ^ j;
            const lo = (lane & j) == 0;
            const want = if (desc) lo else !lo;
            const take = if (want) dfBefore(pv[p], pi[p], pv[lane], pi[lane]) else dfBefore(pv[lane], pi[lane], pv[p], pi[p]);
            if (take) {
                v[lane] = pv[p];
                id[lane] = pi[p];
            }
        }
    }
}

fn simBitonicSort32(v: *[32]f32, id: *[32]u32, desc: bool) void {
    var k: usize = 2;
    while (k <= 32) : (k <<= 1) {
        var j: usize = k >> 1;
        while (j > 0) : (j >>= 1) {
            const pv = v.*;
            const pi = id.*;
            for (0..32) |lane| {
                const dir = if ((lane & k) == 0) desc else !desc;
                const p = lane ^ j;
                const lo = (lane & j) == 0;
                const want = if (dir) lo else !lo;
                const take = if (want) dfBefore(pv[p], pi[p], pv[lane], pi[lane]) else dfBefore(pv[lane], pi[lane], pv[p], pi[p]);
                if (take) {
                    v[lane] = pv[p];
                    id[lane] = pi[p];
                }
            }
        }
    }
}

fn simMergeTop32(sv: *[32]f32, si: *[32]u32, nv: [32]f32, ni: [32]u32) void {
    for (0..32) |lane| if (dfBefore(nv[lane], ni[lane], sv[lane], si[lane])) {
        sv[lane] = nv[lane];
        si[lane] = ni[lane];
    };
    simBitonicMerge32(sv, si, true);
}

fn simFastTopk(logits: []const f32, map: ?[]const u32, shards: u32, out_v: *[32]f32, out_i: *[32]u32) void {
    const n: u32 = @intCast(logits.len);
    const chunk = ((n + shards - 1) / shards + 31) & ~@as(u32, 31);
    var sh_v: [32][32]f32 = undefined;
    var sh_i: [32][32]u32 = undefined;
    for (0..shards) |shard| {
        const lo = @as(u32, @intCast(shard)) * chunk;
        const hi = @min(n, lo + chunk);
        var sg_v: [8][32]f32 = @splat(@splat(-std.math.inf(f32)));
        var sg_i: [8][32]u32 = @splat(@splat(0xffffffff));
        for (0..8) |sg| {
            const first_base = lo + @as(u32, @intCast(sg)) * 32;
            if (first_base < hi) {
                for (0..32) |lane| {
                    const col = first_base + @as(u32, @intCast(lane));
                    if (col < hi and !std.math.isNan(logits[col])) {
                        sg_v[sg][lane] = logits[col];
                        sg_i[sg][lane] = col;
                    }
                }
                simBitonicSort32(&sg_v[sg], &sg_i[sg], true);
            }
            var base = first_base + 256;
            while (base < hi) : (base += 256) {
                var nv: [32]f32 = @splat(-std.math.inf(f32));
                var ni: [32]u32 = @splat(0xffffffff);
                var any = false;
                for (0..32) |lane| {
                    const col = base + @as(u32, @intCast(lane));
                    if (col < hi and !std.math.isNan(logits[col])) {
                        nv[lane] = logits[col];
                        ni[lane] = col;
                    }
                    if (dfBefore(nv[lane], ni[lane], sg_v[sg][31], sg_i[sg][31])) any = true;
                }
                if (!any) continue;
                simBitonicSort32(&nv, &ni, false);
                simMergeTop32(&sg_v[sg], &sg_i[sg], nv, ni);
            }
        }
        inline for (.{ 4, 2, 1 }) |step| {
            for (0..step) |sg| {
                var rev_v: [32]f32 = undefined;
                var rev_i: [32]u32 = undefined;
                for (0..32) |l| {
                    rev_v[l] = sg_v[sg + step][31 - l];
                    rev_i[l] = sg_i[sg + step][31 - l];
                }
                simMergeTop32(&sg_v[sg], &sg_i[sg], rev_v, rev_i);
            }
        }
        sh_v[shard] = sg_v[0];
        for (0..32) |l| {
            const raw = sg_i[0][l];
            sh_i[shard][l] = if (map) |m| (if (raw != 0xffffffff) m[raw] else 0xffffffff) else raw;
        }
    }
    var sv = sh_v[0];
    var si = sh_i[0];
    for (1..shards) |sh| {
        var rev_v: [32]f32 = undefined;
        var rev_i: [32]u32 = undefined;
        for (0..32) |l| {
            rev_v[l] = sh_v[sh][31 - l];
            rev_i[l] = sh_i[sh][31 - l];
        }
        if (!dfBefore(rev_v[31], rev_i[31], sv[31], si[31])) continue;
        simMergeTop32(&sv, &si, rev_v, rev_i);
    }
    out_v.* = sv;
    out_i.* = si;
}

test "dflash2 plan: BlkDesc matches serial attend bounds with and without from_clamp" {
    const d0 = blkDesc(0x1000, 0x2000, 50, 0, 8, 1024, false, 0);
    try std.testing.expectEqual(@as(u32, 0), d0.first);
    try std.testing.expectEqual(@as(u32, 1), d0.blocks);
    try std.testing.expectEqual(@as(u32, 58), d0.hi);
    try std.testing.expectEqual(@as(u32, 0), d0.from);

    const d1 = blkDesc(0x3000, 0x4000, 1500, 1200, 8, 1024, true, 16);
    try std.testing.expectEqual(@as(u32, 9), d1.first);
    try std.testing.expectEqual(@as(u32, 3), d1.blocks);
    try std.testing.expectEqual(@as(u32, 1508), d1.hi);
    try std.testing.expectEqual(@as(u32, 1200), d1.from);
    try std.testing.expectEqual(@as(u32, 16), d1.row_base);

    const d2 = blkDesc(0x5000, 0x6000, 2048, 0, 8, 1024, false, 8);
    try std.testing.expectEqual(@as(u32, 8), d2.first);
    try std.testing.expectEqual(@as(u32, 9), d2.blocks);
    try std.testing.expectEqual(@as(u32, 2056), d2.hi);
}

test "dflash2 plan: topkShards stays within scratch chunks across shortlist and full vocab" {
    try std.testing.expectEqual(@as(u32, 1), topkShards(1024, 1));
    try std.testing.expectEqual(@as(u32, 1), topkShards(2048, 98));
    try std.testing.expectEqual(@as(u32, 16), topkShards(32768, 98));
    try std.testing.expectEqual(@as(u32, 32), topkShards(200058, 98));
    try std.testing.expectEqual(@as(u32, 4), topkShards(32768, 4));
}

test "dflash2 plan: sharded bitonic top-32 matches exact sort across sizes, ties, maps and NaNs" {
    const gpa = std.testing.allocator;
    const Pair = struct {
        v: f32,
        id: u32,
        fn less(_: void, a: @This(), b: @This()) bool {
            return dfBefore(a.v, a.id, b.v, b.id);
        }
    };
    var prng = std.Random.DefaultPrng.init(0xdf2_229);
    const rnd = prng.random();
    for ([_]usize{ 17, 32, 97, 2048, 4113, 32768 }) |n| {
        const logits = try gpa.alloc(f32, n);
        defer gpa.free(logits);
        const map = try gpa.alloc(u32, n);
        defer gpa.free(map);
        const ref = try gpa.alloc(Pair, n);
        defer gpa.free(ref);
        for (0..4) |mode| {
            for (0..n) |i| {
                map[i] = @intCast(i * 5 + 3);
                logits[i] = switch (mode) {
                    0 => @as(f32, @floatFromInt(rnd.intRangeAtMost(i32, -64, 64))) * 0.25,
                    1 => @as(f32, @floatFromInt(i)),
                    2 => @as(f32, @floatFromInt(n - i)),
                    else => if (i % 97 == 0) std.math.nan(f32) else if (i % 31 == 0) -std.math.inf(f32) else @as(f32, @floatFromInt(@as(i32, @intCast(i % 7)) - 3)),
                };
            }
            const use_map: ?[]const u32 = if (mode % 2 == 1) map else null;
            for (0..n) |i| {
                const v = if (std.math.isNan(logits[i])) -std.math.inf(f32) else logits[i];
                const id: u32 = if (std.math.isNan(logits[i])) 0xffffffff else if (use_map) |m| m[i] else @intCast(i);
                ref[i] = .{ .v = v, .id = id };
            }
            std.mem.sort(Pair, ref, {}, Pair.less);
            const shards = topkShards(@intCast(n), @intCast((n + 2047) / 2048));
            var got_v: [32]f32 = undefined;
            var got_i: [32]u32 = undefined;
            simFastTopk(logits, use_map, shards, &got_v, &got_i);
            for (0..32) |j| {
                const want_v: f32 = if (j < n) ref[j].v else -std.math.inf(f32);
                const want_i: u32 = if (j < n) ref[j].id else 0xffffffff;
                try std.testing.expectEqual(want_v, got_v[j]);
                try std.testing.expectEqual(want_i, got_i[j]);
            }
        }
    }
}

test "dflash2 plan: Q8 schedules fit threadgroup memory across Inkling 2 Mini DFlash2 shapes" {
    const shapes = [_][2]usize{ .{ 2304, 9216 }, .{ 10240, 2304 }, .{ 5120, 2304 }, .{ 2304, 3072 }, .{ 12288, 2304 }, .{ 2304, 6144 }, .{ 256, 2304 } };
    for (shapes) |sh| {
        try std.testing.expect(q8Eligible(sh[0], sh[1]));
        const p = q8LinearPlan(sh[0], sh[1]);
        try std.testing.expect(p.inline_sums);
        try std.testing.expect(p.threadgroupBytes() <= tg_mem_limit);
        try std.testing.expect(p.laneCheckBytes() <= tg_mem_limit);
    }
    try std.testing.expect(!q8Eligible(144, 2304));
    try std.testing.expect(!q8Eligible(2304, 96));
    const h_short = q8HeadPlan(32768, 2304, true);
    try std.testing.expectEqual(@as(usize, 32768), h_short.n_pad);
    try std.testing.expect(!h_short.inline_sums);
    const h_full = q8HeadPlan(200058, 2304, true);
    try std.testing.expectEqual(@as(usize, 200064), h_full.n_pad);
    const h_port = q8HeadPlan(200058, 2304, false);
    try std.testing.expectEqual(@as(usize, 200064), h_port.n_pad);
}

test "dflash2 plan: shortlist logits sizing and multi-pass fused slot offsets stay disjoint" {
    try std.testing.expectEqual(@as(usize, 200064), logitsVocab(200064, 200058, null));
    try std.testing.expectEqual(@as(usize, 32768), logitsVocab(200064, 200058, 32768));
    try std.testing.expectEqual(@as(usize, 0), idsPassByteOffset(0, 8));
    try std.testing.expectEqual(@as(usize, 256), idsPassByteOffset(8, 8));
    try std.testing.expectEqual(@as(usize, 4), heldDraftsByteOffset(0));
    try std.testing.expectEqual(@as(usize, 11 * 64 + 4), heldDraftsByteOffset(11));
    // 12-lane multi-pass (8 + 4): pass 0 and pass 1 ids/seq spans never overlap
    try std.testing.expect(idsPassByteOffset(0, 8) + 8 * 8 * 4 <= idsPassByteOffset(8, 8));
    try std.testing.expect(heldDraftsByteOffset(7) + 7 * 4 <= heldDraftsByteOffset(8));
    try std.testing.expect(12 <= max_held_slots);
}

test "dflash2 plan: selectBits defaults off and prefers Q4 over Q8 when both are enabled" {
    try std.testing.expectEqual(@as(?u8, null), selectBits(false, false));
    try std.testing.expectEqual(@as(?u8, 8), selectBits(false, true));
    try std.testing.expectEqual(@as(?u8, 4), selectBits(true, false));
    try std.testing.expectEqual(@as(?u8, 4), selectBits(true, true));
}

test "dflash2 plan: quantize4 reconstructs mixed, zero, constant and one-signed groups accurately" {
    const n: usize = 4;
    const k: usize = 64;
    var src: [n * k]u16 = undefined;
    var prng = std.Random.DefaultPrng.init(0xdf24_0004);
    const rnd = prng.random();
    for (0..k) |j| {
        src[0 * k + j] = if (j == 0) 0 else bf16Round(rnd.floatNorm(f32) * 0.08);
        src[1 * k + j] = 0;
        src[2 * k + j] = bf16Round(0.025);
        src[3 * k + j] = bf16Round(0.01 + @as(f32, @floatFromInt(j)) * 0.001);
    }
    var words: [n * (k / 8)]u32 = undefined;
    var scales: [n]u16 = undefined;
    var biases: [n]u16 = undefined;
    quantize4(&src, n, k, &words, &scales, &biases);
    for (0..n) |r| {
        const s = bf16Value(scales[r]);
        const b = bf16Value(biases[r]);
        for (0..k) |j| {
            const code = (words[r * 8 + j / 8] >> @intCast(4 * (j % 8))) & 0xf;
            const dq = s * @as(f32, @floatFromInt(code)) + b;
            const orig = bf16Value(src[r * k + j]);
            if (r == 1 or r == 2) {
                try std.testing.expectEqual(orig, dq);
            } else {
                try std.testing.expect(@abs(dq - orig) <= @abs(s) * 0.8 + 1e-3);
            }
        }
    }
    const z_code = words[0] & 0xf;
    try std.testing.expect(@abs(bf16Value(scales[0]) * @as(f32, @floatFromInt(z_code)) + bf16Value(biases[0])) <= 1e-3);
}

test "dflash2 plan: packTile4 packs tiles with tail padding and matches matmul reference" {
    const gpa = std.testing.allocator;
    const vocab: usize = 58;
    const n_pad: usize = q8HeadPlan(vocab, 128, true).n_pad;
    const k: usize = 128;
    const ng: usize = k / q8_group;
    try std.testing.expectEqual(@as(usize, 64), n_pad);
    const src = try gpa.alloc(u16, vocab * k);
    defer gpa.free(src);
    var prng = std.Random.DefaultPrng.init(0xdf24_9ac0);
    const rnd = prng.random();
    for (src) |*v| v.* = bf16Round(rnd.floatNorm(f32) * 0.1);
    const x = try gpa.alloc(u16, k);
    defer gpa.free(x);
    for (x) |*v| v.* = bf16Round(rnd.floatNorm(f32) * 0.5);

    const out_w = try gpa.alloc(u32, (n_pad / 32) * ng * 256);
    defer gpa.free(out_w);
    const out_sb = try gpa.alloc(u16, n_pad * ng * 2);
    defer gpa.free(out_sb);
    const ts = try gpa.alloc(u16, 32 * k);
    defer gpa.free(ts);
    const tw = try gpa.alloc(u32, 32 * (k / 8));
    defer gpa.free(tw);
    const tsc = try gpa.alloc(u16, 32 * ng);
    defer gpa.free(tsc);
    const tb = try gpa.alloc(u16, 32 * ng);
    defer gpa.free(tb);
    for (0..n_pad / 32) |tile| {
        packTile4(src, vocab, n_pad, k, tile, ts, tw, tsc, tb, out_w[tile * ng * 256 ..][0 .. ng * 256], out_sb);
    }

    var max_err: f32 = 0;
    for (0..n_pad) |row| {
        const tile = row / 32;
        const col = row % 32;
        var q_acc: f32 = 0;
        var ref_acc: f32 = 0;
        for (0..ng) |g| {
            const s = bf16Value(out_sb[(g * n_pad + row) * 2]);
            const b = bf16Value(out_sb[(g * n_pad + row) * 2 + 1]);
            const base = (tile * ng + g) * 256 + col * 8;
            for (0..q8_group) |j| {
                const code = (out_w[base + j / 8] >> @intCast(4 * (j % 8))) & 0xf;
                const wq = s * @as(f32, @floatFromInt(code)) + b;
                const xv = bf16Value(x[g * q8_group + j]);
                q_acc += xv * wq;
                if (row < vocab) ref_acc += xv * bf16Value(src[row * k + g * q8_group + j]);
            }
        }
        if (row >= vocab) {
            try std.testing.expectEqual(@as(f32, 0), q_acc);
        } else {
            max_err = @max(max_err, @abs(q_acc - ref_acc));
        }
    }
    try std.testing.expect(max_err < 0.25);
}
