//! Opt-in Thor (sm_110a) tcgen05 QSA block scores and zero-MATCH.ANY Top-512 radix selector: admission and host oracle.
const std = @import("std");
const sys = @import("sys");

pub const flag = "TF_THOR_QSA_SELECT";
pub const scores_symbol: [:0]const u8 = "tf_thor_qsa_scores";
pub const select_k4_symbol: [:0]const u8 = "tf_thor_qsa_select_k4";
pub const select_k16_symbol: [:0]const u8 = "tf_thor_qsa_select_k16";
pub const select_k32_symbol: [:0]const u8 = "tf_thor_qsa_select_k32";
pub const select_stream_symbol: [:0]const u8 = "tf_thor_qsa_select_stream";

pub const capability: u32 = 110;
pub const index_dim: usize = 128;
pub const index_heads: usize = 4;
pub const block_ratio: usize = 4;
pub const top_blocks: usize = 512;
pub const scores_rows_cta: usize = 64;
pub const scores_block_step: usize = 128;
pub const scores_threads: u32 = 320;
pub const scores_smem: u32 = 2 * 256 * 128 + 4 * 2 * 128 * 128 + 13 * 8 + 8;
pub const inv_sqrt_dim: f32 = 0x1.6a09e6p-4;
pub const select_reg_threads: u32 = 256;
pub const select_stream_threads: u32 = 1024;

pub const Tier = enum { k4, k16, k32, stream };

pub const TensorMap = extern struct { words: [16]u64 align(64) };
pub const TensorMapEncode = *const fn (*TensorMap, c_uint, u32, ?*anyopaque, [*]const u64, [*]const u64, [*]const u32, [*]const u32, c_uint, c_uint, c_uint, c_uint) callconv(.c) c_int;

pub const SelectResult = struct {
    nkr: i32,
    spr: i32,
    written: usize,
};

/// True only when TF_THOR_QSA_SELECT=1 is opted in and the device and shape fit sm_110a bounds.
pub fn requested(cap: u32, rows: usize, total_blocks: usize) !bool {
    return try sys.environment.read(bool, flag, false) and admits(cap, rows, total_blocks);
}

/// Admits only Jetson AGX Thor (sm_110a) with non-empty row and block counts.
pub fn admits(cap: u32, rows: usize, total_blocks: usize) bool {
    return cap == capability and rows > 0 and total_blocks > 0;
}

/// Selects the register-cached (4K/16K/32K) or 1024-thread streaming (64K..1M) Top-512 kernel tier.
pub fn pickTier(complete_blocks: usize) Tier {
    if (complete_blocks <= 1024) return .k4;
    if (complete_blocks <= 4096) return .k16;
    if (complete_blocks <= 8192) return .k32;
    return .stream;
}

pub fn tierSymbol(tier: Tier) [:0]const u8 {
    return switch (tier) {
        .k4 => select_k4_symbol,
        .k16 => select_k16_symbol,
        .k32 => select_k32_symbol,
        .stream => select_stream_symbol,
    };
}

pub fn tierThreads(tier: Tier) u32 {
    return if (tier == .stream) select_stream_threads else select_reg_threads;
}

/// Splits `blocks` across `sms` CTAs in 128-block MMA steps for wave-balanced score launches.
pub fn scoreChunkBlocks(rows: usize, blocks: usize, sms: usize) usize {
    if (blocks == 0) return scores_block_step;
    const row_tiles = @max(@as(usize, 1), (rows + scores_rows_cta - 1) / scores_rows_cta);
    const target_y = @max(@as(usize, 1), @max(@as(usize, 1), sms) / row_tiles);
    const raw = (blocks + target_y - 1) / target_y;
    return ((raw + scores_block_step - 1) / scores_block_step) * scores_block_step;
}

/// Encodes a 2D BF16 128B-swizzled TMA tensor map for `n_rows` vectors of 128 BF16 elements.
pub fn encodeBf16RowsMap(enc: TensorMapEncode, dev_ptr: u64, n_rows: usize, box_rows: u32) !TensorMap {
    if (dev_ptr == 0 or (dev_ptr & 15) != 0 or n_rows == 0 or box_rows == 0 or box_rows > 256) {
        return error.InvalidShape;
    }
    var map: TensorMap = undefined;
    const dims = [2]u64{ index_dim, n_rows };
    const strides = [1]u64{index_dim * 2};
    const boxes = [2]u32{ 64, box_rows };
    const step = [2]u32{ 1, 1 };
    if (enc(&map, 9, 2, @ptrFromInt(dev_ptr), &dims, &strides, &boxes, &step, 0, 3, 3, 0) != 0) {
        return error.TensorMapRefused;
    }
    return map;
}

/// Total-order IEEE FP32 key bijection (+0.0f > -0.0f, strictly monotone over all finite and infinite values).
pub fn scoreOrderKey(v: f32) u32 {
    const bits: u32 = @bitCast(v);
    return if ((bits & 0x8000_0000) != 0) ~bits else (bits | 0x8000_0000);
}

pub fn bf16ToF32(raw: u16) f32 {
    return @bitCast(@as(u32, raw) << 16);
}

/// FP64 reference for `tf_thor_qsa_scores`: ordered 4-head ReLU dot sums scaled by `inv_sqrt_dim` on sparse rows.
pub fn referenceScoresF64(
    iq: []const u16,
    pooled: []const u16,
    pos0: i32,
    rows: usize,
    nb: usize,
    out: []f64,
    mag: ?[]f64,
) !void {
    if (rows == 0 or nb == 0) return error.InvalidShape;
    if (iq.len < rows * index_heads * index_dim or out.len < rows * nb) return error.BufferTooSmall;
    if (mag) |m| if (m.len < rows * nb) return error.BufferTooSmall;
    for (0..rows) |r| {
        const span: i64 = @as(i64, pos0) + @as(i64, @intCast(r)) + 1;
        const complete: usize = if (span > 0) @intCast(span >> 2) else 0;
        if (complete <= top_blocks) continue;
        if (complete > nb or pooled.len < complete * index_dim) return error.BufferTooSmall;
        for (0..complete) |b| {
            var total: f64 = 0.0;
            var total_mag: f64 = 0.0;
            const k_row = pooled[b * index_dim .. (b + 1) * index_dim];
            for (0..index_heads) |h| {
                const q_off = (r * index_heads + h) * index_dim;
                const q_row = iq[q_off .. q_off + index_dim];
                var dot: f64 = 0.0;
                var h_mag: f64 = 0.0;
                for (0..index_dim) |d| {
                    const qv: f64 = bf16ToF32(q_row[d]);
                    const kv: f64 = bf16ToF32(k_row[d]);
                    const prod = qv * kv;
                    dot += prod;
                    h_mag += @abs(prod);
                }
                const relu = if (dot <= 0.0) 0.0 else dot;
                total += relu;
                total_mag += h_mag;
            }
            out[r * nb + b] = total * @as(f64, inv_sqrt_dim);
            if (mag) |m| m[r * nb + b] = total_mag * @as(f64, inv_sqrt_dim);
        }
    }
}

/// Bit-exact host oracle for `tf_thor_qsa_select_*`: descending key, lowest-ID tie-break, ascending output order.
pub fn referenceSelectRow(
    a: std.mem.Allocator,
    scores: []const f32,
    end_pos: usize,
    top: usize,
    ratio: usize,
    compact: bool,
    ids_out: []i32,
) !SelectResult {
    if (top == 0 or ratio == 0) return error.InvalidShape;
    const complete = end_pos / ratio;
    if (complete <= top) return .{ .nkr = @intCast(end_pos), .spr = 0, .written = 0 };
    if (scores.len < complete) return error.BufferTooSmall;
    const tail = end_pos - ratio * complete;
    const need_out = if (compact) (top + @as(usize, if (tail > 0) 1 else 0)) else (top * ratio + tail);
    if (ids_out.len < need_out) return error.BufferTooSmall;

    const order = try a.alloc(u32, complete);
    defer a.free(order);
    for (order, 0..) |*slot, i| slot.* = @intCast(i);
    const Ctx = struct {
        sc: []const f32,
        fn lessThan(ctx: @This(), lhs: u32, rhs: u32) bool {
            const ka = scoreOrderKey(ctx.sc[lhs]);
            const kb = scoreOrderKey(ctx.sc[rhs]);
            return if (ka != kb) ka > kb else lhs < rhs;
        }
    };
    std.sort.block(u32, order, Ctx{ .sc = scores }, Ctx.lessThan);
    const chosen = order[0..top];
    std.sort.block(u32, chosen, {}, std.sort.asc(u32));

    if (compact) {
        for (chosen, 0..) |blk, i| ids_out[i] = @intCast(blk);
        if (tail > 0) ids_out[top] = @intCast(complete);
    } else {
        for (chosen, 0..) |blk, p| {
            for (0..ratio) |k| ids_out[p * ratio + k] = @intCast(blk * ratio + k);
        }
        for (0..tail) |k| ids_out[top * ratio + k] = @intCast(ratio * complete + k);
    }
    return .{ .nkr = @intCast(top * ratio + tail), .spr = 1, .written = need_out };
}

test "Thor QSA select: TF_THOR_QSA_SELECT defaults OFF and admits only sm_110" {
    const t = std.testing;
    _ = sys.env.unsetenv(flag);
    try t.expect(!try requested(capability, 64, 1024));
    try t.expect(admits(capability, 64, 1024));
    for ([_]u32{ 70, 80, 86, 89, 120, 121 }) |sm| try t.expect(!admits(sm, 64, 1024));
    try t.expect(!admits(capability, 0, 1024));
    try t.expect(!admits(capability, 64, 0));
    _ = sys.env.setenv(flag, "1", 1);
    defer _ = sys.env.unsetenv(flag);
    try t.expect(try requested(capability, 64, 1024));
    try t.expect(!try requested(120, 64, 1024));
}

test "Thor QSA select: tier picker covers 4K/16K/32K register tiers and 64K..1M streaming" {
    const t = std.testing;
    try t.expectEqual(Tier.k4, pickTier(513));
    try t.expectEqual(Tier.k4, pickTier(1024));
    try t.expectEqual(Tier.k16, pickTier(1025));
    try t.expectEqual(Tier.k16, pickTier(4096));
    try t.expectEqual(Tier.k32, pickTier(4097));
    try t.expectEqual(Tier.k32, pickTier(8192));
    try t.expectEqual(Tier.stream, pickTier(8193));
    try t.expectEqual(Tier.stream, pickTier(250_000));
    try t.expectEqual(@as(u32, 256), tierThreads(.k4));
    try t.expectEqual(@as(u32, 1024), tierThreads(.stream));
    try t.expectEqual(@as(usize, 128), scoreChunkBlocks(64, 128, 20));
    try t.expect(scoreChunkBlocks(64, 4096, 20) % scores_block_step == 0);
}

test "Thor QSA select: bit-exact lowest-ID tie-break, signed zero, subnormals, compact/full, and tail" {
    const t = std.testing;
    const a = t.allocator;
    const n: usize = 600;
    const scores = try a.alloc(f32, n);
    defer a.free(scores);
    for (scores, 0..) |*s, i| {
        s.* = if (i % 5 == 0) -0.0 else if (i % 3 == 0) 0.0 else if (i == 599) @bitCast(@as(u32, 1)) else -1.0;
    }
    scores[590] = 2.0;
    scores[10] = 2.0;
    scores[300] = 2.0;
    var out: [513]i32 = @splat(-1);
    const res = try referenceSelectRow(a, scores, n * 4 + 3, 512, 4, true, &out);
    try t.expectEqual(@as(i32, 1), res.spr);
    try t.expectEqual(@as(i32, 512 * 4 + 3), res.nkr);
    try t.expectEqual(@as(usize, 513), res.written);
    try t.expectEqual(@as(i32, 600), out[512]);
    for (1..512) |i| try t.expect(out[i - 1] < out[i]);
    // Subnormal (index 599) beats +0.0f, and +0.0f beats -0.0f; among -0.0f ties, lowest indices win.
    try t.expectEqual(@as(i32, 599), out[511]);
    try t.expect(scoreOrderKey(@bitCast(@as(u32, 1))) > scoreOrderKey(0.0));
    try t.expect(scoreOrderKey(0.0) > scoreOrderKey(-0.0));
    // Expanded mode emits 4 contiguous token indices per block plus trailing partial tokens.
    var exp_out: [512 * 4 + 3]i32 = @splat(-1);
    const exp_res = try referenceSelectRow(a, scores, n * 4 + 3, 512, 4, false, &exp_out);
    try t.expectEqual(@as(usize, 512 * 4 + 3), exp_res.written);
    for (0..512) |p| try t.expectEqual(out[p] * 4 + 2, exp_out[p * 4 + 2]);
    try t.expectEqual(@as(i32, 600 * 4 + 2), exp_out[512 * 4 + 2]);
    // Dense row (complete <= top) leaves output untouched and sets spr = 0.
    var dense_out: [8]i32 = @splat(-7);
    const d_res = try referenceSelectRow(a, scores, 512 * 4 + 2, 512, 4, true, &dense_out);
    try t.expectEqual(@as(i32, 0), d_res.spr);
    try t.expectEqual(@as(i32, 512 * 4 + 2), d_res.nkr);
    try t.expectEqual(@as(i32, -7), dense_out[0]);
}

test "Thor QSA scores: FP64 reference checks ReLU clamping, NaN retention, and non-sparse row skip" {
    const t = std.testing;
    const a = t.allocator;
    const rows: usize = 2;
    const nb: usize = 514;
    const iq = try a.alloc(u16, rows * index_heads * index_dim);
    defer a.free(iq);
    const pooled = try a.alloc(u16, nb * index_dim);
    defer a.free(pooled);
    @memset(iq, 0);
    @memset(pooled, 0);
    // BF16 1.0 = 0x3f80, -1.0 = 0xbf80, +qNaN = 0x7fc0.
    iq[0] = 0x3f80;
    iq[index_dim] = 0xbf80;
    iq[2 * index_dim] = 0x3f80;
    iq[rows * index_heads * index_dim - index_dim] = 0x7fc0;
    pooled[0] = 0x3f80;
    pooled[index_dim] = 0x3f80;
    const out = try a.alloc(f64, rows * nb);
    defer a.free(out);
    @memset(out, -99.0);
    // pos0 = 2050 -> row 0 complete = 512 (non-sparse, skipped), row 1 complete = 513 (sparse).
    try referenceScoresF64(iq, pooled, 2050, rows, nb, out, null);
    try t.expectEqual(@as(f64, -99.0), out[0]);
    try t.expect(std.math.isNan(out[nb]));
    // Clear NaN on row 1 head 3 and verify exact positive dot sum (1 + 0 + 1 = 2) * inv_sqrt_dim.
    iq[rows * index_heads * index_dim - index_dim] = 0;
    iq[index_heads * index_dim + 0] = 0x3f80;
    iq[index_heads * index_dim + index_dim] = 0xbf80;
    iq[index_heads * index_dim + 2 * index_dim] = 0x3f80;
    try referenceScoresF64(iq, pooled, 2050, rows, nb, out, null);
    try t.expectEqual(@as(f64, 2.0) * @as(f64, inv_sqrt_dim), out[nb]);
}
