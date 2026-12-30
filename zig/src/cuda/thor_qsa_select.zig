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
/// Finite negative poison sentinel (`-6.2598534e+18f`) distinct from valid non-negative scores, +Inf, and any NaN.
pub const score_poison_bits: u32 = 0xdead_beef;
pub const select_reg_threads: u32 = 256;
pub const select_stream_threads: u32 = 1024;
pub const max_rows: usize = std.math.maxInt(i32) / index_heads;
pub const max_blocks: usize = (std.math.maxInt(i32) / scores_block_step) * scores_block_step;
pub const max_grid_x: u32 = std.math.maxInt(i32);
pub const max_grid_y: u32 = std.math.maxInt(u16);

pub const Tier = enum { k4, k16, k32, stream };

pub const TensorMap = extern struct { words: [16]u64 align(64) };
pub const TensorMapEncode = *const fn (*TensorMap, c_uint, u32, ?*anyopaque, [*]const u64, [*]const u64, [*]const u32, [*]const u32, c_uint, c_uint, c_uint, c_uint) callconv(.c) c_int;

pub const ScoreLaunch = struct {
    grid_x: u32,
    grid_y: u32,
    chunk_blocks: i32,
};

pub const SelectLaunch = struct {
    grid_x: u32,
    tier: Tier,
    threads: u32,
    max_complete: usize,
};

pub const SelectResult = struct {
    nkr: i32,
    spr: i32,
    written: usize,
};

fn divCeil(n: usize, d: usize) usize {
    return 1 + (n - 1) / d;
}

/// True only when TF_THOR_QSA_SELECT=1 is opted in and the device, position span, and shape fit sm_110a bounds.
pub fn requested(cap: u32, pos0: i32, rows: usize, total_blocks: usize) !bool {
    return try sys.environment.read(bool, flag, false) and admits(cap, pos0, rows, total_blocks);
}

/// Admits only Jetson AGX Thor (sm_110a) with bounded CUDA position span, argument, and grid dimensions.
pub fn admits(cap: u32, pos0: i32, rows: usize, total_blocks: usize) bool {
    if (cap != capability) return false;
    _ = scoreLaunch(pos0, rows, total_blocks, 1) catch return false;
    _ = selectLaunch(pos0, rows, total_blocks) catch return false;
    return true;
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
pub fn scoreChunkBlocks(rows: usize, blocks: usize, sms: usize) !i32 {
    if (rows == 0 or rows > max_rows or blocks == 0 or blocks > max_blocks) return error.InvalidShape;
    const row_tiles = divCeil(rows, scores_rows_cta);
    const raw_target_y = @max(@as(usize, 1), @max(@as(usize, 1), sms) / row_tiles);
    const target_y = @min(raw_target_y, max_grid_y);
    const raw = divCeil(blocks, target_y);
    const aligned = std.math.mul(usize, divCeil(raw, scores_block_step), scores_block_step) catch return error.InvalidShape;
    if (aligned == 0 or aligned > std.math.maxInt(i32)) return error.InvalidShape;
    return @intCast(aligned);
}

/// Validates that `pos0 >= 0`, `1 <= rows <= max_rows`, and `pos0 + rows` fits in signed 32-bit `int`.
pub fn maxEndPos(pos0: i32, rows: usize) !i32 {
    if (pos0 < 0 or rows == 0 or rows > max_rows) return error.InvalidShape;
    const end_span = std.math.add(i64, @as(i64, pos0), @as(i64, @intCast(rows))) catch return error.InvalidShape;
    if (end_span > std.math.maxInt(i32)) return error.InvalidShape;
    return @intCast(end_span);
}

/// Maximum completed 4-token blocks reached across `rows` starting at token position `pos0`.
pub fn maxCompletedBlocks(pos0: i32, rows: usize) !usize {
    const end_span = try maxEndPos(pos0, rows);
    return @intCast(@as(u32, @intCast(end_span)) / block_ratio);
}

/// Validates score position span and launch bounds, returning CUDA grid dimensions and block chunk size.
pub fn scoreLaunch(pos0: i32, rows: usize, blocks: usize, sms: usize) !ScoreLaunch {
    const max_complete = try maxCompletedBlocks(pos0, rows);
    if (blocks == 0 or blocks > max_blocks or max_complete > blocks) return error.InvalidShape;
    _ = std.math.mul(usize, rows, blocks) catch return error.InvalidShape;
    const chunk = try scoreChunkBlocks(rows, blocks, sms);
    const gx = divCeil(rows, scores_rows_cta);
    const gy = divCeil(blocks, @intCast(chunk));
    if (gx == 0 or gx > max_grid_x or gy == 0 or gy > max_grid_y) return error.InvalidShape;
    return .{ .grid_x = @intCast(gx), .grid_y = @intCast(gy), .chunk_blocks = chunk };
}

/// Validates select position span and launch bounds, returning CUDA grid width, tier, and thread count.
pub fn selectLaunch(pos0: i32, rows: usize, blocks: usize) !SelectLaunch {
    const max_complete = try maxCompletedBlocks(pos0, rows);
    if (blocks == 0 or blocks > max_blocks or max_complete > blocks) return error.InvalidShape;
    _ = std.math.mul(usize, rows, blocks) catch return error.InvalidShape;
    if (rows > max_grid_x) return error.InvalidShape;
    const tier = pickTier(max_complete);
    return .{
        .grid_x = @intCast(rows),
        .tier = tier,
        .threads = tierThreads(tier),
        .max_complete = max_complete,
    };
}

/// Exact FP32 bit match for 0-ULP score qualification; class-matches NaN/±Inf and rejects unwritten poison.
pub fn scoreMatchesExact(got: f32, want: f64) bool {
    if (@as(u32, @bitCast(got)) == score_poison_bits) return false;
    if (std.math.isNan(want)) return std.math.isNan(got);
    if (std.math.isInf(want)) return std.math.isInf(got) and ((want > 0.0) == (got > 0.0));
    if (!std.math.isFinite(got)) return false;
    const want_f32: f32 = @floatCast(want);
    if (!std.math.isFinite(want_f32)) return false;
    return @as(u32, @bitCast(got)) == @as(u32, @bitCast(want_f32));
}

/// Class-matches NaN/+Inf/-Inf, requires a finite non-negative tolerance for finite `want`, and rejects poison.
pub fn scoreMatches(got: f32, want: f64, tol: f64) bool {
    if (@as(u32, @bitCast(got)) == score_poison_bits) return false;
    const gf: f64 = got;
    if (std.math.isNan(want)) return std.math.isNan(gf);
    if (std.math.isInf(want)) return std.math.isInf(gf) and ((want > 0.0) == (gf > 0.0));
    if (!std.math.isFinite(gf) or !std.math.isFinite(tol) or tol < 0.0) return false;
    return @abs(gf - want) <= tol;
}

/// Encodes a 2D BF16 128B-swizzled TMA tensor map for `n_rows` vectors of 128 BF16 elements.
pub fn encodeBf16RowsMap(enc: TensorMapEncode, dev_ptr: u64, n_rows: usize, box_rows: u32) !TensorMap {
    if (dev_ptr == 0 or (dev_ptr & 15) != 0 or n_rows == 0 or n_rows > std.math.maxInt(i32) or box_rows == 0 or box_rows > 256) {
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
    _ = try maxEndPos(pos0, rows);
    if (nb == 0) return error.InvalidShape;
    const iq_need = std.math.mul(usize, rows, index_heads * index_dim) catch return error.InvalidShape;
    const out_need = std.math.mul(usize, rows, nb) catch return error.InvalidShape;
    if (iq.len < iq_need or out.len < out_need) return error.BufferTooSmall;
    if (mag) |m| if (m.len < out_need) return error.BufferTooSmall;
    for (0..rows) |r| {
        const span: i64 = @as(i64, pos0) + @as(i64, @intCast(r)) + 1;
        const complete: usize = if (span > 0) @intCast(span >> 2) else 0;
        if (complete <= top_blocks) continue;
        const pool_need = std.math.mul(usize, complete, index_dim) catch return error.InvalidShape;
        if (complete > nb or pooled.len < pool_need) return error.BufferTooSmall;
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
                // A -Inf BF16 dot clamps to exact 0.0 under ReLU in every accumulation order without adding Inf error.
                if (!(std.math.isInf(dot) and dot < 0.0)) total_mag += h_mag;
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
    if (top == 0 or ratio == 0 or end_pos > std.math.maxInt(i32)) return error.InvalidShape;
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

test "Thor QSA select: TF_THOR_QSA_SELECT defaults OFF and admits only sm_110 within bounds" {
    const t = std.testing;
    const max_i32 = std.math.maxInt(i32);
    const max_complete = @as(usize, max_i32 / block_ratio);
    _ = sys.env.unsetenv(flag);
    try t.expect(!try requested(capability, 2560, 64, 1024));
    try t.expect(admits(capability, 2560, 64, 1024));
    for ([_]u32{ 70, 80, 86, 89, 120, 121 }) |sm| try t.expect(!admits(sm, 2560, 64, 1024));
    try t.expect(!admits(capability, 0, 0, 1024));
    try t.expect(!admits(capability, 0, 64, 0));
    try t.expect(!admits(capability, -1, 1, 1024));
    try t.expect(!admits(capability, std.math.minInt(i32), 1, 1024));
    try t.expect(!admits(capability, 0, std.math.maxInt(usize), 128));
    try t.expect(!admits(capability, 0, 64, std.math.maxInt(usize)));
    try t.expect(!admits(capability, 0, max_rows + 1, max_blocks));
    try t.expect(!admits(capability, 0, 64, max_blocks + 1));
    try t.expect(!admits(capability, 2560, 64, 655));
    try t.expect(admits(capability, 2560, 64, 656));
    try t.expect(admits(capability, 0, max_rows, max_rows / block_ratio));
    try t.expect(admits(capability, 0, 64, max_blocks));
    try t.expect(admits(capability, max_i32 - 1, 1, max_complete));
    try t.expect(admits(capability, max_i32 - 1, 1, max_complete + 1));
    try t.expect(!admits(capability, max_i32 - 1, 1, max_complete - 1));
    try t.expect(!admits(capability, max_i32, 1, max_complete + 1));
    _ = sys.env.setenv(flag, "1", 1);
    defer _ = sys.env.unsetenv(flag);
    try t.expect(try requested(capability, 2560, 64, 1024));
    try t.expect(!try requested(120, 2560, 64, 1024));
    try t.expect(!try requested(capability, max_i32, 1, max_complete + 1));
}

test "Thor QSA select: tier picker, overflow-free scoreChunkBlocks, and CUDA launch bounds" {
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
    try t.expectEqual(@as(i32, 128), try scoreChunkBlocks(64, 128, 20));
    try t.expect(@mod(try scoreChunkBlocks(64, 4096, 20), @as(i32, scores_block_step)) == 0);
    try t.expectError(error.InvalidShape, scoreChunkBlocks(0, 128, 20));
    try t.expectError(error.InvalidShape, scoreChunkBlocks(64, 0, 20));
    try t.expectError(error.InvalidShape, scoreChunkBlocks(std.math.maxInt(usize), 128, 20));
    try t.expectError(error.InvalidShape, scoreChunkBlocks(64, std.math.maxInt(usize), 20));
    try t.expectError(error.InvalidShape, scoreChunkBlocks(max_rows + 1, 128, 20));
    try t.expectError(error.InvalidShape, scoreChunkBlocks(64, max_blocks + 1, 20));
    const wide = try scoreLaunch(0, 64, max_blocks, std.math.maxInt(usize));
    try t.expect(wide.grid_y <= max_grid_y);
    try t.expect(@mod(wide.chunk_blocks, @as(i32, scores_block_step)) == 0);
    const tall = try scoreLaunch(0, max_rows, max_rows / block_ratio, 20);
    try t.expectEqual(@as(u32, @intCast(divCeil(max_rows, scores_rows_cta))), tall.grid_x);
    try t.expectEqual(@as(usize, 656), try maxCompletedBlocks(2560, 64));
    try t.expectEqual(@as(usize, 642), try maxCompletedBlocks(2560, 8));
    try t.expectEqual(@as(usize, 527), try maxCompletedBlocks(2044, 65));
    try t.expectEqual(@as(usize, 1040), try maxCompletedBlocks(4096, 64));
    const cyc = try scoreLaunch(2560, 64, 768, 1);
    try t.expectEqual(@as(u32, 1), cyc.grid_x);
    try t.expectEqual(@as(u32, 1), cyc.grid_y);
    try t.expectEqual(@as(i32, 768), cyc.chunk_blocks);
    try t.expectEqual(@as(usize, 6), divCeil(656, scores_block_step));
    const split = try scoreLaunch(4096, 64, 1152, 2);
    try t.expectEqual(@as(u32, 1), split.grid_x);
    try t.expectEqual(@as(u32, 2), split.grid_y);
    try t.expectEqual(@as(i32, 640), split.chunk_blocks);
}

test "Thor QSA scores and select: checked int32 position-span boundaries reject overflow" {
    const t = std.testing;
    const max_i32 = std.math.maxInt(i32);
    const max_complete = @as(usize, max_i32 / block_ratio);
    const cases = [_]usize{ 1, 64, 65, max_rows };
    for (cases) |rows| {
        const max_pos0: i32 = max_i32 - @as(i32, @intCast(rows));
        try t.expectEqual(max_i32, try maxEndPos(max_pos0, rows));
        try t.expectEqual(max_complete, try maxCompletedBlocks(max_pos0, rows));
        try t.expect(admits(capability, max_pos0, rows, max_complete));
        try t.expect(admits(capability, max_pos0, rows, max_complete + 1));
        try t.expect(!admits(capability, max_pos0, rows, max_complete - 1));
        const sc = try scoreLaunch(max_pos0, rows, max_complete, 20);
        try t.expectEqual(@as(u32, @intCast(divCeil(rows, scores_rows_cta))), sc.grid_x);
        try t.expect(sc.grid_y >= 1 and sc.grid_y <= max_grid_y);
        const sel = try selectLaunch(max_pos0, rows, max_complete);
        try t.expectEqual(@as(u32, @intCast(rows)), sel.grid_x);
        try t.expectEqual(Tier.stream, sel.tier);
        try t.expectEqual(select_stream_threads, sel.threads);
        try t.expectEqual(max_complete, sel.max_complete);
        try t.expectError(error.InvalidShape, scoreLaunch(max_pos0, rows, max_complete - 1, 20));
        try t.expectError(error.InvalidShape, selectLaunch(max_pos0, rows, max_complete - 1));

        const over_pos0: i32 = max_pos0 + 1;
        try t.expectError(error.InvalidShape, maxEndPos(over_pos0, rows));
        try t.expectError(error.InvalidShape, maxCompletedBlocks(over_pos0, rows));
        try t.expect(!admits(capability, over_pos0, rows, max_complete + 1));
        try t.expectError(error.InvalidShape, scoreLaunch(over_pos0, rows, max_complete + 1, 20));
        try t.expectError(error.InvalidShape, selectLaunch(over_pos0, rows, max_complete + 1));
    }
    try t.expectError(error.InvalidShape, maxEndPos(-1, 1));
    try t.expectError(error.InvalidShape, maxEndPos(std.math.minInt(i32), 1));
    try t.expectError(error.InvalidShape, scoreLaunch(-1, 1, 1024, 20));
    try t.expectError(error.InvalidShape, selectLaunch(-1, 1, 1024));
    const sel_k4 = try selectLaunch(2560, 64, 768);
    try t.expectEqual(Tier.k4, sel_k4.tier);
    try t.expectEqual(select_reg_threads, sel_k4.threads);
    const sel_k16 = try selectLaunch(4096, 64, 1152);
    try t.expectEqual(Tier.k16, sel_k16.tier);
    const sel_k32 = try selectLaunch(20_000, 4, 6144);
    try t.expectEqual(Tier.k32, sel_k32.tier);
    var dummy_q: [index_heads * index_dim]u16 = @splat(0);
    var dummy_k: [index_dim]u16 = @splat(0);
    var dummy_out = [_]f64{0};
    try t.expectError(error.InvalidShape, referenceScoresF64(&dummy_q, &dummy_k, max_i32, 1, 1, &dummy_out, null));
    try t.expectError(error.InvalidShape, referenceScoresF64(&dummy_q, &dummy_k, -1, 1, 1, &dummy_out, null));
    var dummy_scores = [_]f32{0};
    var dummy_ids = [_]i32{0};
    try t.expectError(error.InvalidShape, referenceSelectRow(t.allocator, &dummy_scores, @as(usize, max_i32) + 1, top_blocks, block_ratio, true, &dummy_ids));
}

test "Thor QSA scores: poison sentinel, 0-ULP exact bits, finite bounds, and -Inf pre-ReLU mag" {
    const t = std.testing;
    const a = t.allocator;
    const poison: f32 = @bitCast(score_poison_bits);
    const pinf_f32: f32 = std.math.inf(f32);
    const ninf_f32: f32 = -std.math.inf(f32);
    const nan_f32: f32 = std.math.nan(f32);
    const pinf_f64: f64 = std.math.inf(f64);
    const ninf_f64: f64 = -std.math.inf(f64);
    const nan_f64: f64 = std.math.nan(f64);
    try t.expect(std.math.isFinite(poison) and poison < 0.0);
    try t.expect(!scoreMatchesExact(poison, nan_f64));
    try t.expect(!scoreMatches(poison, nan_f64, 0.0));
    try t.expect(!scoreMatches(poison, pinf_f64, 0.0));
    try t.expect(!scoreMatches(poison, 0.0, 1e30));
    try t.expect(scoreMatches(pinf_f32, pinf_f64, 1e-4));
    try t.expect(scoreMatches(ninf_f32, ninf_f64, 1e-4));
    try t.expect(scoreMatches(nan_f32, nan_f64, 1e-4));
    try t.expect(scoreMatchesExact(nan_f32, nan_f64));
    try t.expect(!scoreMatches(0.0, pinf_f64, pinf_f64));
    try t.expect(!scoreMatches(0.0, ninf_f64, pinf_f64));
    try t.expect(!scoreMatches(pinf_f32, ninf_f64, pinf_f64));
    try t.expect(!scoreMatches(pinf_f32, 0.0, 1e-4));
    try t.expect(!scoreMatches(nan_f32, 0.0, 1e-4));
    try t.expect(!scoreMatches(0.0, nan_f64, 1e-4));
    try t.expect(scoreMatches(1.5, 1.5, 0.0));
    // Exact FP32 bit match rejects 1-ULP bump (0x423504f4 vs 0x423504f3) and signed-zero mismatch.
    const want512 = 512.0 * @as(f64, inv_sqrt_dim);
    try t.expect(scoreMatchesExact(@bitCast(@as(u32, 0x4235_04f3)), want512));
    try t.expect(!scoreMatchesExact(@bitCast(@as(u32, 0x4235_04f4)), want512));
    try t.expect(!scoreMatchesExact(@bitCast(@as(u32, 0x4235_04f2)), want512));
    try t.expect(scoreMatchesExact(0.0, 0.0));
    try t.expect(!scoreMatchesExact(-0.0, 0.0));
    // Nonfinite or negative tolerance fails closed on finite reference scores.
    try t.expect(!scoreMatches(-1234.0, 33.941125, pinf_f64));
    try t.expect(!scoreMatches(33.941125, 33.941125, pinf_f64));
    try t.expect(!scoreMatches(33.941125, 33.941125, nan_f64));
    try t.expect(!scoreMatches(33.941125, 33.941125, -1e-6));
    // Pre-ReLU -Inf in head 0 with finite heads 1..3 yields finite want (33.941125) and finite mag.
    const nb: usize = 513;
    const iq = try a.alloc(u16, index_heads * index_dim);
    defer a.free(iq);
    const pooled = try a.alloc(u16, nb * index_dim);
    defer a.free(pooled);
    @memset(iq, 0x3f80);
    @memset(pooled, 0x3f80);
    iq[0] = 0xff80;
    const out = try a.alloc(f64, nb);
    defer a.free(out);
    const mag = try a.alloc(f64, nb);
    defer a.free(mag);
    try referenceScoresF64(iq, pooled, 2051, 1, nb, out, mag);
    try t.expectEqual(384.0 * @as(f64, inv_sqrt_dim), out[0]);
    try t.expect(std.math.isFinite(mag[0]));
    try t.expectEqual(384.0 * @as(f64, inv_sqrt_dim), mag[0]);
    try t.expect(scoreMatchesExact(@bitCast(@as(u32, 0x4207_c3b6)), out[0]));
    try t.expect(!scoreMatchesExact(@bitCast(@as(u32, 0x4207_c3b7)), out[0]));
    try t.expect(!scoreMatches(-1234.0, out[0], 1e-3));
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
