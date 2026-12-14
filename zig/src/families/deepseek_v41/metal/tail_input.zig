//! One EXL3 Metal tail window: CUDA layer-20 cache rows, layer-32 boundary streams, and candidate block masks.
const std = @import("std");
const mtl = @import("metal");
const host = @import("dsv41");
const kv = @import("kv.zig");
const scratch = @import("scratch.zig");
const forward = @import("forward.zig");
const pipelines = @import("pipelines.zig");

const geo = host.handoff_geometry;
const codec = host.handoff_codec;
const fp4 = host.handoff_fp4;
const Config = host.config.Config;

pub const max_context = host.stage_range.max_context;
pub const max_window = host.stage_range.max_window;
pub const source_layer: u32 = 20;
pub const candidate_blocks: usize = 2048;
pub const main_row_bytes: usize = 512 * 2; // metal/kv.zig stores compressed latents as [512]bf16
pub const index_row_bytes: usize = kv.index_key_bytes; // 68 B (64 B E2M1 + 4 B UE8M0)

pub const Input = struct {
    position: u32,
    residual: []const u16,
    premix: []const u32,
    pool: []const [geo.cuda_record_bytes]u8,
    index: []const [geo.cuda_index_fp8_bytes]u8,
    candidates: ?[]const i32 = null,
    /// CED replay tail mode: SWA lower bound is `position` (matching CUDA's `ctx.lo` during CED decoder replay).
    ced_replay: bool = false,

    pub fn install(input: Input, slot: *const kv.Slot, bufs: *const forward.Bufs, sc: *const scratch.Scratch, rows: u32) !void {
        try input.check(input.position, slot.limit, rows);
        if (rows > pipelines.max_rows) return error.InvalidTailWindow;
        try installCacheRows(slot, input.position, input.pool, input.index);
        installCandidateMask(sc, input.position, rows, input.candidates);
        const residual = std.mem.sliceAsBytes(input.residual);
        const premix = std.mem.sliceAsBytes(input.premix);
        @memcpy(bufs.bytes(bufs.streams[0], residual.len), residual);
        @memcpy(bufs.bytes(bufs.pres[0], premix.len), premix);
    }

    pub fn check(input: Input, position: u32, limit: u32, rows: u32) !void {
        if (input.position != position) return error.PositionMismatch;
        if (rows == 0 or rows > max_window or limit > max_context or position > limit or rows > limit - position)
            return error.InvalidTailWindow;
        if (input.residual.len != @as(usize, rows) * 20480 or input.premix.len != @as(usize, rows) * 4 or
            input.pool.len != rows or input.index.len != rows) return error.InvalidTailInput;
        if (input.candidates) |cands| {
            if (cands.len != @as(usize, rows) * candidate_blocks) return error.InvalidTailInput;
        } else if (position + rows > 16384) {
            return error.InvalidTailInput;
        }
    }
};

/// Populate `sc.cmask` (`[rows][sc.blocks]` u8) for layer 32's candidate-masked indexer.
fn installCandidateMask(sc: *const scratch.Scratch, position: u32, rows: u32, candidates: ?[]const i32) void {
    const blocks: usize = sc.blocks;
    const cmask = sc.bytes(sc.cmask, @as(usize, rows) * blocks);
    @memset(cmask, 0);
    if (candidates) |cands| {
        for (0..rows) |r| {
            const row_dst = cmask[r * blocks ..][0..blocks];
            const row_cands = cands[r * candidate_blocks ..][0..candidate_blocks];
            for (row_cands) |block_id| {
                if (block_id >= 0) {
                    const b: usize = @intCast(block_id);
                    if (b < blocks) row_dst[b] = 1;
                }
            }
        }
        return;
    }
    for (0..rows) |r| {
        const vis_blocks: usize = (@as(usize, position) + r + 1 + 7) / 8;
        @memset(cmask[r * blocks ..][0..@min(vis_blocks, blocks)], 1);
    }
}

/// Install an arbitrary span of CUDA layer-20 pool + index rows into Metal's ratio-1 layer-20 slot cache.
pub fn installCacheRows(slot: *const kv.Slot, position: u32, pool: []const [geo.cuda_record_bytes]u8, index: []const [geo.cuda_index_fp8_bytes]u8) !void {
    if (pool.len != index.len) return error.InvalidTailInput;
    if (pool.len == 0) return;
    if (position > slot.limit or pool.len > slot.limit - position) return error.InvalidTailWindow;
    if (source_layer >= slot.regions.len) return error.InvalidTailInput;
    const region = &slot.regions[source_layer];
    if (region.pool == null or region.keys == null) return error.InvalidTailInput;
    const end_rows = @as(usize, position) + pool.len;
    const main_all = kv.poolBytes(region, end_rows * main_row_bytes);
    const keys_all = kv.keysBytes(region, end_rows * index_row_bytes);
    try packRows(
        pool,
        index,
        main_all[@as(usize, position) * main_row_bytes ..][0 .. pool.len * main_row_bytes],
        keys_all[@as(usize, position) * index_row_bytes ..][0 .. index.len * index_row_bytes],
    );
}

pub fn packRows(pool: []const [geo.cuda_record_bytes]u8, index: []const [geo.cuda_index_fp8_bytes]u8, main_bf16: []u8, keys_fp4: []u8) !void {
    if (pool.len != index.len or main_bf16.len != pool.len * main_row_bytes or keys_fp4.len != index.len * index_row_bytes)
        return error.InvalidTailInput;
    for (pool, index, 0..) |*data, *key, row| {
        var latent: [512]u16 = undefined;
        var values: [128]u16 = undefined;
        try decodeCompRow(data, &latent);
        try decodeIndexRow(key, &values);
        codec.storeRow(512, &latent, main_bf16[row * main_row_bytes ..][0..main_row_bytes]);
        packIndexFp4(&values, keys_fp4[row * index_row_bytes ..][0..index_row_bytes]);
    }
}

fn decodeCompRow(rec: *const [geo.cuda_record_bytes]u8, out: *[512]u16) !void {
    const values = rec[0..geo.cuda_values_bytes];
    const scales = rec[geo.cuda_values_bytes..][0..geo.cuda_scale_bytes];
    for (0..geo.cuda_tiles) |t| {
        const s = codec.ue8m0(scales[t]) orelse return error.BadKvRow;
        for (t * geo.cuda_tile..(t + 1) * geo.cuda_tile) |d| {
            const v = codec.e4m3(values[d]);
            if (std.math.isNan(v)) return error.BadKvRow;
            const bf = codec.f32ToBf16(@floatCast(@as(f64, v) * s));
            if (!codec.finiteBf16(bf)) return error.BadKvRow;
            out[d] = bf;
        }
    }
    for (0..64) |j| {
        const v = std.mem.readInt(u16, values[geo.cuda_nope + 2 * j ..][0..2], .little);
        if (!codec.finiteBf16(v)) return error.BadKvRow;
        out[geo.cuda_nope + j] = v;
    }
}

fn decodeIndexRow(row: *const [geo.cuda_index_fp8_bytes]u8, out: *[128]u16) !void {
    const scale: f32 = @bitCast(std.mem.readInt(u32, row[128..][0..4], .little));
    if (!std.math.isFinite(scale)) return error.BadIndexRow;
    for (0..128) |d| {
        const v = codec.e4m3(row[d]);
        if (std.math.isNan(v)) return error.BadIndexRow;
        const bf = codec.f32ToBf16(@floatCast(@as(f64, v) * scale));
        if (!codec.finiteBf16(bf)) return error.BadIndexRow;
        out[d] = bf;
    }
}

const min_e8: f32 = 6.0 * 0x1p-126;

fn log2Ceil(z: f32) i32 {
    const b: u32 = @bitCast(z);
    return @as(i32, @intCast((b >> 23) & 255)) - 127 + @intFromBool(b & 0x7fffff != 0);
}

/// Quantize [128]bf16 index key to Metal's 68-byte FP4 format (32-value E2M1 blocks + 4 UE8M0 scales).
fn packIndexFp4(x: *const [128]u16, out: *[index_row_bytes]u8) void {
    const inv6: f32 = 1.0 / 6.0;
    for (0..4) |g| {
        const blk = x[32 * g ..][0..32];
        var amax: f32 = 0;
        for (blk) |v| amax = @max(amax, @abs(codec.bf16ToF32(v)));
        const e = log2Ceil(@max(amax, min_e8) * inv6);
        const inv = @as(f32, @bitCast(@as(u32, @intCast(-e + 127)) << 23));
        for (0..16) |j| {
            const lo = codec.bf16ToF32(blk[2 * j]);
            const hi = codec.bf16ToF32(blk[2 * j + 1]);
            out[16 * g + j] = fp4.e2code(std.math.copysign(@abs(lo) * inv, lo)) |
                (fp4.e2code(std.math.copysign(@abs(hi) * inv, hi)) << 4);
        }
        out[64 + g] = @intCast(e + 127);
    }
}

test "EXL3 stage packs layer 20 into native Metal bf16 pool and FP4 index formats" {
    const t = std.testing;
    var cuda_row: [geo.cuda_record_bytes]u8 = @splat(0);
    @memset(cuda_row[0..448], 0x38); // E4M3 1.0
    @memset(cuda_row[576..583], 127); // UE8M0 2^0 = 1.0
    var key_row: [geo.cuda_index_fp8_bytes]u8 = @splat(0x38);
    std.mem.writeInt(u32, key_row[128..][0..4], @bitCast(@as(f32, 1.0)), .little);
    var main_bf16: [main_row_bytes]u8 = undefined;
    var keys_fp4: [index_row_bytes]u8 = undefined;
    try packRows(&.{cuda_row}, &.{key_row}, &main_bf16, &keys_fp4);
    try t.expectEqual(@as(u16, 0x3f80), std.mem.readInt(u16, main_bf16[0..2], .little));
    try t.expectEqual(@as(u16, 0x0000), std.mem.readInt(u16, main_bf16[448 * 2 ..][0..2], .little));
    try t.expectEqual(@as(u8, 0x66), keys_fp4[0]);
    try t.expectEqual(@as(u8, 125), keys_fp4[64]);

    // Non-exact fp32 scale rounds cleanly instead of failing.
    std.mem.writeInt(u32, key_row[128..][0..4], @bitCast(@as(f32, 0.37)), .little);
    try packRows(&.{cuda_row}, &.{key_row}, &main_bf16, &keys_fp4);

    // Invalid UE8M0 scale (255) and non-finite index scale are rejected.
    cuda_row[576] = 255;
    try t.expectError(error.BadKvRow, packRows(&.{cuda_row}, &.{key_row}, &main_bf16, &keys_fp4));
    cuda_row[576] = 127;
    std.mem.writeInt(u32, key_row[128..][0..4], @bitCast(std.math.nan(f32)), .little);
    try t.expectError(error.BadIndexRow, packRows(&.{cuda_row}, &.{key_row}, &main_bf16, &keys_fp4));
}

test "EXL3 stage refuses mismatched, over-capacity, and unmasked long-context windows" {
    const t = std.testing;
    const input: Input = .{ .position = 20, .residual = &.{}, .premix = &.{}, .pool = &.{}, .index = &.{} };
    try t.expectError(error.PositionMismatch, input.check(21, 32, 1));
    try t.expectError(error.InvalidTailWindow, input.check(20, 32, 13));
    try t.expectError(error.InvalidTailInput, input.check(20, 32, 1));

    var residual: [20480]u16 = @splat(0);
    var premix: [4]u32 = @splat(0);
    const pool = [_][geo.cuda_record_bytes]u8{@splat(0)};
    const index = [_][geo.cuda_index_fp8_bytes]u8{@splat(0)};
    const long_no_cand: Input = .{ .position = 16384, .residual = &residual, .premix = &premix, .pool = &pool, .index = &index };
    try t.expectError(error.InvalidTailInput, long_no_cand.check(16384, 32768, 1));
    var cands: [candidate_blocks]i32 = @splat(0);
    var long_with_cand = long_no_cand;
    long_with_cand.candidates = &cands;
    try long_with_cand.check(16384, 32768, 1);
}

test "EXL3 tail installs a CUDA window in actual Metal buffers" {
    if (@import("builtin").os.tag != .macos) return error.SkipZigTest;
    const t = std.testing;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const c: Config = .{};
    var slot = try kv.Slot.initTail(t.allocator, device, &c, 32, host.stage_range.ranges[2].first);
    defer slot.deinit();
    try t.expect(slot.regions[20].pool != null);
    try t.expect(slot.regions[20].keys != null);
    try t.expect(slot.regions[2].pool == null);
    var bufs = try forward.Bufs.init(device, &c);
    defer bufs.deinit();
    var sc = try scratch.Scratch.init(device, &c, 32);
    defer sc.deinit();
    const residual = try t.allocator.alloc(u16, 20480);
    defer t.allocator.free(residual);
    @memset(residual, 0x3f80);
    const premix: [4]u32 = @splat(0x3e800000);
    var pool_row: [geo.cuda_record_bytes]u8 = @splat(0);
    @memset(pool_row[0..448], 0x38);
    @memset(pool_row[576..583], 127);
    var key_row: [geo.cuda_index_fp8_bytes]u8 = @splat(0x38);
    std.mem.writeInt(u32, key_row[128..][0..4], @bitCast(@as(f32, 1.0)), .little);
    const input: Input = .{ .position = 0, .residual = residual, .premix = &premix, .pool = &.{pool_row}, .index = &.{key_row} };
    try input.install(&slot, &bufs, &sc, 1);
    const main_bytes = kv.poolBytes(&slot.regions[20], main_row_bytes);
    const key_bytes = kv.keysBytes(&slot.regions[20], index_row_bytes);
    try t.expectEqual(@as(u16, 0x3f80), std.mem.readInt(u16, main_bytes[0..2], .little));
    try t.expectEqual(@as(u8, 0x66), key_bytes[0]);
    try t.expectEqual(@as(u8, 125), key_bytes[64]);
    try t.expectEqual(@as(u8, 1), sc.bytes(sc.cmask, sc.blocks)[0]);
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(residual), bufs.bytes(bufs.streams[0], 40960));
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(&premix), bufs.bytes(bufs.pres[0], 16));
}
