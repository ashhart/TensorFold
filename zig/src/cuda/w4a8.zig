//! Prompt matmuls with int8 activations on MLX affine 4-bit tiles (w4a8_prefill.cu): the quantizer, then the int8 mma.
const Module = @import("module.zig").Module;
const Function = @import("module.zig").Function;
const Stream = @import("stream.zig").Stream;
const launch_ = @import("launch.zig");
const Affine4 = @import("qlinear.zig").Affine4;
const env = @import("sys").environment;

/// tf_w4a8_prefill's four stages: 128 rows of 64 inputs, their scales and sums, 128 columns' words, scales, biases.
pub const smem = 4 * (128 * 64 + 128 * 8 + 128 * 32 + 128 * 4);

pub const Kernels = struct {
    quantize: Function,
    prefill: Function,
    tiles: [tile_shapes.len]Function = undefined, // [0] is prefill
    diff: Function = undefined, // TF_QWEN_INT8_TILES_VERIFY's bitwise comparison
    sms: usize = 170,

    pub fn resolve(m: Module) !Kernels {
        var k: Kernels = .{ .quantize = try m.function("tf_w4a8_quantize"), .prefill = try m.function("tf_w4a8_prefill") };
        try k.prefill.allowDynamicShared(smem);
        k.tiles[0] = k.prefill;
        inline for (tile_shapes[1..], 1..) |t, i| {
            k.tiles[i] = try m.function(t.name);
            try k.tiles[i].allowDynamicShared(t.smem);
        }
        k.diff = try m.function("tf_w4a8_diff");
        var dev: @import("abi.zig").Device = 0;
        try m.d.check(m.d.api.cuCtxGetDevice(&dev), "cuCtxGetDevice");
        var sms: c_int = 0;
        try m.d.check(m.d.api.cuDeviceGetAttribute(&sms, .multiprocessor_count, dev), "cuDeviceGetAttribute");
        k.sms = @intCast(@max(sms, 1));
        return k;
    }

    /// Scratch bytes for `rows` rows of up to `k` inputs: their int8 codes, then their group scales and sums.
    pub fn scratch(rows: usize, k: usize) usize {
        return rows * k + 2 * rows * (k / 64) * 4;
    }

    /// Quantize and read its verdict before any consumer, with the same seven-argument CUDA ABI for every caller.
    pub fn quantizeRows(kk: Kernels, s: Stream, x: u64, codes: u64, scales: u64, sums: u64, rows: usize, k: usize, ldx: usize, flag: u64, exceptional: *u32) !void {
        const width: c_int = @intCast(k);
        const stride: c_int = @intCast(ldx);
        // the mark starts clear, and the quantizer raises it for an exceptional group
        try s.d.check(s.d.api.cuMemsetD8Async(flag, 0, 4, s.handle), "cuMemsetD8Async");
        var a: launch_.Args = .{};
        inline for (.{ x, codes, scales, sums, width, stride, flag }) |v| a.add(v);
        try launch_.launch(kk.quantize, .{ .grid = .{ .x = @intCast(rows), .y = @intCast((k / 64 + 3) / 4) }, .block = .{ .x = 128 } }, s, &a);
        // the quantizer's verdict decides the chunk's precision
        try s.d.check(s.d.api.cuMemcpyDtoHAsync_v2(exceptional, flag, 4, s.handle), "cuMemcpyDtoHAsync");
        try s.synchronize();
    }

    /// out (rows, q.n) bf16 = x (rows, q.k) bf16 through q: x quantized a 64-input group into `ws`, then the int8 mma.
    pub fn prompt(kk: Kernels, s: Stream, x: u64, q: Affine4, out: u64, rows: usize, ws: u64, flag: u64, exceptional: *u32) !void {
        const groups = q.k / 64;
        const xa = ws + rows * q.k;
        const xs = xa + rows * groups * 4;
        try kk.quantizeRows(s, x, ws, xa, xs, rows, q.k, q.k, flag, exceptional);
        if (exceptional.* != 0) return;
        const i = if (tilesOn()) chooseTile(rows, q.n, q.k, kk.sms) else 0;
        const t = tile_shapes[i];
        const rows_t = (rows + t.bm - 1) / t.bm;
        const band = (12 << 20) / (t.bm * q.k * 2); // the bf16 prompt GEMM's row bands
        const group = @max(1, @min(rows_t, band));
        var b: launch_.Args = .{};
        inline for (.{ ws, xa, xs, q.w, q.s, q.b, out }) |v| b.add(v);
        inline for (.{ rows, q.n, q.k, q.npad, group }) |v| b.add(@as(c_int, @intCast(v)));
        try launch_.launch(kk.tiles[i], .{ .grid = .{ .x = @intCast(rows_t * ((q.n + t.bn - 1) / t.bn)) }, .block = .{ .x = t.threads }, .shared = t.smem }, s, &b);
        if (i != 0 and verifyLevel() != 0) try kk.verifyTile(s, ws, xa, xs, q, out, rows, i);
    }

    /// TF_QWEN_INT8_TILES_VERIFY: tf_w4a8_prefill beside the chosen tile, word for word; level 2 makes it differ.
    fn verifyTile(kk: Kernels, s: Stream, ws: u64, xa: u64, xs: u64, q: Affine4, out: u64, rows: usize, i: usize) !void {
        const words = rows * q.n;
        if (verify_ref == null or verify_ref.?.len < words * 2) {
            if (verify_ref) |*r| r.free();
            verify_ref = null;
            try s.synchronize();
            verify_ref = try DeviceBuffer.alloc(s.d, words * 2);
        }
        if (verify_bad == null) verify_bad = try DeviceBuffer.alloc(s.d, 4);
        const ref = verify_ref.?.ptr;
        const bad = verify_bad.?.ptr;
        const rows_t = (rows + 127) / 128;
        const group = @max(1, @min(rows_t, (12 << 20) / (128 * q.k * 2)));
        var b: launch_.Args = .{};
        inline for (.{ ws, if (verifyLevel() == 2) xs else xa, xs, q.w, q.s, q.b, ref }) |v| b.add(v);
        inline for (.{ rows, q.n, q.k, q.npad, group }) |v| b.add(@as(c_int, @intCast(v)));
        try launch_.launch(kk.prefill, .{ .grid = .{ .x = @intCast(rows_t * ((q.n + 127) / 128)) }, .block = .{ .x = 256 }, .shared = smem }, s, &b);
        try s.d.check(s.d.api.cuMemsetD8Async(bad, 0, 4, s.handle), "cuMemsetD8Async");
        var c: launch_.Args = .{};
        inline for (.{ out, ref }) |v| c.add(v);
        c.add(@as(i64, @intCast(words)));
        c.add(bad);
        try launch_.launch(kk.diff, .{ .grid = .{ .x = @intCast(@min((words + 255) / 256, 4096)) }, .block = .{ .x = 256 } }, s, &c);
        var n: u32 = 0;
        try s.d.check(s.d.api.cuMemcpyDtoHAsync_v2(&n, bad, 4, s.handle), "cuMemcpyDtoHAsync");
        try s.synchronize();
        if (n != 0) {
            @import("std").log.err("TF_QWEN_INT8_TILES_VERIFY: {d} of {d} words differ ({d} rows, n {d}, k {d}, tile {s})", .{ n, words, rows, q.n, q.k, tile_shapes[i].name });
            @panic("TF_QWEN_INT8_TILES_VERIFY: a smaller int8 tile differs from tf_w4a8_prefill");
        }
    }
};

const DeviceBuffer = @import("memory.zig").DeviceBuffer;
var verify_ref: ?DeviceBuffer = null;
var verify_bad: ?DeviceBuffer = null;
var verify_cached: ?u8 = null;
/// TF_QWEN_INT8_TILES_VERIFY: 1 compares a smaller-tile GEMM with tf_w4a8_prefill; 2 makes the reference differ.
pub fn verifyLevel() u8 {
    if (verify_cached) |v| return v;
    const x: u32 = env.value(u32, "TF_QWEN_INT8_TILES_VERIFY", @import("profile").lookup("TF_QWEN_INT8_TILES_VERIFY"), 0) catch 0;
    const v: u8 = if (x == 1) 1 else if (x == 2) 2 else 0;
    verify_cached = v;
    if (v != 0) @import("std").log.info("TF_QWEN_INT8_TILES_VERIFY={d}: smaller-tile int8 GEMMs are compared with tf_w4a8_prefill{s}", .{ v, if (v == 2) " (planted difference: must abort)" else "" });
    return v;
}

/// TF_QWEN_INT8_TILES=1: a tile changes which outputs a block holds, never an output's chain; 0 keeps the 128 x 128.
pub const TileShape = struct { name: [:0]const u8, bm: usize, bn: usize, threads: u32, smem: u32, floor_us: f32, block_group_us: f32 };
/// floor_us: a block's K loop at K = 5,120 (one block an SM); block_group_us: an SM's time per 64-input group.
pub const tile_shapes = [_]TileShape{
    .{ .name = "tf_w4a8_prefill", .bm = 128, .bn = 128, .threads = 256, .smem = smem, .floor_us = 70.5, .block_group_us = 0.98 },
    .{ .name = "tf_w4a8_prefill_m64", .bm = 64, .bn = 128, .threads = 256, .smem = 4 * (64 * 64 + 64 * 8 + 128 * 32 + 128 * 4), .floor_us = 40.3, .block_group_us = 0.461 },
    .{ .name = "tf_w4a8_prefill_m32", .bm = 32, .bn = 128, .threads = 256, .smem = 4 * (32 * 64 + 32 * 8 + 128 * 32 + 128 * 4), .floor_us = 28.2, .block_group_us = 0.272 },
    .{ .name = "tf_w4a8_prefill_m16", .bm = 16, .bn = 64, .threads = 128, .smem = 4 * (16 * 64 + 16 * 8 + 64 * 32 + 64 * 4), .floor_us = 15.6, .block_group_us = 0.1025 },
};
var tiles_cached: ?bool = null;
pub fn tilesOn() bool {
    if (tiles_cached) |v| return v;
    const v = env.value(bool, "TF_QWEN_INT8_TILES", @import("profile").lookup("TF_QWEN_INT8_TILES"), false) catch false;
    tiles_cached = v;
    if (v) @import("std").log.info("TF_QWEN_INT8_TILES=1: int8 prompt GEMMs take a smaller tile where the 128 x 128 grid leaves SMs idle", .{});
    return v;
}

/// The tile with the least predicted time: one block's K loop, or the grid's block-groups spread over the SMs.
pub fn chooseTile(rows: usize, n: usize, k: usize, sms: usize) usize {
    var best: usize = 0;
    var best_t: f32 = 0;
    for (tile_shapes, 0..) |t, i| {
        const blocks: f32 = @floatFromInt(((rows + t.bm - 1) / t.bm) * ((n + t.bn - 1) / t.bn));
        const kf: f32 = @floatFromInt(k);
        const p = @max(t.floor_us * kf / 5120.0, blocks * (kf / 64.0) * t.block_group_us / @as(f32, @floatFromInt(sms)));
        const v = if (i == 0) p else p / 0.97; // a smaller tile must win by 3 %
        if (i == 0 or v < best_t) {
            best_t = v;
            best = i;
        }
    }
    return best;
}

test "w4a8 prompt tiles: the measured winners" {
    const t = @import("std").testing;
    // (rows, n, k) -> tile, on an RTX 5090 at 170 SMs
    for ([_][4]usize{ .{ 7, 17408, 5120, 3 }, .{ 7, 5120, 17408, 3 }, .{ 110, 48, 5120, 3 }, .{ 110, 17408, 5120, 1 }, .{ 410, 12288, 5120, 1 }, .{ 1510, 17408, 5120, 1 } }) |c|
        try t.expectEqual(c[3], chooseTile(c[0], c[1], c[2], 170));
    // shared memory: Tile8<BM, BN, WM, WN, 4>::SMEM
    for (tile_shapes, [_]u32{ 55296, 36864, 27648, 13824 }) |s, bytes| try t.expectEqual(bytes, s.smem);
}
