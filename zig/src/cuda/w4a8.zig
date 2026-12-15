//! Prompt matmuls with int8 activations on MLX affine 4-bit tiles (w4a8_prefill.cu): the quantizer, then the int8 mma.
const std = @import("std");
const abi = @import("abi.zig");
/// The retained opt-in ck_experts MXFP8 and NVFP4 SwiGLU prompt wrappers, reachable for the contract runner.
pub const ck_mxf8 = @import("ck_mxf8.zig");
const Module = @import("module.zig").Module;
const Function = @import("module.zig").Function;
const Stream = @import("stream.zig").Stream;
const launch_ = @import("launch.zig");
const Affine4 = @import("qlinear.zig").Affine4;

/// tf_w4a8_prefill's four stages: 128 rows of 64 inputs, their scales and sums, 128 columns' words, scales, biases.
pub const smem = 4 * (128 * 64 + 128 * 8 + 128 * 32 + 128 * 4);

pub const Kernels = struct {
    quantize: Function,
    prefill: Function,
    /// The functions of `tile_shapes[1..]`, set by `resolve`; tile 0 is `prefill`.
    tiles: [tile_shapes.len - 1]Function = undefined,
    /// Whether a projection may take a smaller tile than 128 x 128, and the card's SM count for the choice.
    smaller_tiles: bool = false,
    sms: usize = 0,
    /// tf_w4a8_prefill_pred, set only by `resolveZeroSync`; no default path resolves or launches it.
    prefill_pred: ?Function = null,
    /// Whether the zero-sync launches request programmatic dependent launch (off unless a caller sets it).
    pdl: bool = false,

    pub fn resolve(m: Module) !Kernels {
        var k: Kernels = .{ .quantize = try m.function("tf_w4a8_quantize"), .prefill = try m.function("tf_w4a8_prefill") };
        try k.prefill.allowDynamicShared(smem);
        inline for (tile_shapes[1..], 0..) |t, i| {
            k.tiles[i] = try m.function(t.name);
            if (t.smem > 48 * 1024) try k.tiles[i].allowDynamicShared(t.smem);
        }
        return k;
    }

    /// Opt-in: look up the device-predicated prefill; an image without it, or a shared-memory refusal, leaves it null.
    pub fn resolveZeroSync(k: *Kernels, m: Module) void {
        var f: abi.Function = null;
        if (m.d.api.cuModuleGetFunction(&f, m.handle, "tf_w4a8_prefill_pred") != abi.success) return;
        if (m.d.api.cuFuncSetAttribute(f, .max_dynamic_shared_size_bytes, smem) != abi.success) return;
        k.prefill_pred = .{ .d = m.d, .handle = f };
    }

    /// Scratch bytes for `rows` rows of up to `k` inputs: their int8 codes, then their group scales and sums.
    pub fn scratch(rows: usize, k: usize) usize {
        return rows * k + 2 * rows * (k / 64) * 4;
    }

    /// Quantize rows into `codes`, `scales` and `sums`; device `flag` rises on an exceptional group; no host wait.
    pub fn quantizeRowsAsync(kk: Kernels, s: Stream, x: u64, codes: u64, scales: u64, sums: u64, rows: usize, k: usize, ldx: usize, flag: u64) !void {
        const width: c_int = @intCast(k);
        const stride: c_int = @intCast(ldx);
        // the mark starts clear, and the quantizer raises it for an exceptional group
        try s.d.check(s.d.api.cuMemsetD8Async(flag, 0, 4, s.handle), "cuMemsetD8Async");
        var a: launch_.Args = .{};
        inline for (.{ x, codes, scales, sums, width, stride, flag }) |v| a.add(v);
        try launch_.launch(kk.quantize, .{ .grid = .{ .x = @intCast(rows), .y = @intCast((k / 64 + 3) / 4) }, .block = .{ .x = 128 } }, s, &a);
    }

    /// Quantize and read its verdict before any consumer, with the same seven-argument CUDA ABI for every caller.
    pub fn quantizeRows(kk: Kernels, s: Stream, x: u64, codes: u64, scales: u64, sums: u64, rows: usize, k: usize, ldx: usize, flag: u64, exceptional: *u32) !void {
        try kk.quantizeRowsAsync(s, x, codes, scales, sums, rows, k, ldx, flag);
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
        const i = tileFor(kk.smaller_tiles, rows, q.n, q.k, kk.sms);
        try kk.launchTile(s, i, ws, xa, xs, q, out, rows);
    }

    /// The int8 mma of `rows` quantized rows (codes `xq`, scales `xa`, sums `xs`) on tile `i` of `tile_shapes`.
    pub fn launchTile(kk: Kernels, s: Stream, i: usize, xq: u64, xa: u64, xs: u64, q: Affine4, out: u64, rows: usize) !void {
        const t = tile_shapes[i];
        const rows_t = (rows + t.bm - 1) / t.bm;
        const band = (12 << 20) / (t.bm * q.k * 2); // the bf16 prompt GEMM's row bands
        const group = @max(1, @min(rows_t, band));
        var b: launch_.Args = .{};
        inline for (.{ xq, xa, xs, q.w, q.s, q.b, out }) |v| b.add(v);
        inline for (.{ rows, q.n, q.k, q.npad, group }) |v| b.add(@as(c_int, @intCast(v)));
        try launch_.launch(if (i == 0) kk.prefill else kk.tiles[i - 1], .{ .grid = .{ .x = @intCast(rows_t * ((q.n + t.bn - 1) / t.bn)) }, .block = .{ .x = t.threads }, .shared = t.smem }, s, &b);
    }

    /// Zero-sync prompt matmul: quantize, then tf_w4a8_prefill_pred, which runs a flagged chunk as a BF16 prompt tile.
    pub fn promptAsync(kk: Kernels, s: Stream, x: u64, q: Affine4, out: u64, rows: usize, ws: u64, flag: u64) !void {
        return kk.promptPred(s, x, x, q, out, rows, ws, flag);
    }

    /// As `promptAsync`, but a flagged chunk leaves `out` unwritten on device for a caller that recomputes it.
    pub fn promptAsyncSkip(kk: Kernels, s: Stream, x: u64, q: Affine4, out: u64, rows: usize, ws: u64, flag: u64) !void {
        return kk.promptPred(s, x, 0, q, out, rows, ws, flag);
    }

    fn promptPred(kk: Kernels, s: Stream, x: u64, fallback_x: u64, q: Affine4, out: u64, rows: usize, ws: u64, flag: u64) !void {
        const pred = kk.prefill_pred orelse return error.MissingSymbol;
        try zeroSyncShape(rows, q);
        const groups = q.k / 64;
        const xa = ws + rows * q.k;
        const xs = xa + rows * groups * 4;
        try kk.quantizeRowsAsync(s, x, ws, xa, xs, rows, q.k, q.k, flag);
        const rows_t = (rows + 127) / 128;
        const band = (12 << 20) / (128 * q.k * 2); // the bf16 prompt GEMM's row bands, as tile 0
        const group = @max(1, @min(rows_t, band));
        var b: launch_.Args = .{};
        inline for (.{ fallback_x, ws, xa, xs, q.w, q.s, q.b, out }) |v| b.add(v);
        inline for (.{ rows, q.n, q.k, q.npad, group }) |v| b.add(@as(c_int, @intCast(v)));
        b.add(flag);
        try launch_.launch(pred, .{ .grid = .{ .x = @intCast(rows_t * ((q.n + 127) / 128)) }, .block = .{ .x = 256 }, .shared = smem, .pdl = kk.pdl }, s, &b);
    }
};

/// The zero-sync launches' shape gate: whole 64-input groups, columns within the padded width, every count an i32.
pub fn zeroSyncShape(rows: usize, q: Affine4) error{UnexpectedTensor}!void {
    if (rows == 0 or q.k == 0 or q.k % 64 != 0 or q.n == 0 or q.n > q.npad) return error.UnexpectedTensor;
    const max: usize = std.math.maxInt(c_int);
    if (rows > max or q.npad > max or q.k > max) return error.UnexpectedTensor;
    const blocks = std.math.mul(usize, (rows + 127) / 128, (q.n + 127) / 128) catch return error.UnexpectedTensor;
    if (blocks > std.math.maxInt(u32)) return error.UnexpectedTensor;
    _ = std.math.mul(usize, rows, q.k) catch return error.UnexpectedTensor;
}

/// A tile of tf_w4a8_prefill's body: its kernel, the output block it holds, its threads and its dynamic shared bytes.
pub const TileShape = struct { name: [:0]const u8, bm: usize, bn: usize, threads: u32, smem: u32, floor_us: f32, block_group_us: f32 };

/// Tuning constants: floor_us is a block's K loop at K = 5,120, block_group_us an SM's time per group, all SMs busy.
pub const tile_shapes = [_]TileShape{
    .{ .name = "tf_w4a8_prefill", .bm = 128, .bn = 128, .threads = 256, .smem = smem, .floor_us = 70.5, .block_group_us = 0.98 },
    .{ .name = "tf_w4a8_prefill_m64", .bm = 64, .bn = 128, .threads = 256, .smem = 4 * (64 * 64 + 64 * 8 + 128 * 32 + 128 * 4), .floor_us = 40.3, .block_group_us = 0.461 },
    .{ .name = "tf_w4a8_prefill_m32", .bm = 32, .bn = 128, .threads = 256, .smem = 4 * (32 * 64 + 32 * 8 + 128 * 32 + 128 * 4), .floor_us = 28.2, .block_group_us = 0.272 },
    .{ .name = "tf_w4a8_prefill_m16", .bm = 16, .bn = 64, .threads = 128, .smem = 4 * (16 * 64 + 16 * 8 + 64 * 32 + 64 * 4), .floor_us = 15.6, .block_group_us = 0.1025 },
};

/// The SM count the tiles' tuning constants are fitted on; a card of another count keeps the 128 x 128 tile.
pub const tuned_sms = 170;

/// The tile a prompt projection takes: the chooser's with the switch set on a card of `tuned_sms`, else 128 x 128.
pub fn tileFor(on: bool, rows: usize, n: usize, k: usize, sms: usize) usize {
    return if (on and sms == tuned_sms) chooseTile(rows, n, k, sms) else 0;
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
