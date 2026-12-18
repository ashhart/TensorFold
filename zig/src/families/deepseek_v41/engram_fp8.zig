//! Opt-in FP8 E4M3 + per-row FP32 scale Engram wkv upload quantization and CUDA GEMV/QMMA dispatch.
const std = @import("std");
const cuda = @import("cuda");
const fitShared = cuda.qlinear.block.experts.fitShared;

pub const qmma_mid_smem: u32 = 36864;
pub const qmma_big_smem: u32 = 49152;

pub fn isEngramWkv(w: []const u8) bool {
    return std.mem.endsWith(u8, w, ".engram.wkv");
}

pub fn isEngramWkvPlain(name: []const u8) bool {
    return std.mem.endsWith(u8, name, ".engram.wkv.plain");
}

/// Packed device layout: 256-byte-aligned E4M3 matrix [rows, cols] followed by FP32 per-row scales [rows].
pub fn packedBytes(rows: usize, cols: usize) usize {
    return std.mem.alignForward(usize, rows * cols, 256) + rows * @sizeOf(f32);
}

pub const Functions = struct {
    quant_w: cuda.Function,
    quant_x: cuda.Function,
    decode_r1: cuda.Function,
    decode_r2: cuda.Function,
    decode_r3: cuda.Function,
    decode_r4: cuda.Function,
    decode_r6: cuda.Function,
    decode_r8: cuda.Function,
    decode_r16: cuda.Function,
    qmma_mid: cuda.Function,
    qmma_big: ?cuda.Function = null,

    pub fn resolve(m_rg: cuda.Module, optin: u32) !?Functions {
        const quant_w = m_rg.function("tf_dsv41_engram_quant_f32_fp8") catch return null;
        const quant_x = m_rg.function("tf_dsv41_engram_quant_x_fp8") catch return null;
        const r1 = m_rg.function("tf_dsv41_engram_fp8_decode_r1") catch return null;
        const r2 = m_rg.function("tf_dsv41_engram_fp8_decode_r2") catch return null;
        const r3 = m_rg.function("tf_dsv41_engram_fp8_decode_r3") catch return null;
        const r4 = m_rg.function("tf_dsv41_engram_fp8_decode_r4") catch return null;
        const r6 = m_rg.function("tf_dsv41_engram_fp8_decode_r6") catch return null;
        const r8 = m_rg.function("tf_dsv41_engram_fp8_decode_r8") catch return null;
        const r16 = m_rg.function("tf_dsv41_engram_fp8_decode_r16") catch return null;
        const mid_raw = m_rg.function("tf_dsv41_engram_fp8_qmma_mid") catch return null;
        const mid = if (try fitShared(mid_raw, "tf_dsv41_engram_fp8_qmma_mid", qmma_mid_smem, optin)) mid_raw else return null;
        var big: ?cuda.Function = null;
        if (m_rg.function("tf_dsv41_engram_fp8_qmma_big") catch null) |big_raw| {
            if (try fitShared(big_raw, "tf_dsv41_engram_fp8_qmma_big", qmma_big_smem, optin)) big = big_raw;
        }
        return .{
            .quant_w = quant_w,
            .quant_x = quant_x,
            .decode_r1 = r1,
            .decode_r2 = r2,
            .decode_r3 = r3,
            .decode_r4 = r4,
            .decode_r6 = r6,
            .decode_r8 = r8,
            .decode_r16 = r16,
            .qmma_mid = mid,
            .qmma_big = big,
        };
    }
};

pub const DecodeArgs = extern struct {
    x: u64,
    w_fp8: u64,
    w_scale: u64,
    y: u64,
    r: i32,
    n: i32,
    k: i32,
    _pad: i32 = 0,
    x_rs: i64,
    y_rs: i64,
};

pub const QmmaArgs = extern struct {
    x_fp8: u64,
    x_scale: u64,
    w_fp8: u64,
    w_scale: u64,
    y: u64,
    m: i32,
    n: i32,
    k: i32,
    _pad: i32 = 0,
    y_rs: i64,
};

comptime {
    std.debug.assert(@sizeOf(DecodeArgs) == 64);
    std.debug.assert(@sizeOf(QmmaArgs) == 64);
}

/// R <= 16 streaming FP8 decode or R > 16 dynamic-X FP8 QMMA.16832 GEMM using pre-planned scratch.
pub fn gemm(ef: *const Functions, s: cuda.Stream, x: u64, w_packed: u64, out: u64, scratch: u64, m: usize, n: usize, k: usize, x_rs: usize, y_rs: usize) !void {
    if (m == 0 or n == 0 or k == 0) return;
    if ((k & 31) != 0) return error.Unsupported;
    const w_fp8 = w_packed;
    const w_scale = w_packed + std.mem.alignForward(usize, n * k, 256);
    if (m <= 16) {
        const fun: cuda.Function = switch (m) {
            1 => ef.decode_r1,
            2 => ef.decode_r2,
            3 => ef.decode_r3,
            4 => ef.decode_r4,
            5, 6 => ef.decode_r6,
            7, 8 => ef.decode_r8,
            else => ef.decode_r16,
        };
        const bn_cta: usize = if (m <= 6) 16 else 8;
        const da: DecodeArgs = .{
            .x = x,
            .w_fp8 = w_fp8,
            .w_scale = w_scale,
            .y = out,
            .r = @intCast(m),
            .n = @intCast(n),
            .k = @intCast(k),
            .x_rs = @intCast(x_rs),
            .y_rs = @intCast(y_rs),
        };
        var args: cuda.Args = .{};
        args.add(da);
        try cuda.launch.launch(fun, .{ .grid = .{ .x = @intCast((n + bn_cta - 1) / bn_cta) }, .block = .{ .x = 128 } }, s, &args);
        return;
    }
    if (scratch == 0) return error.Shape;
    const x8_bytes = std.mem.alignForward(usize, m * k, 256);
    const x8_ptr = scratch;
    const xsc_ptr = scratch + x8_bytes;
    var qargs: cuda.Args = .{};
    qargs.add(x);
    qargs.add(@as(i64, @intCast(x_rs)));
    qargs.add(x8_ptr);
    qargs.add(xsc_ptr);
    qargs.add(@as(c_int, @intCast(m)));
    qargs.add(@as(c_int, @intCast(k)));
    try cuda.launch.launch(ef.quant_x, .{ .grid = .{ .x = @intCast(m) }, .block = .{ .x = 256 } }, s, &qargs);

    const use_big = (m > 128 and ef.qmma_big != null);
    const qfn = if (use_big) ef.qmma_big.? else ef.qmma_mid;
    const bm: usize = if (use_big) 128 else 64;
    const smem_b: u32 = if (use_big) qmma_big_smem else qmma_mid_smem;
    const qa: QmmaArgs = .{
        .x_fp8 = x8_ptr,
        .x_scale = xsc_ptr,
        .w_fp8 = w_fp8,
        .w_scale = w_scale,
        .y = out,
        .m = @intCast(m),
        .n = @intCast(n),
        .k = @intCast(k),
        .y_rs = @intCast(y_rs),
    };
    var fargs: cuda.Args = .{};
    fargs.add(qa);
    try cuda.launch.launch(qfn, .{
        .grid = .{ .x = @intCast(((m + bm - 1) / bm) * ((n + 127) / 128)) },
        .block = .{ .x = 256 },
        .shared = smem_b,
    }, s, &fargs);
}

/// Chunked host F32 -> GPU FP8 E4M3 + FP32 scale upload bypassing any installed boot pack arena.
pub fn uploadQuantized(d: *const cuda.Driver, source: *cuda.copy_source.Stage, dirty: *bool, quant_w: cuda.Function, src_f32: []const u8, dst_base: u64, rows: usize, cols: usize, upload_chunk: usize) !void {
    const row_bytes = cols * @sizeOf(f32);
    const max_chunk_rows = @max(@as(usize, 1), upload_chunk / row_bytes);
    var tmp_f32 = try cuda.DeviceBuffer.allocVia(d, @min(rows, max_chunk_rows) * row_bytes, null);
    defer {
        d.synchronize() catch {};
        tmp_f32.free();
    }
    const fp8_base = dst_base;
    const scale_base = fp8_base + std.mem.alignForward(usize, rows * cols, 256);
    var r0: usize = 0;
    while (r0 < rows) {
        const nr = @min(rows - r0, max_chunk_rows);
        const len = nr * row_bytes;
        const copy = try source.take(d, len);
        @memcpy(copy, src_f32[r0 * row_bytes ..][0..len]);
        dirty.* = true;
        try source.copyTo(tmp_f32, 0, .{ .d = d, .handle = null });
        var qargs: cuda.Args = .{};
        qargs.add(tmp_f32.ptr);
        qargs.add(fp8_base + r0 * cols);
        qargs.add(scale_base + r0 * @sizeOf(f32));
        qargs.add(@as(c_int, @intCast(nr)));
        qargs.add(@as(c_int, @intCast(cols)));
        try cuda.launch.launch(quant_w, .{ .grid = .{ .x = @intCast(nr) }, .block = .{ .x = 256 } }, .{ .d = d, .handle = null }, &qargs);
        r0 += nr;
    }
    try d.synchronize();
    dirty.* = false;
}

test "engram_fp8 packedBytes aligns scales to 256 bytes and matches name predicates" {
    try std.testing.expectEqual(@as(usize, 25600 * 6144 + 25600 * 4), packedBytes(25600, 6144));
    try std.testing.expectEqual(@as(usize, 256 + 3 * 4), packedBytes(3, 64));
    try std.testing.expect(isEngramWkv("L1.engram.wkv"));
    try std.testing.expect(isEngramWkv("L14.engram.wkv"));
    try std.testing.expect(!isEngramWkv("L2.attn.wq_a"));
    try std.testing.expect(isEngramWkvPlain("L1.engram.wkv.plain"));
    try std.testing.expect(!isEngramWkvPlain("L1.engram.wkv"));
}

pub fn initWeights(w: *@import("cuda_weights.zig").Weights, kernels: *const @import("kernels.zig").Kernels, rank: u32) !bool {
    const on = kernels.engram_fp8 != null and try @import("sys").environment.read(bool, "TF_DSV41_ENGRAM_WKV_FP8", false);
    w.engram_wkv_fp8 = on;
    w.engram_quant_fn = if (on) kernels.engram_fp8.?.quant_w else null;
    if (on and rank == 0) std.log.info("engram wkv: quantized to FP8 E4M3 on upload (TF_DSV41_ENGRAM_WKV_FP8=1)", .{});
    return on;
}
