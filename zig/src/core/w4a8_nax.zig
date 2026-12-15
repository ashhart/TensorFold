//! M5 NAX W4A8 (int8 x int4b -> int32) and W8A8 (int8 x int8 -> int32) prefill GEMM kernels.
const std = @import("std");
const mtl = @import("metal");
const ks = @import("kernel_sources");
const bf16_round = @import("bf16_round");
pub const contract = @import("w4a8_contract.zig");

pub const group_size: u32 = 64;
pub const tile_cols: u32 = 32;
pub const w4_codes_bytes: usize = 1024;
pub const w4_block_bytes: usize = 1152;
pub const w8_codes_bytes: usize = 2048;
pub const w8_block_bytes: usize = 2176;

pub const names = [4][:0]const u8{
    "tf_w4a8_quant_x_g64",
    "tf_w4a8_nax_i4_128x32",
    "tf_w4a8_nax_u4_tgxor_128x32",
    "tf_w8a8_nax_i8_128x32",
};

pub const Pipes = [4]mtl.Pipeline;
pub const Built = struct { lib: mtl.Library, pipes: Pipes };

pub const Args = extern struct {
    m: i32,
    n: i32,
    k: i32,
    g: i32,
    sums_stride: i32,
    tile_first: u32,
};

/// Build Metal source for `device`: M5 NAX hardware paths when `device.tensorUnits()`, else M1-M4 fallback.
pub fn source(device: mtl.Device, a: std.mem.Allocator) ![]u8 {
    if (device.tensorUnits() and mtl.objc.osVersion().major >= 26) return a.dupe(u8, ks.core_w4a8_nax);
    return std.fmt.allocPrint(a, "#define TF_SIMD_FRAGS 1\n{s}", .{ks.core_w4a8_nax});
}

/// Compile and build all four pipelines (`quant_x_g64`, `i4_128x32`, `u4_tgxor_128x32`, `i8_128x32`).
pub fn initPipes(device: mtl.Device, a: std.mem.Allocator) !Built {
    const src = try source(device, a);
    defer a.free(src);
    const lib = try mtl.Library.fromSource(device, src, mtl.CompileOptions.mlx());
    errdefer lib.deinit();
    var pipes: Pipes = undefined;
    var built: usize = 0;
    errdefer for (pipes[0..built]) |p| p.deinit();
    for (names, 0..) |name, i| {
        pipes[i] = try mtl.Pipeline.init(device, lib, name, false);
        built += 1;
    }
    return .{ .lib = lib, .pipes = pipes };
}

fn checkedRef(r: anytype, bytes: usize, alignment: usize) !void {
    try contract.span(r.off, r.buf.length(), bytes, alignment);
}
fn disjoint(a: anytype, an: usize, b: anytype, bn: usize) !void {
    if (a.buf.id != b.buf.id) return;
    if (a.off <= b.off) {
        if (b.off - a.off < an) return error.ProjectionAlias;
    } else if (a.off - b.off < bn) return error.ProjectionAlias;
}
fn bind(e: mtl.ComputeEncoder, idx: usize, r: anytype) void {
    e.setBuffer(r.buf, r.off, idx);
}

/// Quantize BF16 activations `x` [m, k] into symmetric int8 `xq` [m, k], scales `xs` and fp32 `sums` [k/64, stride].
pub fn quantX(
    e: mtl.ComputeEncoder,
    p: Pipes,
    x: anytype,
    xq: anytype,
    xs: anytype,
    sums: anytype,
    m: u32,
    k: u32,
    sums_stride: u32,
) !void {
    const layout = try contract.Layout.init(m, 32, k, sums_stride);
    try checkedRef(x, layout.x_bytes, 16);
    try checkedRef(xq, layout.xq_bytes, 16);
    try checkedRef(xs, layout.stats_bytes, 4);
    try checkedRef(sums, layout.stats_bytes, 4);
    try disjoint(x, layout.x_bytes, xq, layout.xq_bytes);
    try disjoint(x, layout.x_bytes, xs, layout.stats_bytes);
    try disjoint(x, layout.x_bytes, sums, layout.stats_bytes);
    try disjoint(xq, layout.xq_bytes, xs, layout.stats_bytes);
    try disjoint(xq, layout.xq_bytes, sums, layout.stats_bytes);
    try disjoint(xs, layout.stats_bytes, sums, layout.stats_bytes);
    const g = layout.groups;
    e.setPipeline(p[0]);
    bind(e, 0, x);
    bind(e, 1, xq);
    bind(e, 2, xs);
    bind(e, 3, sums);
    e.setValue(Args{
        .m = @intCast(m),
        .n = 0,
        .k = @intCast(k),
        .g = @intCast(g),
        .sums_stride = @intCast(sums_stride),
        .tile_first = 0,
    }, 4);
    e.dispatchGroups(mtl.Size.of(g, m, 1), mtl.Size.of(32, 1, 1));
}

/// Direct device signed int8 x int4b -> int32 prefill GEMM (zero barriers; weights packed with signed nibbles).
pub fn denseSignedI4(
    e: mtl.ComputeEncoder,
    p: Pipes,
    xq: anytype,
    w: anytype,
    xs: anytype,
    sums: anytype,
    y: anytype,
    m: u32,
    n: u32,
    k: u32,
    sums_stride: u32,
) !void {
    try dispatchGemm(e, p[1], xq, w, xs, sums, y, m, n, k, sums_stride, 4);
}

/// Zero-repack unsigned uint4b -> signed int4b via 2-group TG XOR 0x88 (zero extra weight RAM).
pub fn denseUnsignedU4TgXor(
    e: mtl.ComputeEncoder,
    p: Pipes,
    xq: anytype,
    w: anytype,
    xs: anytype,
    sums: anytype,
    y: anytype,
    m: u32,
    n: u32,
    k: u32,
    sums_stride: u32,
) !void {
    try dispatchGemm(e, p[2], xq, w, xs, sums, y, m, n, k, sums_stride, 4);
}

/// Direct device signed int8 x int8 -> int32 prefill GEMM (zero barriers; 2176-byte W8A8 blocks).
pub fn denseSignedI8(
    e: mtl.ComputeEncoder,
    p: Pipes,
    xq: anytype,
    w: anytype,
    xs: anytype,
    sums: anytype,
    y: anytype,
    m: u32,
    n: u32,
    k: u32,
    sums_stride: u32,
) !void {
    try dispatchGemm(e, p[3], xq, w, xs, sums, y, m, n, k, sums_stride, 8);
}

fn dispatchGemm(
    e: mtl.ComputeEncoder,
    pipe: mtl.Pipeline,
    xq: anytype,
    w: anytype,
    xs: anytype,
    sums: anytype,
    y: anytype,
    m: u32,
    n: u32,
    k: u32,
    sums_stride: u32,
    bits: u8,
) !void {
    const layout = try contract.Layout.init(m, n, k, sums_stride);
    const weight_bytes = if (bits == 4) layout.w4_bytes else layout.w8_bytes;
    try checkedRef(xq, layout.xq_bytes, 16);
    try checkedRef(w, weight_bytes, 16);
    try checkedRef(xs, layout.stats_bytes, 4);
    try checkedRef(sums, layout.stats_bytes, 4);
    try checkedRef(y, layout.y_bytes, 2);
    try disjoint(y, layout.y_bytes, xq, layout.xq_bytes);
    try disjoint(y, layout.y_bytes, w, weight_bytes);
    try disjoint(y, layout.y_bytes, xs, layout.stats_bytes);
    try disjoint(y, layout.y_bytes, sums, layout.stats_bytes);
    const g = layout.groups;
    const n_tiles = layout.col_tiles;
    const m_tiles = layout.row_tiles;
    e.setPipeline(pipe);
    bind(e, 0, xq);
    bind(e, 1, w);
    bind(e, 2, xs);
    bind(e, 3, sums);
    bind(e, 4, y);
    e.setValue(Args{
        .m = @intCast(m),
        .n = @intCast(n),
        .k = @intCast(k),
        .g = @intCast(g),
        .sums_stride = @intCast(sums_stride),
        .tile_first = 0,
    }, 5);
    e.dispatchGroups(mtl.Size.of(m_tiles, n_tiles, 1), mtl.Size.of(128, 1, 1));
}

/// Pack row-major 4-bit MLX affine weights into 1152-byte tiles (signed_xor flips bit 3 and shifts bias + 8*scale).
pub fn packQ4Tiles(
    dst: []u8,
    codes: []const u8,
    scales: []const u16,
    biases: []const u16,
    n: usize,
    k: usize,
    signed_xor: bool,
) !void {
    const shape = try contract.packShape(n, k, 1152);
    if (dst.len < shape.bytes or codes.len != shape.codes or scales.len != shape.metadata or biases.len != shape.metadata) return error.ProjectionSpan;
    if (contract.overlap(dst[0..shape.bytes], std.mem.sliceAsBytes(codes)) or
        contract.overlap(dst[0..shape.bytes], std.mem.sliceAsBytes(scales)) or
        contract.overlap(dst[0..shape.bytes], std.mem.sliceAsBytes(biases))) return error.ProjectionAlias;
    for (scales, biases) |sc, bi| {
        const scale = bf16ToF32(sc);
        const bias = bf16ToF32(bi);
        if (!std.math.isFinite(scale) or !std.math.isFinite(bias)) return error.NonfiniteProjectionWeight;
        if (signed_xor) {
            const shifted = @mulAdd(f32, 8, scale, bias);
            if (!std.math.isFinite(shifted) or bf16ToF32(bf16_round.bits(shifted)) != shifted) return error.InexactSignedBias;
        }
    }
    const g_cnt = k / group_size;
    const n_tiles = n / tile_cols;
    for (0..n_tiles) |t| {
        for (0..g_cnt) |g| {
            const blk = dst[(t * g_cnt + g) * w4_block_bytes ..][0..w4_block_bytes];
            for (0..tile_cols) |c| {
                const row = t * tile_cols + c;
                const src_c = codes[row * (k / 2) + g * 32 ..][0..32];
                const dst_c = blk[c * 32 ..][0..32];
                for (0..32) |b| dst_c[b] = if (signed_xor) (src_c[b] ^ 0x88) else src_c[b];
                const sc_bits = scales[row * g_cnt + g];
                const bi_bits = biases[row * g_cnt + g];
                const bi_out: u16 = if (signed_xor) blk_b: {
                    const sc = bf16ToF32(sc_bits);
                    const bi = bf16ToF32(bi_bits);
                    break :blk_b bf16_round.bits(@mulAdd(f32, 8, sc, bi));
                } else bi_bits;
                const word: u32 = @as(u32, sc_bits) | (@as(u32, bi_out) << 16);
                std.mem.writeInt(u32, blk[w4_codes_bytes + c * 4 ..][0..4], word, .little);
            }
        }
    }
}

/// Pack row-major signed 8-bit weights (codes [n, k] i8, scales/biases [n, k/64] bf16) into 2176-byte tiles.
pub fn packI8Tiles(
    dst: []u8,
    codes: []const i8,
    scales: []const u16,
    biases: []const u16,
    n: usize,
    k: usize,
) !void {
    const shape = try contract.packShape(n, k, 2176);
    if (dst.len < shape.bytes or codes.len != shape.codes or scales.len != shape.metadata or biases.len != shape.metadata) return error.ProjectionSpan;
    if (contract.overlap(dst[0..shape.bytes], std.mem.sliceAsBytes(codes)) or
        contract.overlap(dst[0..shape.bytes], std.mem.sliceAsBytes(scales)) or
        contract.overlap(dst[0..shape.bytes], std.mem.sliceAsBytes(biases))) return error.ProjectionAlias;
    for (scales, biases) |sc, bi| {
        const scale = bf16ToF32(sc);
        const bias = bf16ToF32(bi);
        if (!std.math.isFinite(scale) or !std.math.isFinite(bias)) return error.NonfiniteProjectionWeight;
    }
    const g_cnt = k / group_size;
    const n_tiles = n / tile_cols;
    for (0..n_tiles) |t| {
        for (0..g_cnt) |g| {
            const blk = dst[(t * g_cnt + g) * w8_block_bytes ..][0..w8_block_bytes];
            for (0..tile_cols) |c| {
                const row = t * tile_cols + c;
                const src_c = codes[row * k + g * group_size ..][0..group_size];
                const dst_c = blk[c * group_size ..][0..group_size];
                for (0..group_size) |j| dst_c[j] = @bitCast(src_c[j]);
                const sc_bits = scales[row * g_cnt + g];
                const bi_bits = biases[row * g_cnt + g];
                const word: u32 = @as(u32, sc_bits) | (@as(u32, bi_bits) << 16);
                std.mem.writeInt(u32, blk[w8_codes_bytes + c * 4 ..][0..4], word, .little);
            }
        }
    }
}

fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

const BufView = struct { buf: mtl.Buffer, off: usize = 0 };

test "W4A8 host: packQ4Tiles signed_xor identity matches unsigned affine algebra" {
    const a = std.testing.allocator;
    const n: usize = 32;
    const k: usize = 64;
    var codes: [n * (k / 2)]u8 = undefined;
    var scales: [n]u16 = undefined;
    var biases: [n]u16 = undefined;
    var prng = std.Random.DefaultPrng.init(19);
    for (&codes) |*b| b.* = prng.random().int(u8);
    for (0..n) |r| {
        scales[r] = bf16_round.bits(0.0625 * @as(f32, @floatFromInt(1 + r % 7)));
        biases[r] = bf16_round.bits(-0.5 * @as(f32, @floatFromInt(1 + r % 5)));
    }
    const u4_blk = try a.alloc(u8, w4_block_bytes);
    defer a.free(u4_blk);
    const s4_blk = try a.alloc(u8, w4_block_bytes);
    defer a.free(s4_blk);
    try packQ4Tiles(u4_blk, &codes, &scales, &biases, n, k, false);
    try packQ4Tiles(s4_blk, &codes, &scales, &biases, n, k, true);

    for (0..n) |c| {
        const uw = std.mem.readInt(u32, u4_blk[w4_codes_bytes + c * 4 ..][0..4], .little);
        const sw = std.mem.readInt(u32, s4_blk[w4_codes_bytes + c * 4 ..][0..4], .little);
        const usc = bf16ToF32(@truncate(uw));
        const ubi = bf16ToF32(@truncate(uw >> 16));
        const ssc = bf16ToF32(@truncate(sw));
        const sbi = bf16ToF32(@truncate(sw >> 16));
        try std.testing.expectEqual(usc, ssc);
        for (0..k) |j| {
            const ub = u4_blk[c * 32 + j / 2];
            const sb = s4_blk[c * 32 + j / 2];
            const qu: i32 = if ((j & 1) == 0) @intCast(ub & 0xF) else @intCast(ub >> 4);
            const qraw: i32 = if ((j & 1) == 0) @intCast(sb & 0xF) else @intCast(sb >> 4);
            const qs: i32 = if (qraw >= 8) qraw - 16 else qraw;
            try std.testing.expectEqual(qu - 8, qs);
            const w_u = usc * @as(f32, @floatFromInt(qu)) + ubi;
            const w_s = ssc * @as(f32, @floatFromInt(qs)) + sbi;
            try std.testing.expectEqual(w_u, w_s);
        }
    }
}

test "live Metal NAX W4A8 signed, TG-XOR unsigned, and W8A8 match FP64 reference" {
    if (comptime !@hasDecl(mtl.Device, "init")) return error.SkipZigTest;
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const queue = try device.queue();
    defer queue.deinit();
    const a = std.testing.allocator;

    const built = try initPipes(device, a);
    defer {
        for (built.pipes) |p| p.deinit();
        built.lib.deinit();
    }

    const m: u32 = 136; // non-multiple of 128 to exercise tail bounds
    const n: u32 = 128;
    const k: u32 = 256;
    const g_cnt: u32 = k / group_size;
    const sums_stride: u32 = ((m + 15) / 16) * 16;

    const b_x = try device.buffer(@as(usize, m) * k * 2, mtl.ResourceOptions.shared);
    defer b_x.deinit();
    const b_xq = try device.buffer(@as(usize, m) * k, mtl.ResourceOptions.shared);
    defer b_xq.deinit();
    const b_xs = try device.buffer(@as(usize, g_cnt) * sums_stride * 4, mtl.ResourceOptions.shared);
    defer b_xs.deinit();
    const b_sums = try device.buffer(@as(usize, g_cnt) * sums_stride * 4, mtl.ResourceOptions.shared);
    defer b_sums.deinit();
    const b_ws4 = try device.buffer(@as(usize, n / tile_cols) * g_cnt * w4_block_bytes, mtl.ResourceOptions.shared);
    defer b_ws4.deinit();
    const b_wu4 = try device.buffer(@as(usize, n / tile_cols) * g_cnt * w4_block_bytes, mtl.ResourceOptions.shared);
    defer b_wu4.deinit();
    const b_wi8 = try device.buffer(@as(usize, n / tile_cols) * g_cnt * w8_block_bytes, mtl.ResourceOptions.shared);
    defer b_wi8.deinit();
    const b_ys4 = try device.buffer(@as(usize, m) * n * 2, mtl.ResourceOptions.shared);
    defer b_ys4.deinit();
    const b_yu4 = try device.buffer(@as(usize, m) * n * 2, mtl.ResourceOptions.shared);
    defer b_yu4.deinit();
    const b_yi8 = try device.buffer(@as(usize, m) * n * 2, mtl.ResourceOptions.shared);
    defer b_yi8.deinit();

    var prng = std.Random.DefaultPrng.init(20261126);
    const rng = prng.random();
    const x_s = b_x.slice(u16, @as(usize, m) * k);
    for (x_s) |*v| v.* = bf16_round.bits((rng.float(f32) * 2.0 - 1.0) * 0.8);

    const raw_q4 = try a.alloc(u8, @as(usize, n) * (k / 2));
    defer a.free(raw_q4);
    for (raw_q4) |*b| b.* = rng.int(u8);
    const raw_i8 = try a.alloc(i8, @as(usize, n) * k);
    defer a.free(raw_i8);
    for (raw_i8) |*v| v.* = @intCast(rng.intRangeAtMost(i16, -127, 127));
    const raw_sc = try a.alloc(u16, @as(usize, n) * g_cnt);
    defer a.free(raw_sc);
    const raw_bi = try a.alloc(u16, @as(usize, n) * g_cnt);
    defer a.free(raw_bi);
    for (0..@as(usize, n) * g_cnt) |i| {
        raw_sc[i] = bf16_round.bits(0.03125);
        raw_bi[i] = bf16_round.bits(-0.25);
    }

    const u4_bytes = b_wu4.slice(u8, @as(usize, n / tile_cols) * g_cnt * w4_block_bytes);
    const s4_bytes = b_ws4.slice(u8, @as(usize, n / tile_cols) * g_cnt * w4_block_bytes);
    const i8_bytes = b_wi8.slice(u8, @as(usize, n / tile_cols) * g_cnt * w8_block_bytes);
    try packQ4Tiles(u4_bytes, raw_q4, raw_sc, raw_bi, n, k, false);
    try packQ4Tiles(s4_bytes, raw_q4, raw_sc, raw_bi, n, k, true);
    try packI8Tiles(i8_bytes, raw_i8, raw_sc, raw_bi, n, k);

    const cb = queue.commandBuffer();
    const enc = cb.compute(.serial);
    try quantX(enc, built.pipes, BufView{ .buf = b_x }, BufView{ .buf = b_xq }, BufView{ .buf = b_xs }, BufView{ .buf = b_sums }, m, k, sums_stride);
    try denseSignedI4(enc, built.pipes, BufView{ .buf = b_xq }, BufView{ .buf = b_ws4 }, BufView{ .buf = b_xs }, BufView{ .buf = b_sums }, BufView{ .buf = b_ys4 }, m, n, k, sums_stride);
    try denseUnsignedU4TgXor(enc, built.pipes, BufView{ .buf = b_xq }, BufView{ .buf = b_wu4 }, BufView{ .buf = b_xs }, BufView{ .buf = b_sums }, BufView{ .buf = b_yu4 }, m, n, k, sums_stride);
    try denseSignedI8(enc, built.pipes, BufView{ .buf = b_xq }, BufView{ .buf = b_wi8 }, BufView{ .buf = b_xs }, BufView{ .buf = b_sums }, BufView{ .buf = b_yi8 }, m, n, k, sums_stride);
    enc.end();
    cb.commit();
    cb.wait();
    try std.testing.expect(cb.failure() == null);

    const ys4 = b_ys4.slice(u16, @as(usize, m) * n);
    const yu4 = b_yu4.slice(u16, @as(usize, m) * n);
    const yi8 = b_yi8.slice(u16, @as(usize, m) * n);

    var s4_num: f64 = 0;
    var u4_num: f64 = 0;
    var q4_den: f64 = 0;
    var i8_num: f64 = 0;
    var i8_den: f64 = 0;
    var s4_u4_max: f64 = 0;

    for (0..m) |row| {
        for (0..n) |col| {
            var ref_q4: f64 = 0;
            var ref_i8: f64 = 0;
            for (0..g_cnt) |g| {
                const sc: f64 = bf16ToF32(raw_sc[col * g_cnt + g]);
                const bi: f64 = bf16ToF32(raw_bi[col * g_cnt + g]);
                for (0..group_size) |j| {
                    const xv: f64 = bf16ToF32(x_s[row * k + g * group_size + j]);
                    const byte = raw_q4[col * (k / 2) + g * 32 + j / 2];
                    const qu: f64 = @floatFromInt(if ((j & 1) == 0) (byte & 0xF) else (byte >> 4));
                    ref_q4 += xv * (sc * qu + bi);
                    const qi8: f64 = @floatFromInt(raw_i8[col * k + g * group_size + j]);
                    ref_i8 += xv * (sc * qi8 + bi);
                }
            }
            const gs4: f64 = bf16ToF32(ys4[row * n + col]);
            const gu4: f64 = bf16ToF32(yu4[row * n + col]);
            const gi8: f64 = bf16ToF32(yi8[row * n + col]);
            s4_num += (gs4 - ref_q4) * (gs4 - ref_q4);
            u4_num += (gu4 - ref_q4) * (gu4 - ref_q4);
            q4_den += ref_q4 * ref_q4;
            i8_num += (gi8 - ref_i8) * (gi8 - ref_i8);
            i8_den += ref_i8 * ref_i8;
            s4_u4_max = @max(s4_u4_max, @abs(gs4 - gu4));
        }
    }
    const rel_s4 = @sqrt(s4_num / q4_den);
    const rel_u4 = @sqrt(u4_num / q4_den);
    const rel_i8 = @sqrt(i8_num / i8_den);
    try std.testing.expect(rel_s4 < 0.008);
    try std.testing.expect(rel_u4 < 0.008);
    try std.testing.expect(rel_i8 < 0.008);
    try std.testing.expect(s4_u4_max < 0.08);
}

test {
    _ = @import("w4a8_nax_test.zig");
}
