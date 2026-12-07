//! CUDA TFQ3 host regressions: format identity, lifecycle failures and checkpoint arithmetic.
const std = @import("std");
const cuda = @import("cuda");
const fmt = cuda.tfq3_format;
const t = std.testing;

fn bf16(x: f32) f32 {
    const u: u32 = @bitCast(x);
    return @bitCast((u + 0x7fff + ((u >> 16) & 1)) & 0xffff0000);
}

test "CUDA TFQ3 host: routed SiLU has its BF16 point before multiplication" {
    const sl: f32 = 0.5 / (1 + @exp(@as(f32, -0.5)));
    const want = bf16(bf16(sl) * 1.5);
    try t.expectEqual(@as(f32, 0.46484375), want);
    try t.expect(bf16(sl * 1.5) != want);
    const source = @embedFile("kernels/cuda/tfq3_common.cuh");
    try t.expect(std.mem.indexOf(u8, source, "if (act_mode != 0u) sg =") == null);
    try t.expect(std.mem.indexOf(u8, source, "sg = __bfloat162float(__float2bfloat16(sg));") != null);
}

fn moeShard() ![]u8 {
    const bytes = try t.allocator.alloc(u8, 4 * fmt.section_align);
    @memset(bytes, 0);
    const words = fmt.tensorWords(128, 128, 4);
    const h: fmt.TfpwHeader = .{
        .magic = fmt.magic_tfpw,
        .version = 3,
        .layer_idx = 0,
        .num_experts = 1,
        .num_tensors = 3,
        .hidden_size = 128,
        .moe_inter = 128,
        .reserved0 = 0,
        .raw_fp8_bytes = 0,
        .stream_words = 3 * words,
        .scale_halfs = 3,
        .off_meta = 144,
        .off_scales = fmt.section_align,
        .off_weights = 2 * fmt.section_align,
        .reserved1 = @splat(0),
        .meta_tag = @splat(0),
    };
    @memcpy(bytes[0..144], std.mem.asBytes(&h));
    var m = std.mem.zeroes(fmt.TfpwExpertMeta);
    m.b_bits = 4;
    m.up_word_off = words;
    m.down_word_off = 2 * words;
    m.up_sc_off = 1;
    m.down_sc_off = 2;
    @memcpy(bytes[144..208], std.mem.asBytes(&m));
    return bytes;
}

test "CUDA TFQ3 host: decoder layer identity is checked, MTP is unconstrained" {
    const bytes = try moeShard();
    defer t.allocator.free(bytes);
    _ = try fmt.validateTfpw(bytes, 1, 128, 128, 0);
    try t.expectError(error.Tfq3LayerMismatch, fmt.validateTfpw(bytes, 1, 128, 128, 1));
    _ = try fmt.validateTfpw(bytes, 1, 128, 128, null);
}

fn enumerate(gpa: std.mem.Allocator, dir: []const u8) !void {
    const paths = try fmt.listShards(gpa, t.io, dir, "");
    defer fmt.freePaths(gpa, paths);
    try t.expectEqual(@as(usize, 2), paths.len);
    try t.expectEqualStrings("a.tffpw", std.fs.path.basename(paths[0]));
    try t.expectEqualStrings("b.tffpw", std.fs.path.basename(paths[1]));
}

test "CUDA TFQ3 host: shard enumeration owns every joined path on allocation failure" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(dir);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "b.tffpw", .data = "b" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "a.tffpw", .data = "a" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "ignored.bin", .data = "x" });
    try t.checkAllAllocationFailures(t.allocator, enumerate, .{dir});
}

test "CUDA TFQ3 host: Geometry.read keeps an MLX checkpoint with orphan tables" {
    const config =
        \\{"model_type":"qwen3_5","quantization":{"group_size":64,"bits":4,"mode":"affine"},"tie_word_embeddings":false,
        \\ "text_config":{"model_type":"qwen3_5_text","attention_bias":false,"attn_output_gate":true,"hidden_act":"silu",
        \\ "head_dim":256,"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,
        \\ "hidden_size":5120,"intermediate_size":17408,"num_hidden_layers":4,"vocab_size":248320,"linear_num_key_heads":16,
        \\ "linear_num_value_heads":48,"num_attention_heads":24,"num_key_value_heads":4,"rms_norm_eps":1e-06,
        \\ "max_position_embeddings":262144,"tie_word_embeddings":false,
        \\ "layer_types":["linear_attention","linear_attention","linear_attention","full_attention"],
        \\ "rope_parameters":{"rope_type":"default","rope_theta":10000000,"partial_rotary_factor":0.25}}}
    ;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(dir);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = config });
    const Geometry = @import("qwen35").geometry.Geometry;
    const before = try Geometry.read(t.allocator, t.io, dir);
    var tables: [fmt.tables_file_bytes]u8 = @splat(0);
    std.mem.writeInt(u32, tables[0..4], fmt.magic_tables, .little);
    std.mem.writeInt(u32, tables[4..8], 3, .little);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "pw_v3_tables.bin", .data = &tables });
    const after = try Geometry.read(t.allocator, t.io, dir);
    try t.expect(!after.tfq3);
    try t.expectEqualDeep(before, after);
}

test "CUDA TFQ3 host: output sign periods repeat through narrowed tail views" {
    const base: cuda.tfq3.DenseWeight = .{
        .words = 0,
        .scales = 0,
        .tables = 0,
        .n = 248320,
        .k = 128,
        .bits = 4,
        .sr_split = 8192,
    };
    const tail = try base.sliceRows(247936, 384);
    try t.expectEqual(@as(u32, 8192), tail.sr_split);
    try t.expectEqual(@as(u32, 247936), tail.row_off);
    for ([_]u32{ 2047, 2048, 8191, 8192, 16383, 16384, 247936 }) |row| {
        const period: u32 = 8192;
        const local = row % period;
        if (row >= 2 * period) try t.expect(row - period != local);
    }
    const source = @embedFile("kernels/cuda/tfq3_common.cuh");
    try t.expect(std.mem.indexOf(u8, source, "r0 % sr_split") != null);
}

test "CUDA TFQ3 host: standalone heads keep absolute signs across large row boundaries" {
    const head: cuda.tfq3.DenseWeight = .{ .words = 0, .scales = 0, .tables = 0, .n = 154880, .k = 4096, .bits = 4 };
    try t.expectEqual(@as(u32, 0), head.sr_split);
    for ([_]u32{ 8192, 16384, 154496 }) |row| {
        const view = try head.sliceRows(row, 128);
        try t.expectEqual(row, view.row_off);
        try t.expectEqual(@as(u32, 0), view.sr_split);
    }
    const source = @embedFile("kernels/cuda/tfq3_common.cuh");
    try t.expect(std.mem.indexOf(u8, source, "sr_split != 0u ? (r0 % sr_split) : r0") != null);
}

test "CUDA TFQ3 host: top-5 shared geometry selects 1280 and top-10 keeps 640" {
    const tfq3 = @import("flashnext_tfq3");
    const loader = tfq3.NS(tfq3.flashnext_geom.flashnext);
    const five = try loader.sharedGeometry(1280);
    try t.expectEqual(@as(usize, 1280), five.width);
    try t.expectEqualDeep([3][2]usize{ .{ 1280, 2560 }, .{ 1280, 2560 }, .{ 2560, 1280 } }, five.projections);
    const ten = try loader.sharedGeometry(640);
    try t.expectEqual(@as(usize, 640), ten.width);
    try t.expectEqualDeep([3][2]usize{ .{ 640, 2560 }, .{ 640, 2560 }, .{ 2560, 640 } }, ten.projections);
}

fn bf16Bits(x: f32) u16 {
    return @truncate(@as(u32, @bitCast(bf16(x))) >> 16);
}

/// affine_codes.cuh's deq2_fp32, step for step: fp32 q * s (__fmul_rn), + b (__fadd_rn), then bf16 ties to even.
fn deq2Fp32(q: u32, s: u32, b: u32) u32 {
    const sf: f32 = @bitCast(s << 16);
    const bf: f32 = @bitCast(b << 16);
    const lo_mul = @as(f32, @bitCast(q << 16)) * sf;
    const hi_mul = @as(f32, @bitCast(q & 0xFFFF0000)) * sf;
    return @as(u32, bf16Bits(lo_mul + bf)) | @as(u32, bf16Bits(hi_mul + bf)) << 16;
}

/// The single bf16 rounding of fma.rn.bf16x2 (the arithmetic this path replaced), for sums exact in float64.
fn fmaBf16Once(q: u8, s: u16, b: u16) u16 {
    const sf: f32 = @bitCast(@as(u32, s) << 16);
    const bf: f32 = @bitCast(@as(u32, b) << 16);
    const v = @as(f64, @floatFromInt(q)) * @as(f64, sf) + @as(f64, bf);
    const u: u64 = @bitCast(v);
    const r = (u + ((1 << 44) - 1) + ((u >> 45) & 1)) >> 45 << 45;
    return bf16Bits(@floatCast(@as(f64, @bitCast(r))));
}

/// Main's bytes for codes 0..255 at one scale and bias: dequantRow8 over one row of eight 32-code groups.
fn mainRow(s: u16, b: u16) ![256]u16 {
    var w: [256]u8 = undefined;
    for (&w, 0..) |*c, i| c.* = @intCast(i);
    var sc: [16]u8 = undefined;
    var bi: [16]u8 = undefined;
    for (0..8) |g| {
        std.mem.writeInt(u16, sc[2 * g ..][0..2], s, .little);
        std.mem.writeInt(u16, bi[2 * g ..][0..2], b, .little);
    }
    var out: [256]u16 = undefined;
    try @import("flashnext_tfq3").dequantRow8(&w, &sc, &bi, 256, 0, &out);
    return out;
}

fn checkRow(s: u16, b: u16) !usize {
    const want = try mainRow(s, b);
    var once_differs: usize = 0;
    for (0..256) |i| {
        const lo: u8 = @intCast(i);
        const hi: u8 = @intCast(255 - i);
        const pair = @as(u32, bf16Bits(@floatFromInt(lo))) | @as(u32, bf16Bits(@floatFromInt(hi))) << 16;
        const got = deq2Fp32(pair, @as(u32, s) * 0x10001, @as(u32, b) * 0x10001);
        try t.expectEqual(want[lo], @as(u16, @truncate(got)));
        try t.expectEqual(want[hi], @as(u16, @truncate(got >> 16)));
        if (fmaBf16Once(lo, s, b) != want[lo]) once_differs += 1;
    }
    return once_differs;
}

test "CUDA TFQ3 host: native group-32 weights round as dequantRow8 does, code by code" {
    // The midpoint the single bf16 FMA rounded down: 192 * 1.0078125 - 2^-20 is 193.5 in fp32, a tie to even 194.
    const main_bytes = try mainRow(0x3f81, 0xb580);
    try t.expectEqual(@as(u16, 0x4342), main_bytes[192]);
    try t.expectEqual(@as(u32, 0x4342), deq2Fp32(bf16Bits(192), 0x3f81, 0xb580) & 0xFFFF);
    try t.expectEqual(@as(u16, 0x4341), fmaBf16Once(192, 0x3f81, 0xb580));
    try t.expect(try checkRow(0x3f81, 0xb580) > 0);
    var prng = std.Random.DefaultPrng.init(6319);
    const rng = prng.random();
    var once_differs: usize = 0;
    for (0..2048) |_| {
        // scales 2^-12 to 2, biases +-2^-27 to 8: every float64 sum in fmaBf16Once is exact
        const s: u16 = @as(u16, rng.intRangeAtMost(u8, 115, 127)) << 7 | rng.int(u7);
        const b: u16 = @as(u16, rng.int(u1)) << 15 | @as(u16, rng.intRangeAtMost(u8, 100, 129)) << 7 | rng.int(u7);
        once_differs += try checkRow(s, b);
    }
    try t.expect(once_differs > 0);
    const codes = @embedFile("kernels/cuda/affine_codes.cuh");
    for ([_][]const u8{
        "const float sf = __uint_as_float(s << 16), bf = __uint_as_float(b << 16);",
        "const float lo = __fadd_rn(__fmul_rn(__uint_as_float(q << 16), sf), bf);",
        "const float hi = __fadd_rn(__fmul_rn(__uint_as_float(q & 0xFFFF0000u), sf), bf);",
        "const __nv_bfloat162 h = __floats2bfloat162_rn(lo, hi);",
    }) |line| try t.expect(std.mem.indexOf(u8, codes, line) != null);
    const gemv = @embedFile("kernels/cuda/affine8.cu");
    try t.expect(std.mem.indexOf(u8, gemv, "b0 = deq2_fp32(byte_pair(lw[j * KW + kt], 0), sv[j], bv[j]);") != null);
    try t.expect(std.mem.indexOf(u8, gemv, "b1 = deq2_fp32(byte_pair(lw[j * KW + kt], 16), sv[j], bv[j]);") != null);
    try t.expect(std.mem.indexOf(u8, gemv, "fma2(") == null);
    const prefill = @embedFile("kernels/cuda/affine_prefill.cu");
    try t.expect(std.mem.indexOf(u8, prefill, "if constexpr (GS == 32) {") != null);
    try t.expect(std.mem.indexOf(u8, prefill, "b0 = deq2_fp32(q0, sv[j], bv[j]);") != null);
    try t.expect(std.mem.indexOf(u8, prefill, "b1 = deq2_fp32(q1, sv[j], bv[j]);") != null);
}
