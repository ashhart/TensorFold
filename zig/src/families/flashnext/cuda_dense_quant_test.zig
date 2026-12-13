//! Host tests for load-time MXFP8/NVFP4 dense quantization and sm_12x wave-balanced split-K.
const std = @import("std");
const testing = std.testing;
const core = @import("core");
const cuda = @import("cuda");
const dq = @import("cuda_dense_quant.zig");
const dh = @import("cuda_dflash_head.zig");
const mtp = @import("cuda_mtp_mxfp8.zig");
const projection = @import("cuda_projection.zig");
const qmmf = cuda.qmmf;

fn bf16Bytes(gpa: std.mem.Allocator, vals: []const f32) ![]u8 {
    const out = try gpa.alloc(u8, vals.len * 2);
    for (vals, 0..) |v, i| std.mem.writeInt(u16, out[i * 2 ..][0..2], core.quant.convert.bf16(v), .little);
    return out;
}

fn bf16Value(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

/// Gaussian-ish weights (sum of uniforms) of the given spread, with a few outliers like a trained projection has.
fn weights(gpa: std.mem.Allocator, seed: u64, count: usize, spread: f32) ![]f32 {
    const w = try gpa.alloc(f32, count);
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    for (w, 0..) |*x, i| {
        var s: f32 = 0;
        for (0..4) |_| s += rng.float(f32) - 0.5;
        x.* = s * spread * 1.7;
        if (i % 997 == 0) x.* *= 12.0;
    }
    return w;
}

fn cosine(a: []const f32, b: []const u16) f64 {
    var dot: f64 = 0;
    var na: f64 = 0;
    var nb: f64 = 0;
    for (a, b) |x, y| {
        const bf = core.quant.convert.bf16(x);
        const xf: f64 = bf16Value(bf);
        const yf: f64 = bf16Value(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    return dot / (@sqrt(na) * @sqrt(nb));
}

/// RMS error over RMS value of rows [r0, r1) of an [n, k] pair.
fn relRms(want: []const f32, got: []const u16, r0: usize, r1: usize, k: usize) f64 {
    var err: f64 = 0;
    var mag: f64 = 0;
    for (r0 * k..r1 * k) |i| {
        const x: f64 = bf16Value(core.quant.convert.bf16(want[i]));
        const d = x - bf16Value(got[i]);
        err += d * d;
        mag += x * x;
    }
    return @sqrt(err / mag);
}

test "dense quant: TF_FLASHNEXT_DENSE_QUANT words, blank and unset are off, anything else is refused" {
    try testing.expectEqual(dq.Mode.off, try dq.parseMode(null));
    for ([_][]const u8{ "", " ", "\t\n", "off" }) |raw| try testing.expectEqual(dq.Mode.off, try dq.parseMode(raw));
    try testing.expectEqual(dq.Mode.mxfp8, try dq.parseMode("mxfp8"));
    try testing.expectEqual(dq.Mode.nvfp4, try dq.parseMode("nvfp4"));
    try testing.expectEqual(dq.Mode.mxfp8_attn_nvfp4_ffn, try dq.parseMode("mxfp8_attn_nvfp4_ffn"));
    for ([_][]const u8{ " nvfp4\n", "mxfp8 ", "MXFP8", "fp8", "1", "bf16", "mxfp8 nvfp4", "nvfp4_ffn" }) |raw| try testing.expectError(error.InvalidEnvironment, dq.parseMode(raw));
}

test "dense quant: only the target's GDN, attention and shared expert linears are in scope" {
    const r = "language_model.model.layers.";
    try testing.expectEqual(dq.Class.gdn, dq.classify(r ++ "0.linear_attn").?);
    try testing.expectEqual(dq.Class.gdn, dq.classify(r ++ "17.linear_attn.out_proj").?);
    try testing.expectEqual(dq.Class.qsa, dq.classify(r ++ "3.self_attn").?);
    try testing.expectEqual(dq.Class.qsa, dq.classify(r ++ "39.self_attn.o_proj").?);
    for ([_][]const u8{ "gate_proj", "up_proj", "down_proj" }) |name| {
        var buf: [96]u8 = undefined;
        try testing.expectEqual(dq.Class.shared_expert, dq.classify(try std.fmt.bufPrint(&buf, "{s}5.mlp.shared_expert.{s}", .{ r, name })).?);
    }
    for ([_][]const u8{
        "language_model.lm_head", // the head stays as stored (lazy head, exact verify)
        r ++ "5.mlp.gate", // routers
        r ++ "5.input_layernorm",
        r ++ "5.attn_hyper_connection",
        r ++ "5.mlp_hyper_connection",
        r ++ "5.mlp.experts",
        r ++ "5.ple.key_proj",
        r ++ ".linear_attn",
        r ++ "x.linear_attn",
        r ++ "5.linear_attn.conv1d",
        r ++ "5.self_attn.q_norm",
        "language_model.mtp.layers.0.self_attn.o_proj", // the drafter has its own window
        "language_model.mtp.layers.0.mlp.shared_expert.gate_proj",
        "layers.5.linear_attn",
    }) |prefix| try testing.expectEqual(@as(?dq.Class, null), dq.classify(prefix));
}

test "dense quant: off decides nothing, tiny projections stay BF16, the split mode picks a format a class" {
    const p = "language_model.model.layers.2.linear_attn";
    try testing.expectEqual(@as(?dq.Format, null), dq.decide(.off, p, 8192, 2048));
    try testing.expectEqual(@as(?dq.Format, .mxfp8), dq.decide(.mxfp8, p, 8192, 2048));
    try testing.expectEqual(@as(?dq.Format, .nvfp4), dq.decide(.nvfp4, p, 8192, 2048));
    // n < 64 and k % 64 != 0 stay as stored
    try testing.expectEqual(@as(?dq.Format, null), dq.decide(.mxfp8, p, 32, 2048));
    try testing.expectEqual(@as(?dq.Format, null), dq.decide(.nvfp4, p, 8192, 2080));
    try testing.expectEqual(@as(?dq.Format, .mxfp8), dq.decide(.mxfp8, p, 64, 64));
    const shared = "language_model.model.layers.2.mlp.shared_expert.up_proj";
    try testing.expectEqual(@as(?dq.Format, .mxfp8), dq.decide(.mxfp8_attn_nvfp4_ffn, p, 8192, 2048));
    try testing.expectEqual(@as(?dq.Format, .mxfp8), dq.decide(.mxfp8_attn_nvfp4_ffn, "language_model.model.layers.3.self_attn.o_proj", 2048, 4096));
    try testing.expectEqual(@as(?dq.Format, .nvfp4), dq.decide(.mxfp8_attn_nvfp4_ffn, shared, 512, 2048));
    // under off the loader gets null before it touches a tensor or the device: the BF16 bits are repacked as stored
    if ((try dq.modeEnv()) == .off) {
        var bits: [128]u8 = undefined;
        for (&bits, 0..) |*b, i| b.* = if (i % 2 == 0) 0x80 else 0x3f;
        const t: core.safetensors.Tensor = .{ .dtype = .bf16, .rank = 2, .shape = .{ 1, 64, 1, 1, 1 }, .bytes = &bits };
        try testing.expectEqual(@as(?projection.Projection, null), try dq.recode(testing.allocator, @ptrFromInt(0x1000), p, t));
    }
}

test "dense quant: threaded MXFP8 is byte-identical to the scalar golden and to the MTP encoder, whatever the worker count" {
    const gpa = testing.allocator;
    const n: usize = 300;
    const k: usize = 384;
    const w = try weights(gpa, 0x4D1_0008, n * k, 0.02);
    defer gpa.free(w);
    const raw = try bf16Bytes(gpa, w);
    defer gpa.free(raw);
    var golden = try dh.encodeMxfp8(gpa, raw, n, k);
    defer golden.deinit(gpa);
    const codes = try gpa.alloc(u8, n * k);
    defer gpa.free(codes);
    const scales = try gpa.alloc(u8, n * k / 32);
    defer gpa.free(scales);
    mtp.encode(raw, n, k, codes, scales);
    try testing.expectEqualSlices(u8, codes, golden.codes);
    try testing.expectEqualSlices(u8, scales, golden.scales);
    for ([_]usize{ 1, 2, 3, 7, 8, 64 }) |workers| {
        var got = try dq.encodeMxfp8(gpa, raw, n, k, workers);
        defer got.deinit(gpa);
        try testing.expectEqualSlices(u8, golden.codes, got.codes);
        try testing.expectEqualSlices(u8, golden.scales, got.scales);
    }
}

test "dense quant: threaded NVFP4 is byte-identical to the scalar golden, whatever the worker count" {
    const gpa = testing.allocator;
    const n: usize = 301;
    const k: usize = 320;
    const w = try weights(gpa, 0x4D1_0004, n * k, 0.03);
    defer gpa.free(w);
    const raw = try bf16Bytes(gpa, w);
    defer gpa.free(raw);
    var golden = try dh.encodeNvfp4(gpa, raw, n, k);
    defer golden.deinit(gpa);
    for ([_]usize{ 1, 2, 3, 5, 8, 100 }) |workers| {
        var got = try dq.encodeNvfp4(gpa, raw, n, k, workers);
        defer got.deinit(gpa);
        try testing.expectEqual(golden.global_scale, got.global_scale);
        try testing.expectEqualSlices(u8, golden.codes, got.codes);
        try testing.expectEqualSlices(u8, golden.scales, got.scales);
    }
    try testing.expectError(error.UnexpectedTensor, dq.encodeNvfp4(gpa, raw, n, 100, 2));
    try testing.expectError(error.UnexpectedTensor, dq.encodeMxfp8(gpa, raw[2..], n, k, 2));
}

test "dense quant: round-trip cosine is above 0.999 for MXFP8 and above 0.992 for NVFP4" {
    const gpa = testing.allocator;
    const n: usize = 256;
    const k: usize = 2048;
    const w = try weights(gpa, 0x4D1_C051, n * k, 0.02);
    defer gpa.free(w);
    const raw = try bf16Bytes(gpa, w);
    defer gpa.free(raw);
    var m = try dq.encodeMxfp8(gpa, raw, n, k, 4);
    defer m.deinit(gpa);
    const back_m = try projection.dequantMicroBf16(gpa, m.codes, m.scales, n, k, null);
    defer gpa.free(back_m);
    const cos_m = cosine(w, back_m);
    var f = try dq.encodeNvfp4(gpa, raw, n, k, 4);
    defer f.deinit(gpa);
    const back_f = try projection.dequantNvfp4Bf16(gpa, f.codes, f.scales, f.global_scale, n, k, null);
    defer gpa.free(back_f);
    const cos_f = cosine(w, back_f);
    try testing.expect(cos_m > 0.999);
    try testing.expect(cos_f > 0.992);
    try testing.expect(cos_m > cos_f);
}

test "dense quant: one NVFP4 tensor scale across stitched parts of very different size stays close to a scale a part" {
    const gpa = testing.allocator;
    const k: usize = 512;
    const rows = [_]usize{ 192, 64, 64 }; // like qkv, b, a stitched into one projection
    const spreads = [_]f32{ 0.04, 0.0005, 0.4 }; // 800x between the smallest and the largest part
    var n: usize = 0;
    for (rows) |r| n += r;
    const all = try gpa.alloc(f32, n * k);
    defer gpa.free(all);
    var at: usize = 0;
    for (rows, spreads, 0..) |r, s, i| {
        const part = try weights(gpa, 0x4D1_5000 + i, r * k, s);
        defer gpa.free(part);
        @memcpy(all[at * k ..][0 .. r * k], part);
        at += r;
    }
    const raw = try bf16Bytes(gpa, all);
    defer gpa.free(raw);
    var joined = try dq.encodeNvfp4(gpa, raw, n, k, 3);
    defer joined.deinit(gpa);
    const back = try projection.dequantNvfp4Bf16(gpa, joined.codes, joined.scales, joined.global_scale, n, k, null);
    defer gpa.free(back);
    var worst_stitched: f64 = 0;
    var worst_alone: f64 = 0;
    at = 0;
    for (rows) |r| {
        var own = try dq.encodeNvfp4(gpa, raw[at * k * 2 ..][0 .. r * k * 2], r, k, 2);
        defer own.deinit(gpa);
        const own_back = try projection.dequantNvfp4Bf16(gpa, own.codes, own.scales, own.global_scale, r, k, null);
        defer gpa.free(own_back);
        const e_joined = relRms(all, back, at, at + r, k);
        const e_own = relRms(all[at * k ..][0 .. r * k], own_back, 0, r, k);
        worst_stitched = @max(worst_stitched, e_joined);
        worst_alone = @max(worst_alone, e_own);
        at += r;
    }
    try testing.expect(worst_stitched < 0.2);
    try testing.expect(worst_stitched < worst_alone * 1.25 + 0.01);
}

test "dense quant: resident bytes drop 1.94x for MXFP8 and 3.55x for NVFP4, and match the packed planes" {
    const gpa = testing.allocator;
    const n: usize = 256;
    const k: usize = 512;
    const raw = try gpa.alloc(u8, n * k * 2);
    defer gpa.free(raw);
    @memset(raw, 0);
    var m = try dq.encodeMxfp8(gpa, raw, n, k, 2);
    defer m.deinit(gpa);
    var f = try dq.encodeNvfp4(gpa, raw, n, k, 2);
    defer f.deinit(gpa);
    try testing.expectEqual(dq.residentBytes(.mxfp8, n, k), m.codes.len + m.scales.len);
    try testing.expectEqual(dq.residentBytes(.nvfp4, n, k), f.codes.len + f.scales.len);
    try testing.expectEqual(dq.bf16Bytes(n, k), n * k * 2);
    const bf = @as(f64, @floatFromInt(dq.bf16Bytes(8192, 2048)));
    try testing.expect(bf / @as(f64, @floatFromInt(dq.residentBytes(.mxfp8, 8192, 2048))) > 1.93);
    try testing.expect(bf / @as(f64, @floatFromInt(dq.residentBytes(.nvfp4, 8192, 2048))) > 3.55);
    // rows pad to 64: a 100-row projection holds 128 rows, as the lane packs it
    try testing.expectEqual(@as(usize, 128 * 128 * 2), dq.bf16Bytes(100, 128));
    // 10 GDN (shown) + 10 QSA + 40 shared experts ~ 2.8 GiB BF16 frees well over 1.8 GiB as NVFP4
    const dense: f64 = 2013.0 + 572.0 + 252.0;
    try testing.expect(dense - dense / 3.55 > 1800.0);
}

test "dense quant: reset clears the counts and the once-only line" {
    dq.reset();
    try testing.expectEqual(@as(u64, 0), dq.tally().tensors);
    dq.logOnce(); // off or nothing matched: silent, and does not claim the flag
}

test "dense quant: denseFor hands the target's linears to the encoder and the load logs once" {
    const projection_src = @embedFile("cuda_projection.zig");
    try testing.expectEqual(@as(usize, 1), std.mem.count(u8, projection_src, "@import(\"cuda_dense_quant.zig\").recode(gpa, driver, prefix, t)"));
    // only outside the drafter's window: its own mxfp8 window keeps priority
    try testing.expect(std.mem.indexOf(u8, projection_src, "if (recode == .checkpoint) if (try @import(\"cuda_dense_quant.zig\")") != null);
    try testing.expectEqual(@as(usize, 1), std.mem.count(u8, @embedFile("cuda_prompt.zig"), "@import(\"cuda_dense_quant.zig\").logOnce();"));
    // every projection load goes through the wave pin, and cut (tensor-parallel) loads keep their rank-shared pins
    const load_src = @embedFile("cuda_projection_load.zig");
    try testing.expectEqual(@as(usize, 2), std.mem.count(u8, load_src, "return waved(d, p);"));
}

test "wave split-K: valid slices follow pinned()" {
    try testing.expect(qmmf.validSlices(2048, 1));
    try testing.expect(qmmf.validSlices(2048, 2));
    try testing.expect(qmmf.validSlices(2048, 4)); // 32 groups: 8 a slice
    try testing.expect(!qmmf.validSlices(2048, 8)); // 4 a slice
    try testing.expect(qmmf.validSlices(4096, 8));
    try testing.expect(!qmmf.validSlices(4096, 3));
    try testing.expect(!qmmf.validSlices(4096, 16));
    try testing.expect(!qmmf.validSlices(4096, 0));
    try testing.expect(!qmmf.validSlices(2080, 2)); // 32.5 groups
    for ([_]u32{ 1, 2, 4, 8 }) |sk| {
        const w: qmmf.Weight = .{ .mode = .bf16, .codes = 0, .scales = 0, .n = 64, .k = 4096, .npad = 128 };
        try testing.expectEqual(qmmf.validSlices(4096, sk), if (qmmf.pinned(w, sk)) |_| true else |_| false);
    }
}

test "wave split-K: 5090 shapes fill whole waves, never regress the model and never depend on rows" {
    const w: qmmf.Wave = .{ .sms = 170, .half_below = 340, .quarter_below = 128 };
    // 386 64-column blocks: one slice is two waves of 340 with 46 blocks in the second
    try testing.expectEqual(@as(u32, 1), qmmf.splitK(24704, 2048));
    try testing.expectEqual(@as(u32, 4), qmmf.waveSplitK(.bf16, 24704, 2048, w, 1));
    try testing.expectEqual(@as(u32, 4), qmmf.waveSplitK(.fp4, 24704, 2048, w, 1));
    // the 248k-row head already fills a dozen waves: slicing buys under 5%, so it keeps its slice
    try testing.expectEqual(@as(u32, 1), qmmf.waveSplitK(.bf16, 248320, 2048, w, 1));
    // too little K to slice: unchanged
    try testing.expectEqual(qmmf.splitK(512, 1024), qmmf.waveSplitK(.mxfp8, 512, 1024, w, qmmf.splitK(512, 1024)));
    const ns = [_]usize{ 256, 512, 1088, 2048, 4096, 5120, 8192, 12288, 24704, 248320 };
    const ks = [_]usize{ 1024, 2048, 4096, 8192 };
    var moved: usize = 0;
    for ([_]qmmf.Mode{ .bf16, .mxfp8, .fp4 }) |mode| for (ns) |n| for (ks) |k| {
        const base = qmmf.splitK(n, k);
        const got = qmmf.waveSplitK(mode, n, k, w, base);
        try testing.expect(qmmf.validSlices(k, got));
        try testing.expect(w.cost(mode, n, got) <= w.cost(mode, n, base));
        try testing.expectEqual(got, qmmf.waveSplitK(mode, n, k, w, base)); // deterministic
        if (got != base) {
            moved += 1;
            try testing.expect(w.cost(mode, n, got) < 0.95 * w.cost(mode, n, base));
        }
    };
    try testing.expect(moved > 0);
    // a pinned or unpacked weight is returned before the device is touched
    const pinned_w: qmmf.Weight = .{ .mode = .bf16, .codes = 1, .scales = 2, .n = 24704, .k = 2048, .npad = 24704, .sk = 2 };
    try testing.expectEqual(@as(u32, 2), (try qmmf.waveWeight(@ptrFromInt(0x1000), pinned_w)).sk);
    const fp8_w: qmmf.Weight = .{ .mode = .fp8, .codes = 1, .scales = 2, .n = 24704, .k = 2048, .npad = 24704 };
    try testing.expectEqual(@as(u32, 0), (try qmmf.waveWeight(@ptrFromInt(0x1000), fp8_w)).sk);
}

test "wave split-K: the launch model matches tile(): 32-column and 16-column tiles below the thresholds" {
    const w: qmmf.Wave = .{ .sms = 170, .half_below = 340, .quarter_below = 128 };
    // BF16 n = 512: 16 blocks of 32 columns a slice, so four slices stay under 128 and take 16-column tiles
    try testing.expectEqual(@as(usize, 32 * 4), w.blocks(.bf16, 512, 4));
    // eight slices reach 128 blocks of 32 columns: not under the quarter threshold, so the half tile
    try testing.expectEqual(@as(usize, 16 * 8), w.blocks(.bf16, 512, 8));
    // MXFP8 has no quarter tile: half tiles only
    try testing.expectEqual(@as(usize, 16 * 4), w.blocks(.mxfp8, 512, 4));
    // NVFP4 keeps 64-column tiles
    try testing.expectEqual(@as(usize, 8 * 4), w.blocks(.fp4, 512, 4));
    // above the half threshold every mode runs 64-column tiles
    try testing.expectEqual(@as(usize, 386), w.blocks(.bf16, 24704, 1));
    try testing.expectEqual(@as(usize, 386), w.blocks(.mxfp8, 24704, 1));
}

test "dense quant: forced off-mode predecessor regression keeps BF16 and wave split-K untouched" {
    const gpa = testing.allocator;
    dq.reset();
    const FailUpload = struct {
        pub fn mxfp8(_: @This(), _: std.mem.Allocator, _: core.safetensors.Tensor, _: core.safetensors.Tensor) !projection.Projection {
            return error.TestUnexpectedResult;
        }
        pub fn nvfp4(_: @This(), _: std.mem.Allocator, _: core.safetensors.Tensor, _: core.safetensors.Tensor, _: f32) !projection.Projection {
            return error.TestUnexpectedResult;
        }
    };
    const n: usize = 64;
    const k: usize = 64;
    const raw = try gpa.alloc(u8, n * k * 2);
    defer gpa.free(raw);
    @memset(raw, 0x3f);
    const t: core.safetensors.Tensor = .{ .dtype = .bf16, .rank = 2, .shape = .{ n, k, 1, 1, 1 }, .bytes = raw };
    for ([_][]const u8{
        "language_model.model.layers.0.linear_attn",
        "language_model.model.layers.3.self_attn.o_proj",
        "language_model.model.layers.5.mlp.shared_expert.down_proj",
    }) |prefix| {
        try testing.expectEqual(@as(?projection.Projection, null), try dq.recodeWith(.off, gpa, prefix, t, FailUpload{}));
    }
    const after = dq.tally();
    try testing.expectEqual(@as(u64, 0), after.tensors);
    try testing.expectEqual(@as(u64, 0), after.from_bytes);
    try testing.expectEqual(@as(u64, 0), after.to_bytes);
    try testing.expectEqual(@as(u64, 0), after.kept_tensors);
    try testing.expectEqual(@as(u64, 0), after.kept_bytes);

    // Forced off-mode wave split-K leaves unpinned BF16/MXFP8/FP4 weights untouched without dereferencing driver.
    for ([_]qmmf.Mode{ .bf16, .mxfp8, .fp4 }) |mode| {
        const w: qmmf.Weight = .{ .mode = mode, .codes = 0x100, .scales = 0x200, .n = 24704, .k = 2048, .npad = 24704, .sk = 0 };
        const got = try qmmf.waveWeightFor(false, @ptrFromInt(0x1000), w);
        try testing.expectEqual(w, got);
    }
}

test "dense quant: independent format and resource boundary controls" {
    const gpa = testing.allocator;
    const n: usize = 64;
    const k: usize = 64;
    // Independent MXFP8 witness: group 0 zero -> scale 127; group 1 (+896, -448) -> e=1, scale 128.
    const mx_vals = try gpa.alloc(f32, n * k);
    defer gpa.free(mx_vals);
    @memset(mx_vals, 0.0);
    mx_vals[32] = 896.0;
    mx_vals[33] = -448.0;
    const mx_raw = try bf16Bytes(gpa, mx_vals);
    defer gpa.free(mx_raw);
    var mx = try dq.encodeMxfp8(gpa, mx_raw, n, k, 2);
    defer mx.deinit(gpa);
    try testing.expectEqual(@as(u8, 127), mx.scales[0]);
    for (mx.codes[0..32]) |c| try testing.expectEqual(@as(u8, 0), c);
    try testing.expectEqual(@as(u8, 128), mx.scales[1]);
    try testing.expectEqual(core.exlr8.codec.e4m3FromF32(448.0), mx.codes[32]);
    try testing.expectEqual(core.exlr8.codec.e4m3FromF32(-224.0), mx.codes[33]);

    // Independent NVFP4 witness: all-zero yields global_scale=1; non-finite entries sanitize to 0.
    const nv_raw = try gpa.alloc(u8, n * k * 2);
    defer gpa.free(nv_raw);
    @memset(nv_raw, 0);
    var nv_zero = try dq.encodeNvfp4(gpa, nv_raw, n, k, 2);
    defer nv_zero.deinit(gpa);
    try testing.expectEqual(@as(f32, 1.0), nv_zero.global_scale);
    for (nv_zero.codes) |c| try testing.expectEqual(@as(u8, 0), c);
    for (nv_zero.scales) |s| try testing.expectEqual(@as(u8, 0), s);

    // Plant +inf (0x7f80) and NaN (0x7fc0) plus a known finite pair (+6.0, -3.0) in group 0.
    std.mem.writeInt(u16, nv_raw[0..2], core.quant.convert.bf16(6.0), .little);
    std.mem.writeInt(u16, nv_raw[2..4], core.quant.convert.bf16(-3.0), .little);
    std.mem.writeInt(u16, nv_raw[4..6], 0x7f80, .little);
    std.mem.writeInt(u16, nv_raw[6..8], 0x7fc0, .little);
    var nv_fin = try dq.encodeNvfp4(gpa, nv_raw, n, k, 2);
    defer nv_fin.deinit(gpa);
    try testing.expect(std.math.isFinite(nv_fin.global_scale) and nv_fin.global_scale > 0.0);
    // Low nibble = +6.0 (code 7), high nibble = -3.0 (code 13 -> 0xd7); pair (inf, nan) -> 0x00.
    try testing.expectEqual(@as(u8, 0xd7), nv_fin.codes[0]);
    try testing.expectEqual(@as(u8, 0x00), nv_fin.codes[1]);

    // Resource and shape boundaries: zero dims, padding, SM threshold, and zero-row weights.
    try testing.expectError(error.UnexpectedTensor, dq.encodeMxfp8(gpa, &.{}, 0, 64, 1));
    try testing.expectError(error.UnexpectedTensor, dq.encodeNvfp4(gpa, &.{}, 64, 0, 1));
    try testing.expectEqual(@as(usize, 128 * 64 * 2), dq.bf16Bytes(65, 64));
    try testing.expectEqual(@as(usize, 128 * 64 + 128 * 2), dq.residentBytes(.mxfp8, 65, 64));
    try testing.expectEqual(@as(usize, 128 * 32 + 128 * 4), dq.residentBytes(.nvfp4, 65, 64));
    const small_sm = try qmmf.Wave.forDevice(48);
    try testing.expectEqual(@as(usize, 0), small_sm.quarter_below);
    const zero_w: qmmf.Weight = .{ .mode = .bf16, .codes = 1, .scales = 2, .n = 0, .k = 2048, .npad = 0, .sk = 0 };
    try testing.expectEqual(zero_w, try qmmf.waveWeight(@ptrFromInt(0x1000), zero_w));
}

test "dense quant: successful-load accounting tracks recoded and kept tensors and rolls back failed uploads" {
    const gpa = testing.allocator;
    dq.reset();
    const MockUpload = struct {
        fail: bool = false,
        mxfp8_calls: usize = 0,
        nvfp4_calls: usize = 0,
        last_n: usize = 0,
        last_k: usize = 0,

        pub fn mxfp8(self: *@This(), _: std.mem.Allocator, codes: core.safetensors.Tensor, scales: core.safetensors.Tensor) !projection.Projection {
            self.mxfp8_calls += 1;
            self.last_n = codes.dim(0);
            self.last_k = codes.dim(1);
            if (self.fail) return error.OutOfMemory;
            const npad = cuda.nvfp4.padded(codes.dim(0));
            const dummy_d: *const cuda.Driver = @ptrFromInt(0x1000);
            return .{
                .w = .{ .d = dummy_d, .ptr = 0, .len = npad * codes.dim(1) },
                .s = .{ .d = dummy_d, .ptr = 0, .len = npad * scales.dim(1) },
                .b = .{ .d = dummy_d, .ptr = 0, .len = 0 },
                .n = codes.dim(0),
                .k = codes.dim(1),
            };
        }

        pub fn nvfp4(self: *@This(), _: std.mem.Allocator, codes: core.safetensors.Tensor, scales: core.safetensors.Tensor, global_scale: f32) !projection.Projection {
            self.nvfp4_calls += 1;
            self.last_n = codes.dim(0);
            self.last_k = codes.dim(1) * 2;
            if (!std.math.isFinite(global_scale)) return error.TestUnexpectedResult;
            if (self.fail) return error.OutOfMemory;
            const npad = cuda.nvfp4.padded(codes.dim(0));
            const dummy_d: *const cuda.Driver = @ptrFromInt(0x1000);
            return .{
                .w = .{ .d = dummy_d, .ptr = 0, .len = npad * codes.dim(1) },
                .s = .{ .d = dummy_d, .ptr = 0, .len = npad * scales.dim(1) },
                .b = .{ .d = dummy_d, .ptr = 0, .len = 0 },
                .n = codes.dim(0),
                .k = codes.dim(1) * 2,
            };
        }
    };

    const n: usize = 64;
    const k: usize = 128;
    const raw = try gpa.alloc(u8, n * k * 2);
    defer gpa.free(raw);
    @memset(raw, 0x3f);
    const t: core.safetensors.Tensor = .{ .dtype = .bf16, .rank = 2, .shape = .{ n, k, 1, 1, 1 }, .bytes = raw };

    var up: MockUpload = .{};
    // 1. Successful MXFP8 GDN upload updates tensors/from_bytes/to_bytes.
    const p1 = (try dq.recodeWith(.mxfp8_attn_nvfp4_ffn, gpa, "language_model.model.layers.0.linear_attn", t, &up)).?;
    try testing.expectEqual(@as(usize, 1), up.mxfp8_calls);
    try testing.expectEqual(dq.residentBytes(.mxfp8, n, k), p1.w.len + p1.s.len);
    const t1 = dq.tally();
    try testing.expectEqual(@as(u64, 1), t1.tensors);
    try testing.expectEqual(@as(u64, dq.bf16Bytes(n, k)), t1.from_bytes);
    try testing.expectEqual(@as(u64, dq.residentBytes(.mxfp8, n, k)), t1.to_bytes);

    // 2. Successful NVFP4 shared-expert upload accumulates onto tally.
    const p2 = (try dq.recodeWith(.mxfp8_attn_nvfp4_ffn, gpa, "language_model.model.layers.0.mlp.shared_expert.gate_proj", t, &up)).?;
    try testing.expectEqual(@as(usize, 1), up.nvfp4_calls);
    try testing.expectEqual(dq.residentBytes(.nvfp4, n, k), p2.w.len + p2.s.len);
    const t2 = dq.tally();
    try testing.expectEqual(@as(u64, 2), t2.tensors);
    try testing.expectEqual(@as(u64, 2 * dq.bf16Bytes(n, k)), t2.from_bytes);
    try testing.expectEqual(@as(u64, dq.residentBytes(.mxfp8, n, k) + dq.residentBytes(.nvfp4, n, k)), t2.to_bytes);

    // 3. Ineligible target dense shape is kept as BF16 and recorded in kept_tensors/kept_bytes without upload.
    const small_raw = try gpa.alloc(u8, 32 * k * 2);
    defer gpa.free(small_raw);
    @memset(small_raw, 0);
    const t_small: core.safetensors.Tensor = .{ .dtype = .bf16, .rank = 2, .shape = .{ 32, k, 1, 1, 1 }, .bytes = small_raw };
    try testing.expectEqual(@as(?projection.Projection, null), try dq.recodeWith(.mxfp8_attn_nvfp4_ffn, gpa, "language_model.model.layers.0.self_attn.o_proj", t_small, &up));
    try testing.expectEqual(@as(usize, 1), up.mxfp8_calls);
    const t3 = dq.tally();
    try testing.expectEqual(@as(u64, 2), t3.tensors);
    try testing.expectEqual(@as(u64, 1), t3.kept_tensors);
    try testing.expectEqual(@as(u64, dq.bf16Bytes(32, k)), t3.kept_bytes);

    // 4. Non-target prefixes and non-BF16/non-2D tensors return null with zero tally change.
    const t_f16: core.safetensors.Tensor = .{ .dtype = .f16, .rank = 2, .shape = .{ n, k, 1, 1, 1 }, .bytes = raw };
    try testing.expectEqual(@as(?projection.Projection, null), try dq.recodeWith(.mxfp8, gpa, "language_model.model.layers.0.linear_attn", t_f16, &up));
    try testing.expectEqual(@as(?projection.Projection, null), try dq.recodeWith(.mxfp8, gpa, "language_model.lm_head", t, &up));
    try testing.expectEqual(t3, dq.tally());

    // 5. Failed upload returns error, frees temporary encoded buffers, and does not advance any tally counter.
    up.fail = true;
    try testing.expectError(error.OutOfMemory, dq.recodeWith(.mxfp8_attn_nvfp4_ffn, gpa, "language_model.model.layers.1.linear_attn", t, &up));
    try testing.expectError(error.OutOfMemory, dq.recodeWith(.mxfp8_attn_nvfp4_ffn, gpa, "language_model.model.layers.1.mlp.shared_expert.up_proj", t, &up));
    try testing.expectEqual(t3, dq.tally());
    dq.reset();
}
