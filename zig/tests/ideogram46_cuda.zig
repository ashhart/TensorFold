//! Native CUDA CLI, Attention Microbenchmark & Parity Verifier for Ideogram 4.6 dev (sm_121).
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const id46 = @import("ideogram46");
const metrics = @import("diffusion_metrics.zig");

fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    const lsb: u32 = (u >> 16) & 1;
    return @truncate((u +% 0x7FFF +% lsb) >> 16);
}

fn cosineSimF32(a: []align(1) const f32, b: []align(1) const f32) f64 {
    var dot: f64 = 0;
    var na: f64 = 0;
    var nb: f64 = 0;
    for (a, b) |x, y| {
        const xf: f64 = x;
        const yf: f64 = y;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    return dot / (@sqrt(na) * @sqrt(nb) + 1e-30);
}

fn readAllocExact(io: std.Io, gpa: std.mem.Allocator, path: []const u8) ![]u8 {
    return try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(512 << 20));
}

fn benchAttn(gpa: std.mem.Allocator, ctx: *const cuda.Context) !void {
    const d = ctx.d;
    var stream = try cuda.Stream.init(d, true);
    defer stream.deinit();
    var k = try id46.kernels.Kernels.load(d);
    defer k.unload();
    var qk = try id46.nvfp4.QuantKernels.load(ctx);
    defer qk.unload();
    var gemms = try cuda.vit.Gemms.init(gpa, d);
    defer gemms.deinit();
    var fp4_gemms = try id46.nvfp4.Fp4Gemms.init(gpa, d, &gemms.lt);
    defer fp4_gemms.deinit();

    const L: usize = 4380;
    const H: usize = 18;
    const D: usize = 256;
    const scale: f32 = @floatCast(1.0 / @sqrt(@as(f64, D)));
    const tiles: usize = (L + 63) / 64;

    const q_bytes = try gpa.alloc(u16, L * H * D);
    defer gpa.free(q_bytes);
    const k_bytes = try gpa.alloc(u16, L * H * D);
    defer gpa.free(k_bytes);
    const v_bytes = try gpa.alloc(u16, L * H * D);
    defer gpa.free(v_bytes);
    var prng = std.Random.DefaultPrng.init(1234);
    const rng = prng.random();
    for (q_bytes, k_bytes, v_bytes) |*qb, *kb, *vb| {
        qb.* = f32ToBf16((rng.float(f32) * 2.0 - 1.0) * 0.5);
        kb.* = f32ToBf16((rng.float(f32) * 2.0 - 1.0) * 0.5);
        vb.* = f32ToBf16((rng.float(f32) * 2.0 - 1.0) * 0.5);
    }

    var dq = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(q_bytes));
    defer dq.free();
    var dk = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(k_bytes));
    defer dk.free();
    var dv = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(v_bytes));
    defer dv.free();
    var dout_bf16 = try cuda.DeviceBuffer.alloc(d, L * H * D * 2);
    defer dout_bf16.free();
    var dout_fp8 = try cuda.DeviceBuffer.alloc(d, L * H * D * 2);
    defer dout_fp8.free();

    var k_fp8 = try cuda.DeviceBuffer.alloc(d, H * tiles * 64 * D);
    defer k_fp8.free();
    var k_sc = try cuda.DeviceBuffer.alloc(d, H * tiles * 512);
    defer k_sc.free();
    var v_fp8 = try cuda.DeviceBuffer.alloc(d, H * tiles * 64 * D);
    defer v_fp8.free();
    var v_sc = try cuda.DeviceBuffer.alloc(d, H * tiles * 512);
    defer v_sc.free();

    // Warmup & Accuracy vs BF16 FA2 + spot check 16 rows FP32 exact SDPA
    try id46.kernels.fa2Bf16D256(&k, stream, dq.ptr, dk.ptr, dv.ptr, dout_bf16.ptr, L, H, scale);
    try qk.runFa2Mxfp8(stream, dq.ptr, dk.ptr, dv.ptr, k_fp8.ptr, k_sc.ptr, v_fp8.ptr, v_sc.ptr, dout_fp8.ptr, L, H, scale);
    try stream.synchronize();

    const out_b = try gpa.alloc(u16, L * H * D);
    defer gpa.free(out_b);
    const out_f = try gpa.alloc(u16, L * H * D);
    defer gpa.free(out_f);
    try cuda.memory.download(d, dout_bf16.ptr, std.mem.sliceAsBytes(out_b));
    try cuda.memory.download(d, dout_fp8.ptr, std.mem.sliceAsBytes(out_f));

    // Exact CPU FP32 reference for rows 0..4 and tail rows L-4..L on head 0 & 17
    const check_rows = [_]usize{ 0, 1, 63, 64, L / 2, L - 2, L - 1 };
    const check_heads = [_]usize{ 0, 9, 17 };
    var ref_f32 = try gpa.alloc(f32, check_rows.len * check_heads.len * D);
    defer gpa.free(ref_f32);
    var bf16_f32 = try gpa.alloc(f32, check_rows.len * check_heads.len * D);
    defer gpa.free(bf16_f32);
    var mxfp8_f32 = try gpa.alloc(f32, check_rows.len * check_heads.len * D);
    defer gpa.free(mxfp8_f32);

    var idx: usize = 0;
    const scores = try gpa.alloc(f64, L);
    defer gpa.free(scores);
    for (check_heads) |hd| {
        for (check_rows) |qr| {
            var mx: f64 = -std.math.inf(f64);
            for (0..L) |kr| {
                var acc: f64 = 0.0;
                for (0..D) |c| {
                    acc += @as(f64, bf16ToF32(q_bytes[(qr * H + hd) * D + c])) *
                        @as(f64, bf16ToF32(k_bytes[(kr * H + hd) * D + c]));
                }
                const sc = acc * @as(f64, scale);
                scores[kr] = sc;
                if (sc > mx) mx = sc;
            }
            var sum_e: f64 = 0.0;
            for (0..L) |kr| {
                const ex = @exp(scores[kr] - mx);
                scores[kr] = ex;
                sum_e += ex;
            }
            const inv_e = 1.0 / sum_e;
            for (0..D) |c| {
                var oacc: f64 = 0.0;
                for (0..L) |kr| {
                    oacc += scores[kr] * @as(f64, bf16ToF32(v_bytes[(kr * H + hd) * D + c]));
                }
                const out_idx = idx * D + c;
                ref_f32[out_idx] = @floatCast(oacc * inv_e);
                bf16_f32[out_idx] = bf16ToF32(out_b[(qr * H + hd) * D + c]);
                mxfp8_f32[out_idx] = bf16ToF32(out_f[(qr * H + hd) * D + c]);
            }
            idx += 1;
        }
    }
    const cos_bf16 = try metrics.requireCosine(bf16_f32, ref_f32, 0.999);
    const cos_mxfp8 = try metrics.requireCosine(mxfp8_f32, ref_f32, 0.99);
    std.debug.print("ATTN D=256 (L={d}, H={d}) Accuracy vs FP32: bf16_fa2 cos={d:.6} | mxfp8_fa2 cos={d:.6}\n", .{ L, H, cos_bf16, cos_mxfp8 });

    // Timing BF16 FA2 vs Pre-Packed MXFP8 FA2
    const iters: usize = 20;
    try stream.synchronize();
    const tb0 = id46.seconds();
    for (0..iters) |_| {
        try id46.kernels.fa2Bf16D256(&k, stream, dq.ptr, dk.ptr, dv.ptr, dout_bf16.ptr, L, H, scale);
    }
    try stream.synchronize();
    const ms_bf16 = (id46.seconds() - tb0) * 1000.0 / @as(f64, iters);

    try stream.synchronize();
    const tm0 = id46.seconds();
    for (0..iters) |_| {
        try qk.runFa2Mxfp8(stream, dq.ptr, dk.ptr, dv.ptr, k_fp8.ptr, k_sc.ptr, v_fp8.ptr, v_sc.ptr, dout_fp8.ptr, L, H, scale);
    }
    try stream.synchronize();
    const ms_mxfp8 = (id46.seconds() - tm0) * 1000.0 / @as(f64, iters);

    std.debug.print("ATTN TIMING (408 calls): bf16_fa2={d:.3}ms/call ({d:.3}s/img) | mxfp8_prepacked={d:.3}ms/call ({d:.3}s/img) [PyTorch Flash=4.178ms / 1.705s]\n", .{
        ms_bf16, ms_bf16 * 0.408, ms_mxfp8, ms_mxfp8 * 0.408,
    });

    // Benchmark 4 DiT GEMM shapes (M=4380 vs M_pad=4480)
    const Shapes = struct { name: []const u8, k: usize, n: usize, mult: usize };
    const shapes = [_]Shapes{
        .{ .name = "qkv   (4608->13824)", .k = 4608, .n = 13824, .mult = 408 },
        .{ .name = "out   (4608->4608 )", .k = 4608, .n = 4608, .mult = 408 },
        .{ .name = "w13   (4608->24576)", .k = 4608, .n = 24576, .mult = 408 },
        .{ .name = "w2    (12288->4608)", .k = 12288, .n = 4608, .mult = 408 },
    };
    const m_pad = id46.nvfp4.pad128(L);
    var bx = try cuda.DeviceBuffer.alloc(d, m_pad * 12288 * 2);
    defer bx.free();
    var bw = try cuda.DeviceBuffer.alloc(d, 24576 * 12288 * 2);
    defer bw.free();
    var by = try cuda.DeviceBuffer.alloc(d, m_pad * 24576 * 2);
    defer by.free();
    var qx = try cuda.DeviceBuffer.alloc(d, m_pad * 6144);
    defer qx.free();
    var sx = try cuda.DeviceBuffer.alloc(d, id46.nvfp4.scaleBytes(m_pad, 12288));
    defer sx.free();
    var qw = try cuda.DeviceBuffer.alloc(d, 24576 * 6144);
    defer qw.free();
    var sw = try cuda.DeviceBuffer.alloc(d, id46.nvfp4.scaleBytes(24576, 12288));
    defer sw.free();
    var alpha = try cuda.DeviceBuffer.alloc(d, 4);
    defer alpha.free();
    const af = [1]f32{1.0};
    try alpha.upload(0, std.mem.sliceAsBytes(&af));

    var tot_bf16: f64 = 0;
    var tot_fp4: f64 = 0;
    for (shapes) |s| {
        try gemms.run(stream, bx.ptr, bw.ptr, by.ptr, L, s.n, s.k, .bf16);
        const w_fp4: id46.nvfp4.Fp4Weight = .{ .q = qw.ptr, .s = sw.ptr, .t = alpha.ptr, .n = s.n, .k = s.k };
        try fp4_gemms.run(stream, qx.ptr, sx.ptr, w_fp4, alpha.ptr, by.ptr, m_pad);
        try stream.synchronize();

        const g0 = id46.seconds();
        for (0..iters) |_| try gemms.run(stream, bx.ptr, bw.ptr, by.ptr, L, s.n, s.k, .bf16);
        try stream.synchronize();
        const g_bf16 = (id46.seconds() - g0) * 1000.0 / @as(f64, iters);

        const f0 = id46.seconds();
        for (0..iters) |_| try fp4_gemms.run(stream, qx.ptr, sx.ptr, w_fp4, alpha.ptr, by.ptr, m_pad);
        try stream.synchronize();
        const g_fp4 = (id46.seconds() - f0) * 1000.0 / @as(f64, iters);

        tot_bf16 += g_bf16 * @as(f64, @floatFromInt(s.mult)) / 1000.0;
        tot_fp4 += g_fp4 * @as(f64, @floatFromInt(s.mult)) / 1000.0;
        std.debug.print("GEMM {s}: BF16={d:.3}ms | NVFP4={d:.3}ms ({d:.2}x)\n", .{ s.name, g_bf16, g_fp4, g_bf16 / g_fp4 });
    }
    std.debug.print("TOTAL 408x GEMM floor: BF16={d:.3}s (+{d:.3}s attn = {d:.3}s) | NVFP4={d:.3}s (+{d:.3}s mxfp8 = {d:.3}s)\n", .{
        tot_bf16, ms_bf16 * 0.408, tot_bf16 + ms_bf16 * 0.408, tot_fp4, ms_mxfp8 * 0.408, tot_fp4 + ms_mxfp8 * 0.408,
    });
}

fn gateTe(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, ckpt_dir: []const u8, parity_dir: []const u8) !void {
    const te_dir = try std.fs.path.join(gpa, &.{ ckpt_dir, "text_encoder" });
    defer gpa.free(te_dir);
    const tok_dir = try std.fs.path.join(gpa, &.{ ckpt_dir, "tokenizer" });
    defer gpa.free(tok_dir);

    const t_ld0 = id46.seconds();
    var enc = try id46.Encoder.load(gpa, io, ctx, te_dir, tok_dir);
    defer enc.deinit();
    const load_s = id46.seconds() - t_ld0;

    const tok_path = try std.fs.path.join(gpa, &.{ parity_dir, "token_ids.i32" });
    defer gpa.free(tok_path);
    const llm_path = try std.fs.path.join(gpa, &.{ parity_dir, "llm_features.bf16" });
    defer gpa.free(llm_path);

    const tok_bytes = try readAllocExact(io, gpa, tok_path);
    defer gpa.free(tok_bytes);
    const llm_bytes = try readAllocExact(io, gpa, llm_path);
    defer gpa.free(llm_bytes);

    const ref_u16 = std.mem.bytesAsSlice(u16, llm_bytes);
    const cond_len = ref_u16.len / id46.config.llm_features_dim;
    const all_ids = std.mem.bytesAsSlice(i32, tok_bytes);
    const cond_ids = all_ids[0..cond_len];

    // Warmup + timed run
    const warm_out = try enc.encodeIds(gpa, cond_ids);
    gpa.free(warm_out);
    const t0 = id46.seconds();
    const out_u16 = try enc.encodeIds(gpa, cond_ids);
    const te_s = id46.seconds() - t0;
    defer gpa.free(out_u16);

    const ref_f = try gpa.alloc(f32, ref_u16.len);
    defer gpa.free(ref_f);
    const got_f = try gpa.alloc(f32, out_u16.len);
    defer gpa.free(got_f);
    for (ref_u16, ref_f) |u, *f| f.* = bf16ToF32(u);
    for (out_u16, got_f) |u, *f| f.* = bf16ToF32(u);
    const cos = try metrics.requireCosine(got_f, ref_f, 0.999);
    std.debug.print("GATE 1 TE (Qwen3-VL DeepStack L={d}, 13 taps): load={d:.3}s ({d:.2} GiB) | run={d:.3}s | cos={d:.6} (PyTorch Released TE=1.84-2.13s)\n", .{
        cond_len, load_s, @as(f64, @floatFromInt(enc.bytes)) / @as(f64, 1 << 30), te_s, cos,
    });
}

fn gateDit(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, ckpt_dir: []const u8, parity_dir: []const u8, precision: id46.Precision, steps_override: ?usize) !void {
    const dit_dir = try std.fs.path.join(gpa, &.{ ckpt_dir, "transformer" });
    defer gpa.free(dit_dir);

    const t_ld0 = id46.seconds();
    var m = try id46.Model.load(gpa, io, ctx, dit_dir, precision);
    defer m.deinit();
    const load_s = id46.seconds() - t_ld0;

    // Load parity files
    const meta_path = try std.fs.path.join(gpa, &.{ parity_dir, "meta.json" });
    defer gpa.free(meta_path);
    const meta_txt = try readAllocExact(io, gpa, meta_path);
    defer gpa.free(meta_txt);
    const Meta = struct {
        cond_len: usize,
        num_image_tokens: usize,
        L: usize,
        t_pairs: [][2]f32,
    };
    const parsed = try std.json.parseFromSlice(Meta, gpa, meta_txt, .{ .ignore_unknown_fields = true });
    defer parsed.deinit();
    const cond_len = parsed.value.cond_len;
    const l_total = parsed.value.L;
    const n_tok = parsed.value.num_image_tokens;
    const t_pairs = parsed.value.t_pairs;

    const ind_b = try readAllocExact(io, gpa, try std.fs.path.join(gpa, &.{ parity_dir, "indicator.i32" }));
    defer gpa.free(ind_b);
    const pos_b = try readAllocExact(io, gpa, try std.fs.path.join(gpa, &.{ parity_dir, "position_ids.i32" }));
    defer gpa.free(pos_b);
    const llm_b = try readAllocExact(io, gpa, try std.fs.path.join(gpa, &.{ parity_dir, "llm_features.bf16" }));
    defer gpa.free(llm_b);
    const cb_b = try readAllocExact(io, gpa, try std.fs.path.join(gpa, &.{ parity_dir, "cond_bias.bf16" }));
    defer gpa.free(cb_b);
    const hl0_b = try readAllocExact(io, gpa, try std.fs.path.join(gpa, &.{ parity_dir, "h_l0.f32" }));
    defer gpa.free(hl0_b);
    const z0_b = try readAllocExact(io, gpa, try std.fs.path.join(gpa, &.{ parity_dir, "z0.f32" }));
    defer gpa.free(z0_b);
    const v0_b = try readAllocExact(io, gpa, try std.fs.path.join(gpa, &.{ parity_dir, "v0_bf16.f32" }));
    defer gpa.free(v0_b);
    const zf_b = try readAllocExact(io, gpa, try std.fs.path.join(gpa, &.{ parity_dir, "z_final.f32" }));
    defer gpa.free(zf_b);

    const ind_h = std.mem.bytesAsSlice(i32, ind_b);
    const pos_h = std.mem.bytesAsSlice(i32, pos_b);
    const z0_h = std.mem.bytesAsSlice(f32, z0_b);
    const hl0_ref = std.mem.bytesAsSlice(f32, hl0_b);
    const v0_ref = std.mem.bytesAsSlice(f32, v0_b);
    const zf_ref = std.mem.bytesAsSlice(f32, zf_b);

    const th0 = id46.seconds();
    try m.prepareStatic(0, llm_b, cond_len, null, cond_len, ind_h, pos_h, cond_len, l_total);
    const hoist_s = id46.seconds() - th0;

    // Check hoisted cond_bias parity
    const cb_got_u16 = try gpa.alloc(u16, l_total * id46.config.hidden);
    defer gpa.free(cb_got_u16);
    try cuda.memory.download(ctx.d, m.cond_bias_dev.ptr, std.mem.sliceAsBytes(cb_got_u16));
    const cb_ref_u16 = std.mem.bytesAsSlice(u16, cb_b);
    const cb_got_f = try gpa.alloc(f32, cb_got_u16.len);
    defer gpa.free(cb_got_f);
    const cb_ref_f = try gpa.alloc(f32, cb_ref_u16.len);
    defer gpa.free(cb_ref_f);
    for (cb_got_u16, cb_got_f) |u, *f| f.* = bf16ToF32(u);
    for (cb_ref_u16, cb_ref_f) |u, *f| f.* = bf16ToF32(u);
    const cb_cos = try metrics.requireCosine(cb_got_f, cb_ref_f, 0.999);

    const l0_got = try gpa.alloc(f32, l_total * id46.config.hidden);
    defer gpa.free(l0_got);
    const v0_got = try gpa.alloc(f32, n_tok * id46.config.in_channels);
    defer gpa.free(v0_got);
    const zf_got = try gpa.alloc(f32, n_tok * id46.config.in_channels);
    defer gpa.free(zf_got);

    const use_steps = steps_override orelse t_pairs.len;
    if (use_steps == 0 or use_steps > t_pairs.len) return error.InvalidSteps;
    const t_r1 = id46.seconds();
    try m.runDiffusion(z0_h, t_pairs[0..use_steps], cond_len, l_total, v0_got, zf_got, l0_got);
    const r1_s = id46.seconds() - t_r1;

    const v0_min: f64 = if (precision == .bf16) 0.9995 else 0.99;
    const zf_min: f64 = if (precision == .bf16) 0.9995 else 0.98;
    const l0_cos = try metrics.requireCosine(l0_got, hl0_ref, 0.999);
    const v0_cos = try metrics.requireCosine(v0_got, v0_ref, v0_min);
    const zf_cos = if (use_steps == t_pairs.len) try metrics.requireCosine(zf_got, zf_ref, zf_min) else blk: {
        try metrics.requireAllFinite(zf_got);
        break :blk 0.0;
    };

    const t_r2 = id46.seconds();
    try m.runDiffusion(z0_h, t_pairs[0..use_steps], cond_len, l_total, null, zf_got, null);
    const r2_s = id46.seconds() - t_r2;
    const zf_warm_cos = if (use_steps == t_pairs.len) try metrics.requireCosine(zf_got, zf_ref, zf_min) else blk: {
        try metrics.requireAllFinite(zf_got);
        break :blk 0.0;
    };

    std.debug.print("GATE 2 DiT ({s}): load={d:.3}s ({d:.2} GiB) | hoist={d:.4}s (cond_cos={d:.6})\n", .{
        @tagName(precision), load_s, @as(f64, @floatFromInt(m.w.bytes)) / @as(f64, 1 << 30), hoist_s, cb_cos,
    });
    std.debug.print("  Parity: layer0_cos={d:.6} | v0_cos={d:.6} | z_final({d} steps)_cos={d:.6} (warm={d:.6})\n", .{
        l0_cos, v0_cos, use_steps, zf_cos, zf_warm_cos,
    });
    std.debug.print("  Speed : run1(tune)={d:.3}s | warm({d} steps)={d:.3}s ({d:.1} ms/step) [Released PT: BF16=14.27s | FP8=9.30s | NVFP4=7.43s]\n", .{
        r1_s, use_steps, r2_s, r2_s * 1000.0 / @as(f64, @floatFromInt(use_steps)),
    });
}

fn psnrRgbVsPngSamples(rgb: []const u8, s_data: []const u8, ch: usize, w: usize, h: usize) f64 {
    var mse: f64 = 0.0;
    const n_pix = w * h;
    for (0..n_pix) |p| {
        for (0..3) |c| {
            const d: f64 = @as(f64, @floatFromInt(rgb[p * 3 + c])) - @as(f64, @floatFromInt(s_data[p * ch + c]));
            mse += d * d;
        }
    }
    mse /= @as(f64, @floatFromInt(n_pix * 3));
    if (mse <= 1e-12) return 99.0;
    return 10.0 * @log10((255.0 * 255.0) / mse);
}

fn gateVae(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, ckpt_dir: []const u8, parity_dir: []const u8) !void {
    const vae_path = try std.fs.path.join(gpa, &.{ ckpt_dir, "vae/diffusion_pytorch_model.safetensors" });
    defer gpa.free(vae_path);
    const tl0 = id46.seconds();
    var vae = try id46.Vae.load(gpa, io, ctx, vae_path);
    defer vae.deinit();
    const load_s = id46.seconds() - tl0;

    const zf_path = try std.fs.path.join(gpa, &.{ parity_dir, "z_final.f32" });
    defer gpa.free(zf_path);
    const ref_png_path = try std.fs.path.join(gpa, &.{ parity_dir, "ref_t2i_typo_de.png" });
    defer gpa.free(ref_png_path);

    const zf_b = try readAllocExact(io, gpa, zf_path);
    defer gpa.free(zf_b);
    const zf_f32: []align(1) const f32 = std.mem.bytesAsSlice(f32, zf_b);

    const ref_png_b = try readAllocExact(io, gpa, ref_png_path);
    defer gpa.free(ref_png_b);
    const ref_samples = try core.picture.png.decode(gpa, ref_png_b);
    defer gpa.free(ref_samples.data);

    const t1 = id46.seconds();
    const rgb1 = try vae.decodeRgb(gpa, zf_f32, 64, 64);
    defer gpa.free(rgb1);
    const dec1_s = id46.seconds() - t1;

    const t2 = id46.seconds();
    const rgb2 = try vae.decodeRgb(gpa, zf_f32, 64, 64);
    defer gpa.free(rgb2);
    const dec2_s = id46.seconds() - t2;

    _ = try metrics.requirePsnrRgb(rgb1, ref_samples.data, ref_samples.channels, 1024, 1024, 45.0);
    const psnr = try metrics.requirePsnrRgb(rgb2, ref_samples.data, ref_samples.channels, 1024, 1024, 45.0);
    const png_bytes = try id46.png.encode(gpa, rgb2, 1024, 1024);
    defer gpa.free(png_bytes);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = "id46_vae_gate.png", .data = png_bytes });

    const te1 = id46.seconds();
    const ref_lat = try vae.encodeReference(gpa, rgb2, 1024, 1024, 3);
    defer gpa.free(ref_lat);
    const enc1_s = id46.seconds() - te1;
    try metrics.requireAllFinite(ref_lat);
    const te2 = id46.seconds();
    const ref_lat2 = try vae.encodeReference(gpa, rgb2, 1024, 1024, 3);
    defer gpa.free(ref_lat2);
    const enc2_s = id46.seconds() - te2;
    try metrics.requireAllFinite(ref_lat2);

    std.debug.print("GATE 3 VAE: load={d:.3}s ({d:.2} GiB) | dec_warm={d:.3}s (r1={d:.3}s) | enc_warm={d:.3}s (r1={d:.3}s) | dec_PSNR={d:.2} dB | enc_finite=true\n", .{
        load_s, @as(f64, @floatFromInt(vae.bytes)) / @as(f64, 1 << 30), dec2_s, dec1_s, enc2_s, enc1_s, psnr,
    });
}

const suite = @import("ideogram46_cuda_suite.zig");
const runSuite = suite.runSuite;

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(gpa);
    defer gpa.free(args);

    var mode: []const u8 = "bench-attn";
    var ckpt_dir: []const u8 = "";
    var parity_dir: []const u8 = "";
    var precision: id46.Precision = .bf16;
    var steps_override: ?usize = null;
    var fix_dir: []const u8 = "";
    var out_dir: []const u8 = "id46_runs";

    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--bench-attn")) {
            mode = "bench-attn";
        } else if (std.mem.eql(u8, a, "--gate-te")) {
            mode = "gate-te";
        } else if (std.mem.eql(u8, a, "--gate-dit")) {
            mode = "gate-dit";
        } else if (std.mem.eql(u8, a, "--gate-vae")) {
            mode = "gate-vae";
        } else if (std.mem.eql(u8, a, "--run-suite")) {
            mode = "run-suite";
        } else if (std.mem.eql(u8, a, "--fixtures") and i + 1 < args.len) {
            i += 1;
            fix_dir = args[i];
        } else if (std.mem.eql(u8, a, "--out-dir") and i + 1 < args.len) {
            i += 1;
            out_dir = args[i];
        } else if (std.mem.eql(u8, a, "--ckpt") and i + 1 < args.len) {
            i += 1;
            ckpt_dir = args[i];
        } else if (std.mem.eql(u8, a, "--parity") and i + 1 < args.len) {
            i += 1;
            parity_dir = args[i];
        } else if (std.mem.eql(u8, a, "--steps") and i + 1 < args.len) {
            i += 1;
            steps_override = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, a, "--precision") and i + 1 < args.len) {
            i += 1;
            const p = args[i];
            if (std.mem.eql(u8, p, "bf16")) precision = .bf16 else if (std.mem.eql(u8, p, "nvfp4-sel")) precision = .nvfp4_sel else if (std.mem.eql(u8, p, "nvfp4-hybrid")) precision = .nvfp4_hybrid else if (std.mem.eql(u8, p, "nvfp4")) precision = .nvfp4 else return error.InvalidPrecision;
        }
    }

    var driver = try cuda.Driver.open();
    var ctx = try cuda.Context.init(&driver, 0);
    defer {
        ctx.synchronize() catch {};
        ctx.deinit();
        driver.close();
    }

    if (std.mem.eql(u8, mode, "bench-attn")) {
        try benchAttn(gpa, &ctx);
    } else if (std.mem.eql(u8, mode, "gate-te")) {
        try gateTe(gpa, io, &ctx, ckpt_dir, parity_dir);
    } else if (std.mem.eql(u8, mode, "gate-dit")) {
        try gateDit(gpa, io, &ctx, ckpt_dir, parity_dir, precision, steps_override);
    } else if (std.mem.eql(u8, mode, "gate-vae")) {
        try gateVae(gpa, io, &ctx, ckpt_dir, parity_dir);
    } else if (std.mem.eql(u8, mode, "run-suite")) {
        try runSuite(gpa, io, &ctx, ckpt_dir, fix_dir, out_dir, precision);
    }
}
