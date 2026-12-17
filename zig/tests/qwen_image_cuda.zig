//! Native CUDA CLI, Parity Verifier, Generator & Benchmark Suite for Qwen-Image-2.1 (sm_121).
const std = @import("std");
const cuda = @import("cuda");
const qi = @import("qwen_image");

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

fn maxAbsDiffF32(a: []align(1) const f32, b: []align(1) const f32) f64 {
    var mx: f64 = 0;
    for (a, b) |x, y| mx = @max(mx, @abs(@as(f64, x) - @as(f64, y)));
    return mx;
}

fn readAllocExact(io: std.Io, gpa: std.mem.Allocator, path: []const u8) ![]u8 {
    return try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(256 << 20));
}

fn writeFile(io: std.Io, path: []const u8, bytes: []const u8) !void {
    const dir_path = std.fs.path.dirname(path);
    if (dir_path) |dp| try std.Io.Dir.cwd().createDirPath(io, dp);
    var file = try std.Io.Dir.cwd().createFile(io, path, .{ .truncate = true });
    defer file.close(io);
    try file.writeStreamingAll(io, bytes);
}

/// Deterministic Box-Muller standard normal BF16 noise tensor [count].
fn fillNormalBf16(seed: u64, out: []u16) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    var i: usize = 0;
    while (i < out.len) {
        const u1_v = @max(@as(f64, 1e-12), rng.float(f64));
        const u2_v = rng.float(f64);
        const r = @sqrt(-2.0 * @log(u1_v));
        const theta = 2.0 * std.math.pi * u2_v;
        const z0: f32 = @floatCast(r * @cos(theta));
        const z1: f32 = @floatCast(r * @sin(theta));
        out[i] = f32ToBf16(z0);
        i += 1;
        if (i < out.len) {
            out[i] = f32ToBf16(z1);
            i += 1;
        }
    }
}

const CorpusPrompt = struct {
    id: []const u8,
    width: usize,
    height: usize,
    prompt: []const u8,
    negative_prompt: []const u8,
};

fn generateOne(
    gpa: std.mem.Allocator,
    io: std.Io,
    driver: *const cuda.Driver,
    enc: *qi.Encoder,
    m: *qi.Model,
    vae: *qi.Vae,
    prompt: []const u8,
    neg: []const u8,
    width: usize,
    height: usize,
    steps: usize,
    cfg_scale: f32,
    seed: u64,
    x0_path: ?[]const u8,
    out_png: ?[]const u8,
) !struct { te_s: f64, dit_s: f64, vae_s: f64, tot_s: f64 } {
    const t0 = qi.seconds();
    const do_cfg = cfg_scale > 1.001;

    // 1. TE
    const t_te0 = qi.seconds();
    const emb_c = try enc.encodePrompt(gpa, prompt);
    defer gpa.free(emb_c);
    const emb_u: ?[]u16 = if (do_cfg) try enc.encodePrompt(gpa, neg) else null;
    defer if (emb_u) |eu| gpa.free(eu);
    const te_s = qi.seconds() - t_te0;

    // 2. DiT
    const t_dit0 = qi.seconds();
    const lh = height / 16;
    const lw = width / 16;
    const n_tok = lh * lw;
    const n_elem = 64 * n_tok;

    const len_c = try m.computePrefixKv(emb_c, true, lh, lw);
    const len_u = if (emb_u) |eu| try m.computePrefixKv(eu, false, lh, lw) else 0;
    try m.prepareTargetRope(lh, lw, len_c, if (len_u > 0) len_u else null);

    var x_dev = if (x0_path) |xp| blk: {
        const raw = try readAllocExact(io, gpa, xp);
        defer gpa.free(raw);
        break :blk try cuda.DeviceBuffer.fromHost(driver, raw);
    } else blk: {
        const host_x = try gpa.alloc(u16, n_elem);
        defer gpa.free(host_x);
        fillNormalBf16(seed, host_x);
        break :blk try cuda.DeviceBuffer.fromHost(driver, std.mem.sliceAsBytes(host_x));
    };
    defer x_dev.free();

    const sigmas = try qi.simpleFluxSigmas(gpa, steps, 0.69);
    defer gpa.free(sigmas);
    for (0..steps) |s_idx| {
        // Schedule t = round_bf16(sigma * 1000) / 1000 matching qi21_engine.py
        const t_bf16 = bf16ToF32(f32ToBf16(bf16ToF32(f32ToBf16(sigmas[s_idx] * 1000.0)) / 1000.0));
        try m.forwardStep(x_dev.ptr, t_bf16, lh, lw, len_c, len_u);
        try m.eulerStep(x_dev.ptr, n_tok, cfg_scale, sigmas[s_idx + 1] - sigmas[s_idx], do_cfg);
    }
    try m.stream.synchronize();
    const dit_s = qi.seconds() - t_dit0;

    // 3. VAE + PNG
    const t_vae0 = qi.seconds();
    const rgb = try vae.decodeRgb(gpa, x_dev.ptr, lh, lw);
    defer gpa.free(rgb);
    if (out_png) |op| {
        const png_bytes = try qi.png.encode(gpa, rgb, width, height);
        defer gpa.free(png_bytes);
        try writeFile(io, op, png_bytes);
    }
    const vae_s = qi.seconds() - t_vae0;
    const tot_s = qi.seconds() - t0;
    return .{ .te_s = te_s, .dit_s = dit_s, .vae_s = vae_s, .tot_s = tot_s };
}

pub fn main(init: std.process.Init) !u8 {
    const t_proc0 = qi.seconds();
    const gpa = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());

    var model_root: []const u8 = "";
    var vae_path: []const u8 = "";
    var oracle_dir: ?[]const u8 = null;
    var verify_te_dir: ?[]const u8 = null;
    var verify_vae_dir: ?[]const u8 = null;
    var bench_dit: bool = false;
    var verify_fp4: bool = false;
    var do_generate: bool = false;
    var corpus_path: ?[]const u8 = null;
    var out_dir: []const u8 = "qwen_image_runs";
    var out_png: []const u8 = "out.png";
    var x0_path: ?[]const u8 = null;
    var prompt_arg: []const u8 = "Editorial architectural photography of a minimalist concrete pavilion in Munich at golden hour.";
    var neg_arg: []const u8 = "blurry text, misspelled letters, watermark, low resolution, artifacts";
    var steps: usize = 25;
    var width: usize = 1360;
    var height: usize = 768;
    var cfg_scale: f32 = 5.0;
    var seed: u64 = 42;
    var lora_path: ?[]const u8 = null;
    var precision: qi.Precision = .bf16;
    var aspect_bench: bool = false;

    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--model-root") and i + 1 < args.len) {
            i += 1;
            model_root = args[i];
        } else if (std.mem.eql(u8, args[i], "--vae-path") and i + 1 < args.len) {
            i += 1;
            vae_path = args[i];
        } else if (std.mem.eql(u8, args[i], "--verify-dit") and i + 1 < args.len) {
            i += 1;
            oracle_dir = args[i];
        } else if (std.mem.eql(u8, args[i], "--verify-te") and i + 1 < args.len) {
            i += 1;
            verify_te_dir = args[i];
        } else if (std.mem.eql(u8, args[i], "--verify-vae") and i + 1 < args.len) {
            i += 1;
            verify_vae_dir = args[i];
        } else if (std.mem.eql(u8, args[i], "--bench-dit")) {
            bench_dit = true;
        } else if (std.mem.eql(u8, args[i], "--verify-fp4")) {
            verify_fp4 = true;
        } else if (std.mem.eql(u8, args[i], "--generate")) {
            do_generate = true;
        } else if (std.mem.eql(u8, args[i], "--bench-corpus") and i + 1 < args.len) {
            i += 1;
            corpus_path = args[i];
        } else if (std.mem.eql(u8, args[i], "--aspect-bench")) {
            aspect_bench = true;
        } else if (std.mem.eql(u8, args[i], "--out-dir") and i + 1 < args.len) {
            i += 1;
            out_dir = args[i];
        } else if (std.mem.eql(u8, args[i], "--out") and i + 1 < args.len) {
            i += 1;
            out_png = args[i];
        } else if (std.mem.eql(u8, args[i], "--x0") and i + 1 < args.len) {
            i += 1;
            x0_path = args[i];
        } else if (std.mem.eql(u8, args[i], "--prompt") and i + 1 < args.len) {
            i += 1;
            prompt_arg = args[i];
        } else if (std.mem.eql(u8, args[i], "--neg") and i + 1 < args.len) {
            i += 1;
            neg_arg = args[i];
        } else if (std.mem.eql(u8, args[i], "--precision") and i + 1 < args.len) {
            i += 1;
            if (std.mem.eql(u8, args[i], "bf16")) precision = .bf16 else if (std.mem.eql(u8, args[i], "nvfp4-sel")) precision = .nvfp4_sel else if (std.mem.eql(u8, args[i], "nvfp4-hybrid")) precision = .nvfp4_hybrid else if (std.mem.eql(u8, args[i], "nvfp4")) precision = .nvfp4 else return error.InvalidPrecision;
        } else if (std.mem.eql(u8, args[i], "--steps") and i + 1 < args.len) {
            i += 1;
            steps = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--width") and i + 1 < args.len) {
            i += 1;
            width = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--height") and i + 1 < args.len) {
            i += 1;
            height = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--cfg") and i + 1 < args.len) {
            i += 1;
            cfg_scale = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, args[i], "--seed") and i + 1 < args.len) {
            i += 1;
            seed = try std.fmt.parseInt(u64, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--lora") and i + 1 < args.len) {
            i += 1;
            lora_path = args[i];
        }
    }

    var driver = try cuda.Driver.open();
    var ctx = try cuda.Context.init(&driver, 0);
    defer {
        ctx.synchronize() catch {};
        ctx.deinit();
        driver.close();
    }

    var dev_name: [256]u8 = undefined;
    std.debug.print("[tf-qwen-image] GPU: {s} (sm_{d}) precision={s}\n", .{ try ctx.name(&dev_name), try ctx.capability(), @tagName(precision) });

    if (verify_te_dir) |odir| {
        const te_dir = try std.fs.path.join(gpa, &.{ model_root, "text_encoder" });
        defer gpa.free(te_dir);
        const enc = try qi.Encoder.load(gpa, io, &ctx, te_dir);
        defer enc.deinit();
        const cond_prompt = "Editorial architectural photography of a minimalist concrete pavilion in Munich at golden hour, warm sunlight casting crisp geometric shadows. In the foreground stands a brushed stainless steel exhibition sign reading \"LAI SYSTEME \xC2\xB7 KI OHNE FILTER\" in sharp modern grotesque typography, photorealistic, 35mm lens, shallow depth of field.";
        const uncond_prompt = "blurry text, misspelled letters, watermark, low resolution, artifacts";
        const cond_ids_ref_raw = try readAllocExact(io, gpa, try std.fs.path.join(gpa, &.{ odir, "cond_ids.bin" }));
        defer gpa.free(cond_ids_ref_raw);
        const uncond_ids_ref_raw = try readAllocExact(io, gpa, try std.fs.path.join(gpa, &.{ odir, "uncond_ids.bin" }));
        defer gpa.free(uncond_ids_ref_raw);
        const cond_ids_ref: []align(1) const i32 = @alignCast(std.mem.bytesAsSlice(i32, cond_ids_ref_raw));
        const uncond_ids_ref: []align(1) const i32 = @alignCast(std.mem.bytesAsSlice(i32, uncond_ids_ref_raw));
        const got_c_ids = try enc.tokenizePrompt(gpa, cond_prompt);
        defer gpa.free(got_c_ids);
        const got_u_ids = try enc.tokenizePrompt(gpa, uncond_prompt);
        defer gpa.free(got_u_ids);
        var id_match = got_c_ids.len == cond_ids_ref.len and got_u_ids.len == uncond_ids_ref.len;
        if (id_match) {
            for (got_c_ids, cond_ids_ref) |a, b| if (a != b) {
                id_match = false;
                break;
            };
            for (got_u_ids, uncond_ids_ref) |a, b| if (a != b) {
                id_match = false;
                break;
            };
        }
        if (!id_match) return 4;
        const emb_c = try enc.encodePrompt(gpa, cond_prompt);
        defer gpa.free(emb_c);
        const emb_u = try enc.encodePrompt(gpa, uncond_prompt);
        defer gpa.free(emb_u);
        const cond_ref_raw = try readAllocExact(io, gpa, try std.fs.path.join(gpa, &.{ odir, "cond_emb.bin" }));
        defer gpa.free(cond_ref_raw);
        const uncond_ref_raw = try readAllocExact(io, gpa, try std.fs.path.join(gpa, &.{ odir, "uncond_emb.bin" }));
        defer gpa.free(uncond_ref_raw);
        const cond_ref: []align(1) const u16 = @alignCast(std.mem.bytesAsSlice(u16, cond_ref_raw));
        const uncond_ref: []align(1) const u16 = @alignCast(std.mem.bytesAsSlice(u16, uncond_ref_raw));
        const cf = try gpa.alloc(f32, emb_c.len);
        defer gpa.free(cf);
        const cr = try gpa.alloc(f32, emb_c.len);
        defer gpa.free(cr);
        for (emb_c, cond_ref, 0..) |a, b, idx| {
            cf[idx] = bf16ToF32(a);
            cr[idx] = bf16ToF32(b);
        }
        const uf = try gpa.alloc(f32, emb_u.len);
        defer gpa.free(uf);
        const ur = try gpa.alloc(f32, emb_u.len);
        defer gpa.free(ur);
        for (emb_u, uncond_ref, 0..) |a, b, idx| {
            uf[idx] = bf16ToF32(a);
            ur[idx] = bf16ToF32(b);
        }
        const cos_c = cosineSimF32(cf, cr);
        const cos_u = cosineSimF32(uf, ur);
        std.debug.print("[PARITY GATE 3 (TE)] cond cos={d:.6}, uncond cos={d:.6}\n", .{ cos_c, cos_u });
        if (cos_c < 0.9995 or cos_u < 0.9995) return 4;
        std.debug.print("PARITY GATE 3 PASSED!\n", .{});
        if (verify_vae_dir == null and oracle_dir == null and !bench_dit and !do_generate and corpus_path == null) return 0;
    }

    if (verify_vae_dir) |odir| {
        const vae = try qi.Vae.load(gpa, io, &ctx, vae_path);
        defer vae.deinit();
        const lat_raw = try readAllocExact(io, gpa, try std.fs.path.join(gpa, &.{ odir, "lat25_bf16.bin" }));
        defer gpa.free(lat_raw);
        const ref_rgb = try readAllocExact(io, gpa, try std.fs.path.join(gpa, &.{ odir, "vae_rgb_u8.bin" }));
        defer gpa.free(ref_rgb);
        var lat_dev = try cuda.DeviceBuffer.fromHost(&driver, lat_raw);
        defer lat_dev.free();
        const warm_rgb = try vae.decodeRgb(gpa, lat_dev.ptr, height / 16, width / 16);
        gpa.free(warm_rgb);
        const t_dec0 = qi.seconds();
        const got_rgb = try vae.decodeRgb(gpa, lat_dev.ptr, height / 16, width / 16);
        defer gpa.free(got_rgb);
        const dec_s = qi.seconds() - t_dec0;
        var sum_sq: f64 = 0.0;
        for (got_rgb, ref_rgb) |a, b| {
            const diff = @as(f64, @floatFromInt(a)) - @as(f64, @floatFromInt(b));
            sum_sq += diff * diff;
        }
        const mse = sum_sq / @as(f64, @floatFromInt(got_rgb.len));
        const psnr = if (mse > 0.0) 10.0 * @log10(255.0 * 255.0 / mse) else 99.0;
        std.debug.print("[PARITY GATE 4 (VAE)] decode_s={d:.3}s | PSNR={d:.2} dB\n", .{ dec_s, psnr });
        if (psnr < 45.0) return 5;
        std.debug.print("PARITY GATE 4 PASSED!\n", .{});
        if (oracle_dir == null and !bench_dit and !do_generate and corpus_path == null) return 0;
    }

    // End-to-End Full Pipeline Modes (--generate, --bench-corpus, --aspect-bench)
    if (do_generate or corpus_path != null or aspect_bench) {
        const mem0 = try ctx.memInfo();
        const te_dir = try std.fs.path.join(gpa, &.{ model_root, "text_encoder" });
        defer gpa.free(te_dir);
        const dit_dir = try std.fs.path.join(gpa, &.{ model_root, "dit" });
        defer gpa.free(dit_dir);

        const t_ld0 = qi.seconds();
        const enc = try qi.Encoder.load(gpa, io, &ctx, te_dir);
        defer enc.deinit();
        const t_ld_te = qi.seconds() - t_ld0;

        const t_ld1 = qi.seconds();
        const m = try qi.Model.load(gpa, io, &ctx, dit_dir, precision, lora_path, 1.0);
        defer m.deinit();
        const t_ld_dit = qi.seconds() - t_ld1;

        const t_ld2 = qi.seconds();
        const vae = try qi.Vae.load(gpa, io, &ctx, vae_path);
        defer vae.deinit();
        const t_ld_vae = qi.seconds() - t_ld2;

        const load_s = qi.seconds() - t_ld0;
        const w_gib = @as(f64, @floatFromInt(enc.bytes + m.w.bytes + vae.bytes)) / (1024.0 * 1024.0 * 1024.0);
        const mem_loaded = try ctx.memInfo();
        const used_delta_gib = (@as(f64, @floatFromInt(mem0.free)) - @as(f64, @floatFromInt(mem_loaded.free))) / (1024.0 * 1024.0 * 1024.0);
        std.debug.print("[E2E LOAD ({s})] total={d:.3}s (TE={d:.3}s DiT={d:.3}s VAE={d:.3}s) | weights={d:.2} GiB, cuda_alloc_delta={d:.2} GiB\n", .{
            @tagName(precision), load_s, t_ld_te, t_ld_dit, t_ld_vae, w_gib, used_delta_gib,
        });

        if (do_generate) {
            const res = try generateOne(gpa, io, &driver, enc, m, vae, prompt_arg, neg_arg, width, height, steps, cfg_scale, seed, x0_path, out_png);
            const cold_first_s = qi.seconds() - t_proc0;
            const mem_end = try ctx.memInfo();
            const peak_delta_gib = (@as(f64, @floatFromInt(mem0.free)) - @as(f64, @floatFromInt(mem_end.free))) / (1024.0 * 1024.0 * 1024.0);
            std.debug.print("[GENERATE] cold_start_to_png={d:.3}s | step={d:.3}s (te={d:.3}s dit={d:.3}s vae={d:.3}s) | peak_cuda_delta={d:.2} GiB -> {s}\n", .{
                cold_first_s, res.tot_s, res.te_s, res.dit_s, res.vae_s, peak_delta_gib, out_png,
            });
        }

        if (corpus_path) |cp| {
            const cbytes = try readAllocExact(io, gpa, cp);
            defer gpa.free(cbytes);
            const Doc = struct { prompts: []CorpusPrompt };
            const parsed = try std.json.parseFromSlice(Doc, gpa, cbytes, .{ .ignore_unknown_fields = true });
            defer parsed.deinit();

            // 1. Cold first image run (prompt 0 on cold engine, includes autotune on first shape)
            const p0 = parsed.value.prompts[0];
            const first_path = try std.fmt.allocPrint(gpa, "{s}/{s}.png", .{ out_dir, p0.id });
            defer gpa.free(first_path);
            const r_cold = try generateOne(gpa, io, &driver, enc, m, vae, p0.prompt, p0.negative_prompt, p0.width, p0.height, steps, cfg_scale, seed, x0_path, first_path);
            const cold_first_png = qi.seconds() - t_proc0;
            std.debug.print("[CORPUS COLD-FIRST] {s} ({d}x{d}): cold_start_to_png={d:.3}s (gen={d:.3}s: te={d:.3}s dit={d:.3}s vae={d:.3}s)\n", .{
                p0.id, p0.width, p0.height, cold_first_png, r_cold.tot_s, r_cold.te_s, r_cold.dit_s, r_cold.vae_s,
            });

            // Run corpus prompts across aspect switches, then clear TE cache on pass 2.
            var sum_te: f64 = 0;
            var sum_dit: f64 = 0;
            var sum_vae: f64 = 0;
            var sum_tot: f64 = 0;
            for (parsed.value.prompts) |pr| {
                const opath = try std.fmt.allocPrint(gpa, "{s}/{s}.png", .{ out_dir, pr.id });
                defer gpa.free(opath);
                const use_x0: ?[]const u8 = if (std.mem.eql(u8, pr.id, "t2i-de-typo")) x0_path else null;
                const r = try generateOne(gpa, io, &driver, enc, m, vae, pr.prompt, pr.negative_prompt, pr.width, pr.height, steps, cfg_scale, seed, use_x0, opath);
                std.debug.print("[CORPUS WARM] {s} ({d}x{d}): te={d:.3}s dit={d:.3}s vae={d:.3}s total={d:.3}s\n", .{
                    pr.id, pr.width, pr.height, r.te_s, r.dit_s, r.vae_s, r.tot_s,
                });
                sum_te += r.te_s;
                sum_dit += r.dit_s;
                sum_vae += r.vae_s;
                sum_tot += r.tot_s;
            }
            const np: f64 = @floatFromInt(parsed.value.prompts.len);
            const mem_end = try ctx.memInfo();
            const peak_delta_gib = (@as(f64, @floatFromInt(mem0.free)) - @as(f64, @floatFromInt(mem_end.free))) / (1024.0 * 1024.0 * 1024.0);
            std.debug.print("[CORPUS MEAN ({s}, steps={d}, cfg={d:.1})] mean_te={d:.3}s mean_dit={d:.3}s mean_vae={d:.3}s mean_total={d:.3}s | peak_cuda_delta={d:.2} GiB\n", .{
                @tagName(precision), steps, cfg_scale, sum_te / np, sum_dit / np, sum_vae / np, sum_tot / np, peak_delta_gib,
            });
        }

        if (aspect_bench) {
            const shapes = [_][2]usize{ .{ 1360, 768 }, .{ 1024, 1024 }, .{ 768, 1360 } };
            for (shapes) |sh| {
                const r = try generateOne(gpa, io, &driver, enc, m, vae, prompt_arg, neg_arg, sh[0], sh[1], steps, cfg_scale, seed, null, null);
                std.debug.print("[ASPECT SWITCH] {d}x{d}: te={d:.3}s dit={d:.3}s vae={d:.3}s total={d:.3}s\n", .{
                    sh[0], sh[1], r.te_s, r.dit_s, r.vae_s, r.tot_s,
                });
            }
        }
        return 0;
    }

    // Legacy DiT-only verify/bench
    const dit_dir = try std.fs.path.join(gpa, &.{ model_root, "dit" });
    defer gpa.free(dit_dir);
    const t_load0 = qi.seconds();
    const m = try qi.Model.load(gpa, io, &ctx, dit_dir, precision, lora_path, 1.0);
    defer m.deinit();
    const load_s = qi.seconds() - t_load0;
    std.debug.print("[tf-qwen-image] DiT loaded in {d:.3}s (weights={d:.2} GiB)\n", .{
        load_s, @as(f64, @floatFromInt(m.w.bytes)) / (1024.0 * 1024.0 * 1024.0),
    });

    if (oracle_dir) |odir| {
        const cond_raw = try readAllocExact(io, gpa, try std.fs.path.join(gpa, &.{ odir, "cond_emb.bin" }));
        defer gpa.free(cond_raw);
        const uncond_raw = try readAllocExact(io, gpa, try std.fs.path.join(gpa, &.{ odir, "uncond_emb.bin" }));
        defer gpa.free(uncond_raw);
        const x0_raw = try readAllocExact(io, gpa, try std.fs.path.join(gpa, &.{ odir, "x0_bf16.bin" }));
        defer gpa.free(x0_raw);
        const v0cfg_raw = try readAllocExact(io, gpa, try std.fs.path.join(gpa, &.{ odir, "v0_cfg_f32.bin" }));
        defer gpa.free(v0cfg_raw);
        const tsched_raw = try readAllocExact(io, gpa, try std.fs.path.join(gpa, &.{ odir, "t_sched_f32.bin" }));
        defer gpa.free(tsched_raw);

        const cond_emb: []align(1) const u16 = @alignCast(std.mem.bytesAsSlice(u16, cond_raw));
        const uncond_emb: []align(1) const u16 = @alignCast(std.mem.bytesAsSlice(u16, uncond_raw));
        const t_sched: []align(1) const f32 = @alignCast(std.mem.bytesAsSlice(f32, tsched_raw));
        const v0cfg_ref: []align(1) const f32 = @alignCast(std.mem.bytesAsSlice(f32, v0cfg_raw));

        const lh = height / 16;
        const lw = width / 16;
        const n_elem = 64 * lh * lw;
        const len_c = try m.computePrefixKv(cond_emb, true, lh, lw);
        const len_u = try m.computePrefixKv(uncond_emb, false, lh, lw);
        try m.prepareTargetRope(lh, lw, len_c, len_u);
        var x_dev = try cuda.DeviceBuffer.fromHost(&driver, x0_raw);
        defer x_dev.free();
        try m.forwardStep(x_dev.ptr, t_sched[0], lh, lw, len_c, len_u);
        try m.stream.synchronize();
        const vc_u16 = try gpa.alloc(u16, n_elem);
        defer gpa.free(vc_u16);
        const vu_u16 = try gpa.alloc(u16, n_elem);
        defer gpa.free(vu_u16);
        try cuda.memory.download(&driver, m.v_step_out.ptr, std.mem.sliceAsBytes(vc_u16));
        try cuda.memory.download(&driver, m.v_step_out.ptr + n_elem * 2, std.mem.sliceAsBytes(vu_u16));
        const vcfg_f32 = try gpa.alloc(f32, n_elem);
        defer gpa.free(vcfg_f32);
        for (0..n_elem) |idx| vcfg_f32[idx] = bf16ToF32(vu_u16[idx]) + 5.0 * (bf16ToF32(vc_u16[idx]) - bf16ToF32(vu_u16[idx]));
        const cos_cfg = cosineSimF32(vcfg_f32, v0cfg_ref);
        std.debug.print("[PARITY GATE ({s})] v0_cfg cos={d:.6}\n", .{ @tagName(precision), cos_cfg });
        const thresh: f64 = if (precision == .bf16) 0.9995 else 0.99;
        if (cos_cfg < thresh) return 2;
        std.debug.print("PARITY GATE PASSED!\n", .{});
    }
    return 0;
}
