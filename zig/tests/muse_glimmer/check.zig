//! Live Metal 4 parity check, DFlash-2 acceptance/losslessness check, and throughput benchmark for Muse Glimmer 1.5.
const std = @import("std");
const mtl = @import("metal");
const mg = @import("muse_glimmer");
const metallib_mod = @import("muse_glimmer_metallib");

fn topK(logits: []const f32, k: usize, out_ids: []u32, out_vals: []f32) void {
    for (0..k) |i| {
        out_ids[i] = 0;
        out_vals[i] = -std.math.inf(f32);
    }
    for (logits, 0..) |v, idx| {
        if (v > out_vals[k - 1]) {
            var pos: usize = k - 1;
            while (pos > 0 and v > out_vals[pos - 1]) : (pos -= 1) {
                out_vals[pos] = out_vals[pos - 1];
                out_ids[pos] = out_ids[pos - 1];
            }
            out_vals[pos] = v;
            out_ids[pos] = @intCast(idx);
        }
    }
}

fn bf16ToF32(u: u16) f32 {
    return @bitCast(@as(u32, u) << 16);
}

fn readNpyF32(a: std.mem.Allocator, io: std.Io, path: []const u8) ![]f32 {
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(64 * 1024 * 1024));
    defer a.free(raw);
    if (raw.len < 12 or !std.mem.eql(u8, raw[0..6], "\x93NUMPY")) return error.BadNpy;
    const hdr_len: usize = if (raw[6] == 1)
        std.mem.readInt(u16, raw[8..10], .little)
    else
        std.mem.readInt(u32, raw[8..12], .little);
    const data_off: usize = (if (raw[6] == 1) @as(usize, 10) else @as(usize, 12)) + hdr_len;
    const payload = raw[data_off..];
    if (payload.len % 4 != 0) return error.BadNpy;
    const out = try a.alloc(f32, payload.len / 4);
    for (out, 0..) |*dst, i| {
        dst.* = @bitCast(std.mem.readInt(u32, payload[i * 4 ..][0..4], .little));
    }
    return out;
}

pub fn main(init: std.process.Init) !void {
    const a = init.gpa;
    const io = init.io;
    var args_it = try init.minimal.args.iterateAllocator(a);
    defer args_it.deinit();
    _ = args_it.next();
    const dir = args_it.next() orelse return error.MissingModelDir;
    const draft_arg: ?[]const u8 = args_it.next();
    const vision_only = if (draft_arg) |d| std.mem.eql(u8, d, "--vision-only") else false;
    const int8_kl = if (draft_arg) |d| std.mem.eql(u8, d, "--int8-kl") else false;
    const draft_dir: ?[]const u8 = if (draft_arg) |d| (if (vision_only or int8_kl) null else d) else null;
    const oracle_dir: ?[]const u8 = args_it.next();

    const pool = mtl.objc.Pool.push();
    defer pool.pop();

    const dev = try mtl.Device.init();
    defer dev.deinit();
    const q = dev.queue4() catch try dev.queue();
    defer q.deinit();
    const lib = try mtl.Library.fromBytes(dev, metallib_mod.bytes);
    defer lib.deinit();
    var k = try mg.kernels.Kernels.init(dev, lib);
    defer k.deinit();

    var t0 = std.Io.Clock.awake.now(io);
    const load_vision = vision_only or (oracle_dir != null);
    var shards = try mg.shards.Shards.openOpts(a, io, dev, dir, load_vision);
    defer shards.deinit();

    if (load_vision) {
        const vcfg = (try mg.vision_config.VisionConfig.loadFromDir(a, io, dir)) orelse return error.NoVisionConfig;
        var vt = try mg.vision.VisionTower.init(a, dev, lib, shards.source(), vcfg);
        defer vt.deinit();
        const t_vload = std.Io.Clock.awake.now(io);
        std.debug.print("Loaded vision tower ({d} layers, D={d}) in {d:.1} ms\n", .{
            vcfg.num_hidden_layers,
            vcfg.hidden_size,
            @as(f64, @floatFromInt(t_vload.nanoseconds - t0.nanoseconds)) / 1e6,
        });

        const odir = oracle_dir orelse return error.MissingOracleDir;
        const patches_path = try std.fs.path.join(a, &.{ odir, "vis_oracle_patches.npy" });
        defer a.free(patches_path);
        const emb_path = try std.fs.path.join(a, &.{ odir, "vis_oracle_emb.npy" });
        defer a.free(emb_path);

        const patches = try readNpyF32(a, io, patches_path);
        defer a.free(patches);
        const ref_emb = try readNpyF32(a, io, emb_path);
        defer a.free(ref_emb);

        const gh: u32 = 8;
        const gw: u32 = 16;
        const n_tok: u32 = (gh / 2) * (gw / 2); // 32
        const H_txt = vcfg.text_hidden_size; // 6656
        const out_buf = try dev.buffer(@as(usize, n_tok) * H_txt * 2, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
        defer out_buf.deinit();

        const tv0 = std.Io.Clock.awake.now(io);
        const got_tok = try vt.encode(q, &k, patches, gh, gw, 1, .{ .buf = out_buf });
        const tv1 = std.Io.Clock.awake.now(io);
        const vis_ms = @as(f64, @floatFromInt(tv1.nanoseconds - tv0.nanoseconds)) / 1e6;

        const got_u16 = out_buf.slice(u16, @as(usize, got_tok) * H_txt);
        var max_diff: f32 = 0.0;
        var sum_abs: f64 = 0.0;
        var dot_ab: f64 = 0.0;
        var norm_a: f64 = 0.0;
        var norm_b: f64 = 0.0;
        for (0..ref_emb.len) |i| {
            const g = bf16ToF32(got_u16[i]);
            const r = ref_emb[i];
            const d = @abs(g - r);
            if (d > max_diff) max_diff = d;
            sum_abs += d;
            dot_ab += @as(f64, g) * @as(f64, r);
            norm_a += @as(f64, g) * @as(f64, g);
            norm_b += @as(f64, r) * @as(f64, r);
        }
        const cos_sim = dot_ab / (@sqrt(norm_a) * @sqrt(norm_b));
        std.debug.print("Vision oracle parity ({d}x{d} -> {d} tok) in {d:.2} ms | max_abs_diff={d:.5}, mean_abs_diff={d:.6}, cos_sim={d:.7}\n", .{
            gh,
            gw,
            got_tok,
            vis_ms,
            max_diff,
            sum_abs / @as(f64, @floatFromInt(ref_emb.len)),
            cos_sim,
        });
        std.debug.print("  Metal emb[0, :8]: ", .{});
        for (0..8) |j| std.debug.print("{d:.5} ", .{bf16ToF32(got_u16[j])});
        std.debug.print("\n  Ref   emb[0, :8]: ", .{});
        for (0..8) |j| std.debug.print("{d:.5} ", .{ref_emb[j]});
        std.debug.print("\n", .{});
        for (0..got_tok) |t| {
            var td: f32 = 0.0;
            var tc: f64 = 0.0;
            var ta: f64 = 0.0;
            var tb: f64 = 0.0;
            for (0..H_txt) |d| {
                const g = bf16ToF32(got_u16[t * H_txt + d]);
                const r = ref_emb[t * H_txt + d];
                td = @max(td, @abs(g - r));
                tc += @as(f64, g) * @as(f64, r);
                ta += @as(f64, g) * @as(f64, g);
                tb += @as(f64, r) * @as(f64, r);
            }
            if (td > 0.5 or t < 4 or t >= got_tok - 2) {
                std.debug.print("  tok {d:2}: max_diff={d:.4} cos={d:.6}\n", .{ t, td, tc / (@sqrt(ta) * @sqrt(tb)) });
            }
        }

        // Also test pool_factor=2 (video compression 4x) and media.prepareImage on test_shapes.png!
        const vid_got = try vt.encode(q, &k, patches, gh, gw, 2, .{ .buf = out_buf });
        std.debug.print("Vision video pool_factor=2 ({d}x{d} -> {d} tok) OK! emb[0,0]={d:.5}\n", .{
            gh, gw, vid_got, bf16ToF32(got_u16[0]),
        });

        const png_path = try std.fs.path.join(a, &.{ odir, "test_shapes.png" });
        defer a.free(png_path);
        if (std.Io.Dir.cwd().readFileAlloc(io, png_path, a, .limited(8 * 1024 * 1024))) |png_bytes| {
            defer a.free(png_bytes);
            const prep = try mg.media.prepareImage(io, a, &vcfg, png_bytes, 4096);
            defer a.free(prep.pixels);
            var pmax: f32 = 0.0;
            for (0..@min(prep.pixels.len, patches.len)) |i| {
                pmax = @max(pmax, @abs(prep.pixels[i] - patches[i]));
            }
            std.debug.print("media.prepareImage(test_shapes.png): gh={d}, gw={d}, tok={d}, len={d}, max_patch_diff={d:.6}\n", .{
                prep.gh, prep.gw, prep.tokens, prep.pixels.len, pmax,
            });
        } else |_| {}

        if (vision_only) return;
    }

    var model = try mg.weights.Model.load(a, shards.cfg, shards.source());
    defer model.deinit();

    var drafter: ?*mg.dflash2.Drafter = null;
    if (draft_dir) |dd| {
        const ring_size = mg.state.State.ringSizeFor(model.c, mg.backend.gpu_rows);
        drafter = try mg.dflash2.Drafter.init(a, io, dev, q, lib, model.c, model.lm_head, dd, 2, mg.backend.gpu_rows, ring_size);
    }
    defer if (drafter) |dr| dr.deinit();

    const t_load = std.Io.Clock.awake.now(io);
    const load_ms = @as(f64, @floatFromInt(t_load.nanoseconds - t0.nanoseconds)) / 1e6;

    var src_bufs: std.ArrayList(mtl.Buffer) = .empty;
    defer src_bufs.deinit(a);
    try shards.buffers(&src_bufs, a);

    const be = try mg.backend.Metal.init(a, &model, drafter, null, dev, q, &k, 2, 16384, src_bufs.items);
    defer be.deinit();

    std.debug.print("Loaded {s} in {d:.1} ms (mapped {d:.2} GiB, {d} layers, drafter={s})\n", .{
        dir,
        load_ms,
        @as(f64, @floatFromInt(shards.totalMappedBytes())) / (1 << 30),
        model.c.layers,
        draft_dir orelse "none",
    });

    if (int8_kl) {
        try @import("check_int8_kl.zig").run(a, io, dev, be);
        return;
    }

    const prompt = [_]u32{ 200000, 200022, 1556, 200023, 3668, 373, 220, 30, 584, 220, 30, 43, 37081, 517, 1910, 290, 1416, 26, 200008, 200022, 140680 };

    // 0. Kernel-level exactness: 64x64 & 128x128 NAX prefill (dense & gu_swiglu) vs ks8 on rows=130.
    if (!model.has_exl3 and k.nax_ks8_n16_bf16 != null and k.nax_64_bf16 != null and k.nax_128x128_bf16 != null and
        k.nax_ks8_n16_gu_swiglu != null and k.nax_64x64_gu_swiglu != null and k.nax_128x128_gu_swiglu != null)
    {
        const sc = &be.scratch;
        const lay0 = &model.layers[0];
        const H = model.c.hidden;
        const I = model.c.intermediate;
        const R: u32 = 130;
        const x_u16 = sc.x.slice(u16, @as(usize, R) * H);
        for (x_u16, 0..) |*dst, idx| {
            const f: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(idx % 97)) - 48)) * 0.02;
            dst.* = @truncate(@as(u32, @bitCast(f)) >> 16);
        }
        const runOne = struct {
            fn dense(q_in: mtl.Queue, p: mtl.Pipeline, x_r: mg.kernels.Ref, w_r: mg.kernels.Ref, y_r: mg.kernels.Ref, da: mg.kernels.DenseArgs, g: mtl.Size, tg: mtl.Size) void {
                const pl = mtl.objc.Pool.push();
                defer pl.pop();
                const cb = q_in.commandBufferUnretained();
                const e = cb.compute(.serial);
                e.setPipeline(p);
                e.setBuffer(x_r.buf, x_r.off, 0);
                e.setBuffer(w_r.buf, w_r.off, 1);
                e.setBuffer(y_r.buf, y_r.off, 2);
                e.setValue(da, 3);
                e.dispatchGroups(g, tg);
                e.end();
                cb.commit();
                cb.wait();
            }
            fn gu(q_in: mtl.Queue, p: mtl.Pipeline, x_r: mg.kernels.Ref, wg_r: mg.kernels.Ref, wu_r: mg.kernels.Ref, act_r: mg.kernels.Ref, da: mg.kernels.DenseArgs, g: mtl.Size, tg: mtl.Size) void {
                const pl = mtl.objc.Pool.push();
                defer pl.pop();
                const cb = q_in.commandBufferUnretained();
                const e = cb.compute(.serial);
                e.setPipeline(p);
                e.setBuffer(x_r.buf, x_r.off, 0);
                e.setBuffer(wg_r.buf, wg_r.off, 1);
                e.setBuffer(wu_r.buf, wu_r.off, 2);
                e.setBuffer(act_r.buf, act_r.off, 3);
                e.setValue(da, 4);
                e.dispatchGroups(g, tg);
                e.end();
                cb.commit();
                cb.wait();
            }
            fn maxDiff(ref: []const u16, got: []const u16) f32 {
                var md: f32 = 0;
                for (ref, got) |a_u, b_u| {
                    const d = @abs(bf16ToF32(a_u) - bf16ToF32(b_u));
                    if (d > md) md = d;
                }
                return md;
            }
        };
        const da_o = mg.kernels.DenseArgs{ .K = H, .N = model.c.qDim(), .rows = R, .x_stride = H, .y_stride = model.c.qDim() };
        const Q = model.c.qDim();
        runOne.dense(q, k.nax_ks8_n16_bf16.?, sc.ref("x"), lay0.q_proj.bf16, sc.ref("q"), da_o, mtl.Size.of(Q / 16, (R + 15) / 16, 1), mtl.Size.of(256, 1, 1));
        runOne.dense(q, k.nax_64_bf16.?, sc.ref("x"), lay0.q_proj.bf16, sc.ref("g"), da_o, mtl.Size.of((Q + 63) / 64, (R + 63) / 64, 1), mtl.Size.of(128, 1, 1));
        runOne.dense(q, k.nax_128x128_bf16.?, sc.ref("x"), lay0.q_proj.bf16, sc.ref("attn_out"), da_o, mtl.Size.of((Q + 127) / 128, (R + 127) / 128, 1), mtl.Size.of(256, 1, 1));
        const q_ref = sc.q.slice(u16, @as(usize, R) * Q);
        const q_64 = sc.g.slice(u16, @as(usize, R) * Q);
        const q_128 = sc.attn_out.slice(u16, @as(usize, R) * Q);
        const d_64 = runOne.maxDiff(q_ref, q_64);
        const d_128 = runOne.maxDiff(q_ref, q_128);
        std.debug.print("PARITY dense (rows=130): 64x64 max_diff={d:.5} | 128x128 max_diff={d:.5} (row0: ref={d:.4} 64={d:.4} 128={d:.4} | row129: ref={d:.4} 128={d:.4})\n", .{
            d_64,
            d_128,
            bf16ToF32(q_ref[0]),
            bf16ToF32(q_64[0]),
            bf16ToF32(q_128[0]),
            bf16ToF32(q_ref[129 * Q]),
            bf16ToF32(q_128[129 * Q]),
        });
        if (d_64 > 0.02 or d_128 > 0.02) return error.DenseParityFailed;

        const da_gu = mg.kernels.DenseArgs{ .K = H, .N = I, .rows = R, .x_stride = H, .y_stride = I };
        runOne.gu(q, k.nax_ks8_n16_gu_swiglu.?, sc.ref("x"), lay0.mlp_gate.bf16, lay0.mlp_up.bf16, sc.ref("mlp_gate"), da_gu, mtl.Size.of(I / 16, (R + 15) / 16, 1), mtl.Size.of(256, 1, 1));
        runOne.gu(q, k.nax_64x64_gu_swiglu.?, sc.ref("x"), lay0.mlp_gate.bf16, lay0.mlp_up.bf16, sc.ref("mlp_up"), da_gu, mtl.Size.of((I + 63) / 64, (R + 63) / 64, 1), mtl.Size.of(128, 1, 1));
        runOne.gu(q, k.nax_128x128_gu_swiglu.?, sc.ref("x"), lay0.mlp_gate.bf16, lay0.mlp_up.bf16, sc.ref("mlp_act"), da_gu, mtl.Size.of((I + 127) / 128, (R + 127) / 128, 1), mtl.Size.of(256, 1, 1));
        const g_ref = sc.mlp_gate.slice(u16, @as(usize, R) * I);
        const g_64 = sc.mlp_up.slice(u16, @as(usize, R) * I);
        const g_128 = sc.mlp_act.slice(u16, @as(usize, R) * I);
        const gu_64 = runOne.maxDiff(g_ref, g_64);
        const gu_128 = runOne.maxDiff(g_ref, g_128);
        std.debug.print("PARITY gu_swiglu (rows=130): 64x64 max_diff={d:.5} | 128x128 max_diff={d:.5} (row0: ref={d:.4} 64={d:.4} 128={d:.4} | row129: ref={d:.4} 128={d:.4})\n", .{
            gu_64,
            gu_128,
            bf16ToF32(g_ref[0]),
            bf16ToF32(g_64[0]),
            bf16ToF32(g_128[0]),
            bf16ToF32(g_ref[129 * I]),
            bf16ToF32(g_128[129 * I]),
        });
        if (gu_64 > 0.02 or gu_128 > 0.02) return error.GuSwigluParityFailed;
    }

    // 1. Plain greedy reference (64 tokens)
    be.state.reset(0);
    be.drafter = null;
    t0 = std.Io.Clock.awake.now(io);
    try be.runTarget(&.{.{ .slot = 0, .rows = prompt.len }}, &prompt, 1, null);
    const t1 = std.Io.Clock.awake.now(io);
    be.state.advance(0, prompt.len);

    const logits = be.scratch.logits.slice(f32, model.c.vocab);
    const argmax_tok = be.scratch.tokens.slice(u32, 1)[0];
    var top_ids: [5]u32 = undefined;
    var top_vals: [5]f32 = undefined;
    topK(logits, 5, &top_ids, &top_vals);
    std.debug.print("Prompt ({d} tok) in {d:.2} ms | gpu_argmax={d} (#0 logit={d:.5})\n", .{
        prompt.len,
        @as(f64, @floatFromInt(t1.nanoseconds - t0.nanoseconds)) / 1e6,
        argmax_tok,
        top_vals[0],
    });

    var plain_gen: [64]u32 = undefined;
    plain_gen[0] = argmax_tok;
    const td0 = std.Io.Clock.awake.now(io);
    for (1..plain_gen.len) |step| {
        try be.runTarget(&.{.{ .slot = 0, .rows = 1 }}, &.{plain_gen[step - 1]}, 1, null);
        be.state.advance(0, 1);
        plain_gen[step] = be.scratch.tokens.slice(u32, 1)[0];
    }
    const td1 = std.Io.Clock.awake.now(io);
    const plain_s = @as(f64, @floatFromInt(td1.nanoseconds - td0.nanoseconds)) / 1e9;
    std.debug.print("Plain greedy 63 tok in {d:.3} s ({d:.2} tok/s)\n", .{ plain_s, 63.0 / plain_s });

    // 2. DFlash-2 speculative decode test (64 tokens, verifying 100% match vs plain greedy!)
    if (drafter) |dr| {
        be.drafter = dr;
        be.state.reset(0);
        try be.runTarget(&.{.{ .slot = 0, .rows = prompt.len }}, &prompt, 1, null);
        be.state.advance(0, prompt.len);
        var spec_gen: [64]u32 = undefined;
        spec_gen[0] = be.scratch.tokens.slice(u32, 1)[0];
        var produced: usize = 1;
        var rounds: usize = 0;
        var total_draft_ms: f64 = 0;
        var total_verify_ms: f64 = 0;
        const B: usize = dr.c.block_size;
        var drafts: [16]u32 = undefined;
        var block_ids: [16]u32 = undefined;

        const ts0 = std.Io.Clock.awake.now(io);
        while (produced < spec_gen.len) {
            const anchor = spec_gen[produced - 1];
            const pos0 = be.state.streams[0].pos;
            const d_t0 = std.Io.Clock.awake.now(io);
            try be.runDraft(0, anchor, pos0, drafts[0 .. B - 1]);
            const d_t1 = std.Io.Clock.awake.now(io);
            total_draft_ms += @as(f64, @floatFromInt(d_t1.nanoseconds - d_t0.nanoseconds)) / 1e6;

            block_ids[0] = anchor;
            @memcpy(block_ids[1..B], drafts[0 .. B - 1]);

            const v_t0 = std.Io.Clock.awake.now(io);
            try be.runTarget(&.{.{ .slot = 0, .rows = @intCast(B) }}, block_ids[0..B], @intCast(B), null);
            const v_t1 = std.Io.Clock.awake.now(io);
            total_verify_ms += @as(f64, @floatFromInt(v_t1.nanoseconds - v_t0.nanoseconds)) / 1e6;

            const verified = be.scratch.tokens.slice(u32, B);
            var accepted: usize = 0;
            while (accepted < B - 1 and verified[accepted] == drafts[accepted]) : (accepted += 1) {}
            // Keep accepted drafts + 1 bonus token from verified[accepted]
            const step_tokens = accepted + 1;
            be.state.advance(0, @intCast(step_tokens));
            for (0..step_tokens) |j| {
                if (produced < spec_gen.len) {
                    spec_gen[produced] = verified[j];
                    produced += 1;
                }
            }
            rounds += 1;
        }
        const ts1 = std.Io.Clock.awake.now(io);
        const spec_s = @as(f64, @floatFromInt(ts1.nanoseconds - ts0.nanoseconds)) / 1e9;

        var mismatches: usize = 0;
        for (0..spec_gen.len) |i| {
            if (spec_gen[i] != plain_gen[i]) {
                if (mismatches < 5) std.debug.print("  MISMATCH at pos {d}: plain={d} spec={d}\n", .{ i, plain_gen[i], spec_gen[i] });
                mismatches += 1;
            }
        }
        std.debug.print("DFlash-2 spec (Q8_g64) 63 tok in {d:.3} s ({d:.2} tok/s, {d:.2}x speedup) | rounds={d}, avg_accept={d:.2} tok/round | avg draft={d:.1} ms, verify={d:.1} ms | mismatches={d}/{d}\n", .{
            spec_s,
            63.0 / spec_s,
            plain_s / spec_s,
            rounds,
            63.0 / @as(f64, @floatFromInt(rounds)),
            total_draft_ms / @as(f64, @floatFromInt(rounds)),
            total_verify_ms / @as(f64, @floatFromInt(rounds)),
            mismatches,
            spec_gen.len,
        });
    }

    // 3. Long-context prefill throughput benchmark (2048 & 12288 tokens)
    {
        const p_lens = [_]u32{ 2048, 12288 };
        const buf_ids = try a.alloc(u32, 12288);
        defer a.free(buf_ids);
        for (buf_ids, 0..) |*id, i| id.* = prompt[i % prompt.len];
        for (p_lens) |plen| {
            be.state.reset(0);
            const tp0 = std.Io.Clock.awake.now(io);
            var pos: u32 = 0;
            while (pos < plen) {
                const chunk = @min(mg.backend.gpu_rows, plen - pos);
                const end = pos + chunk;
                const is_last = (end == plen);
                const update_dr = if (be.drafter) |dr| (end + dr.c.sliding_window > plen) else false;
                try be.runTargetOpts(&.{.{ .slot = 0, .rows = chunk }}, buf_ids[pos..end], if (is_last) 1 else 0, null, update_dr);
                be.state.advance(0, chunk);
                pos = end;
            }
            const tp1 = std.Io.Clock.awake.now(io);
            const ps = @as(f64, @floatFromInt(tp1.nanoseconds - tp0.nanoseconds)) / 1e9;
            std.debug.print("Prefill {d} tok (drafter={s}) in {d:.3} s ({d:.1} tok/s) | argmax={d}\n", .{
                plen,
                if (be.drafter != null) "on" else "off",
                ps,
                @as(f64, @floatFromInt(plen)) / ps,
                be.scratch.tokens.slice(u32, 1)[0],
            });
        }

        // 4. Long-context 16-row verify + DFlash-2 draft @ 12K ctx + 2-stream 32-row shared-W check.
        {
            var block16: [16]u32 = undefined;
            for (&block16, 0..) |*b, i| b.* = prompt[i % prompt.len];
            var ref16: [16]u32 = undefined;
            const tv12_0 = std.Io.Clock.awake.now(io);
            for (0..5) |_| {
                try be.runTarget(&.{.{ .slot = 0, .rows = 16 }}, &block16, 16, null);
            }
            const tv12_1 = std.Io.Clock.awake.now(io);
            @memcpy(&ref16, be.scratch.tokens.slice(u32, 16));
            const ms_12k = @as(f64, @floatFromInt(tv12_1.nanoseconds - tv12_0.nanoseconds)) / 1e6 / 5.0;
            var draft_12k_ms: f64 = 0;
            if (be.drafter != null) {
                var d15: [15]u32 = undefined;
                const td12_0 = std.Io.Clock.awake.now(io);
                for (0..5) |_| try be.runDraft(0, block16[0], 12288, &d15);
                const td12_1 = std.Io.Clock.awake.now(io);
                draft_12k_ms = @as(f64, @floatFromInt(td12_1.nanoseconds - td12_0.nanoseconds)) / 1e6 / 5.0;
            }
            std.debug.print("Verify 16-row @ 12K ctx: {d:.2} ms | Draft @ 12K ctx: {d:.2} ms\n", .{ ms_12k, draft_12k_ms });

            // 2-stream 32-row shared-W verify parity & speed check (both slots at prompt=21)
            be.state.reset(0);
            be.state.reset(1);
            try be.runTarget(&.{.{ .slot = 0, .rows = prompt.len }}, &prompt, 1, null);
            be.state.advance(0, prompt.len);
            try be.runTarget(&.{.{ .slot = 1, .rows = prompt.len }}, &prompt, 1, null);
            be.state.advance(1, prompt.len);

            try be.runTarget(&.{.{ .slot = 0, .rows = 16 }}, &block16, 16, null);
            @memcpy(&ref16, be.scratch.tokens.slice(u32, 16));

            var block32: [32]u32 = undefined;
            @memcpy(block32[0..16], &block16);
            @memcpy(block32[16..32], &block16);
            const t2s_0 = std.Io.Clock.awake.now(io);
            for (0..5) |_| {
                try be.runTarget(&.{ .{ .slot = 0, .rows = 16 }, .{ .slot = 1, .rows = 16 } }, &block32, 32, null);
            }
            const t2s_1 = std.Io.Clock.awake.now(io);
            const ms_2s = @as(f64, @floatFromInt(t2s_1.nanoseconds - t2s_0.nanoseconds)) / 1e6 / 5.0;
            const got32 = be.scratch.tokens.slice(u32, 32);
            var mm32: usize = 0;
            for (0..16) |i| {
                if (got32[i] != ref16[i] or got32[16 + i] != ref16[i]) mm32 += 1;
            }
            std.debug.print("2-stream 32-row shared-W verify: {d:.2} ms (mismatches={d}/16 vs 1-stream)\n", .{ ms_2s, mm32 });
            if (mm32 != 0) return error.TwoStreamParityFailed;
        }
    }
}
