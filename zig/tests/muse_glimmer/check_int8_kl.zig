//! Full-vocabulary FP64 logit KL divergence and top-1/top-5 probe for opt-in Metal 4 NAX INT8 EXL3 prefill.
const std = @import("std");
const mtl = @import("metal");
const mg = @import("muse_glimmer");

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

fn evalPrefillLogits(be: *mg.backend.Metal, ids: []const u32, out: []f32) !u32 {
    be.state.reset(0);
    var pos: usize = 0;
    while (pos < ids.len) {
        const chunk = @min(@as(usize, mg.backend.gpu_rows), ids.len - pos);
        const is_last = (pos + chunk == ids.len);
        try be.runTarget(&.{.{ .slot = 0, .rows = @intCast(chunk) }}, ids[pos .. pos + chunk], if (is_last) 1 else 0, null);
        be.state.advance(0, @intCast(chunk));
        pos += chunk;
    }
    @memcpy(out, be.scratch.logits.slice(f32, out.len));
    return be.scratch.tokens.slice(u32, 1)[0];
}

pub fn run(a: std.mem.Allocator, io: std.Io, dev: mtl.Device, be: *mg.backend.Metal) !void {
    const V = be.model.c.vocab;
    const saved_exl3 = be.exl3_gpu orelse return error.MissingExl3Gpu;
    var ex_i8 = try mg.exl3.Gpu.initWithOpts(a, dev, true);
    defer ex_i8.deinit();
    defer be.exl3_gpu = saved_exl3;
    if (ex_i8.nax_i8 == null) return error.Int8PrefillUnavailable;
    if (be.resident) |r| {
        r.add(ex_i8.pipes.lut);
        r.add(ex_i8.scratch);
        r.commit();
        r.requestResidency();
    }
    defer if (be.resident) |r| {
        r.remove(ex_i8.scratch);
        r.remove(ex_i8.pipes.lut);
        r.commit();
    };

    const ref_logits = try a.alloc(f32, V);
    defer a.free(ref_logits);
    const got_logits = try a.alloc(f32, V);
    defer a.free(got_logits);
    const tok_buf = try a.alloc(u32, 8192);
    defer a.free(tok_buf);

    // 10 diverse prompts across 256..8192 tokens with varied endings so predicted next tokens differ across cases.
    const cases = [_]struct { len: usize, seed: u64 }{
        .{ .len = 256, .seed = 101 },  .{ .len = 256, .seed = 202 },
        .{ .len = 512, .seed = 303 },  .{ .len = 512, .seed = 404 },
        .{ .len = 1024, .seed = 505 }, .{ .len = 1024, .seed = 606 },
        .{ .len = 2048, .seed = 707 }, .{ .len = 2048, .seed = 808 },
        .{ .len = 4096, .seed = 909 }, .{ .len = 8192, .seed = 1010 },
    };
    const head_toks = [_]u32{ 200000, 200022, 1556, 200023 };

    var t1_hits: usize = 0;
    var t5_hits: usize = 0;
    var kl_sum: f64 = 0;
    var kl_max: f64 = 0;
    var cos_min: f64 = 1.0;

    for (cases) |cs| {
        var prng = std.Random.DefaultPrng.init(cs.seed);
        const rng = prng.random();
        const ids = tok_buf[0..cs.len];
        @memcpy(ids[0..head_toks.len], &head_toks);
        for (head_toks.len..cs.len) |i| {
            // Common vocabulary band [300..15000] ending mid-sequence yields varied next-token distributions.
            ids[i] = 300 + rng.uintLessThan(u32, 14700);
        }

        be.exl3_gpu = saved_exl3;
        const tf0 = std.Io.Clock.awake.now(io);
        const ref_id = try evalPrefillLogits(be, ids, ref_logits);
        const tf1 = std.Io.Clock.awake.now(io);

        be.exl3_gpu = ex_i8;
        const ti0 = std.Io.Clock.awake.now(io);
        const got_id = try evalPrefillLogits(be, ids, got_logits);
        const ti1 = std.Io.Clock.awake.now(io);
        be.exl3_gpu = saved_exl3;

        var max_r: f64 = -std.math.inf(f64);
        var max_g: f64 = -std.math.inf(f64);
        for (ref_logits, got_logits) |r, g| {
            if (r > max_r) max_r = r;
            if (g > max_g) max_g = g;
        }
        var z_r: f64 = 0;
        var z_g: f64 = 0;
        var dot: f64 = 0;
        var nr: f64 = 0;
        var ng: f64 = 0;
        for (ref_logits, got_logits) |r, g| {
            z_r += @exp(@as(f64, r) - max_r);
            z_g += @exp(@as(f64, g) - max_g);
            dot += @as(f64, r) * @as(f64, g);
            nr += @as(f64, r) * @as(f64, r);
            ng += @as(f64, g) * @as(f64, g);
        }
        const lzr = @log(z_r);
        const lzg = @log(z_g);
        var kl: f64 = 0;
        for (ref_logits, got_logits) |r, g| {
            const log_p = (@as(f64, r) - max_r) - lzr;
            const log_q = (@as(f64, g) - max_g) - lzg;
            const p = @exp(log_p);
            if (p > 0) kl += p * (log_p - log_q);
        }
        var top_ids: [5]u32 = undefined;
        var top_vals: [5]f32 = undefined;
        topK(got_logits, 5, &top_ids, &top_vals);
        const t1 = (ref_id == got_id);
        const t5 = for (top_ids) |id| {
            if (id == ref_id) break true;
        } else false;
        const cos = dot / (@sqrt(nr) * @sqrt(ng));
        if (t1) t1_hits += 1;
        if (t5) t5_hits += 1;
        kl_sum += kl;
        if (kl > kl_max) kl_max = kl;
        if (cos < cos_min) cos_min = cos;

        const fp16_ms = @as(f64, @floatFromInt(tf1.nanoseconds - tf0.nanoseconds)) / 1e6;
        const int8_ms = @as(f64, @floatFromInt(ti1.nanoseconds - ti0.nanoseconds)) / 1e6;
        std.debug.print("KL len={d:4} seed={d:4}: KL={d:.5} cos={d:.6} top1={} top5={} (ref={d} got={d}) | fp16={d:.1}ms int8={d:.1}ms ({d:.2}x)\n", .{
            cs.len, cs.seed, kl, cos, t1, t5, ref_id, got_id, fp16_ms, int8_ms, fp16_ms / int8_ms,
        });
    }
    std.debug.print("INT8_KL_SUMMARY: cases={d} top1={d}/{d} top5={d}/{d} mean_KL={d:.5} max_KL={d:.5} min_cos={d:.6}\n", .{
        cases.len, t1_hits, cases.len, t5_hits, cases.len, kl_sum / @as(f64, @floatFromInt(cases.len)), kl_max, cos_min,
    });
}
