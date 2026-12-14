//! Metal GPU verification of Qwen27 BF16 top-k + binary64 keyed sampler vs host lanes.sampling_row.draw.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const lanes = tf.lanes;
const q = tf.qwen27;
const gpu_draw = q.gpu_draw;

const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;

fn bf16(x: f32) u16 {
    return @intCast(@as(u32, @bitCast(x)) >> 16);
}

fn fillRow(rng: *std.Random.DefaultPrng, out: []u16, mode: usize) void {
    const r = rng.random();
    for (out, 0..) |*w, i| {
        w.* = switch (mode) {
            0 => bf16(@as(f32, @floatFromInt(@as(i32, @intCast((i * 37) % 257)) - 128)) / 8.0),
            1 => bf16(0.5 + @as(f32, @floatFromInt(r.uintLessThan(u8, 4))) * 0.25), // heavy ties
            2 => if (i % 256 == 0) bf16(12.0 - @as(f32, @floatFromInt(i / 256)) * 0.0625) else bf16(-8.0), // all top on lane 0
            3 => switch (r.uintLessThan(u8, 6)) {
                0 => 0x0000, // +0
                1 => 0x8000, // -0
                2 => bf16(-15.5),
                else => bf16((@as(f32, @floatFromInt(r.int(i16))) / 2048.0)),
            },
            else => bf16((@as(f32, @floatFromInt(r.int(i16))) / 1024.0)),
        };
    }
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var ops = try gpu_draw.Ops.init(device, 16);
    defer ops.deinit();
    var tree_ops = try tf.tree_round_gpu.Ops.init(device);
    defer tree_ops.deinit();

    var rng = std.Random.DefaultPrng.init(0x27_3119_5eed);
    const vocabs = [_]u32{ 17, 64, 4099, 32771, 248320 };
    const top_ks = [_]u32{ 1, 2, 5, 20, 40, 64 };
    const top_ps = [_]f64{ 0.5, 0.9, 0.95, 1.0 };
    const min_ps = [_]f64{ 0.0, 0.05, 0.2 };
    const temps = [_]f64{ 0.1, 0.7, 1.0, 1.5 };

    var total_checked: usize = 0;
    const max_v: usize = 248320;
    const batch: usize = 8;
    const logits_buf = try device.buffer(batch * max_v * 2, opts);
    defer logits_buf.deinit();
    const picks_buf = try device.buffer(batch * @sizeOf(gpu_draw.Pick), opts);
    defer picks_buf.deinit();

    for (vocabs) |vocab| {
        const words = logits_buf.slice(u16, batch * vocab);
        for (0..batch) |r_i| fillRow(&rng, words[r_i * vocab ..][0..vocab], r_i % 5);

        // 1. Greedy argmaxChunks vs host lanes.sampling_row.draw(..., null, ...)
        {
            const cb = queue.commandBuffer();
            const e = cb.compute(.serial);
            try tree_ops.argmaxChunks(e, .{ .buf = logits_buf }, .{ .buf = picks_buf }, .{ .rows = batch, .vocab = vocab, .stride = vocab });
            e.end();
            cb.commit();
            cb.wait();
            if (cb.failure()) |msg| {
                std.debug.print("FAIL greedy Metal error: {s}\n", .{msg});
                return error.GpuFailed;
            }
            const picks = picks_buf.slice(gpu_draw.Pick, batch);
            for (0..batch) |r_i| {
                const want = try lanes.sampling_row.draw(gpa, words[r_i * vocab ..][0..vocab], null, 0, &.{});
                if (picks[r_i].nonfinite != 0 or picks[r_i].token != want) {
                    std.debug.print("FAIL greedy vocab={d} row={d}: got={d} nf={d} want={d}\n", .{ vocab, r_i, picks[r_i].token, picks[r_i].nonfinite, want });
                    return error.GreedyMismatch;
                }
                total_checked += 1;
            }
        }

        // 2. Seeded BF16 top-k + binary64 keyed draw across all parameter combinations
        const passes: usize = if (vocab == max_v) 4 else 12;
        for (0..passes) |pass| {
            var rules: [batch]gpu_draw.SampleRule = undefined;
            var expected: [batch]u32 = undefined;
            for (0..batch) |r_i| {
                const idx = pass * batch + r_i;
                const s: lanes.Sampling = .{
                    .seed = 0x8000_0000_0000_0001 +% idx *% 1000003,
                    .temperature = temps[idx % temps.len],
                    .top_k = top_ks[(idx / 4) % top_ks.len],
                    .top_p = top_ps[(idx / 7) % top_ps.len],
                    .min_p = min_ps[(idx / 11) % min_ps.len],
                };
                const pos: u64 = 13 + idx * 97;
                expected[r_i] = try lanes.sampling_row.draw(gpa, words[r_i * vocab ..][0..vocab], s, pos, &.{});
                rules[r_i] = gpu_draw.SampleRule.init(s.seed, pos, s.temperature, s.top_k, s.top_p, s.min_p, s.minLog(), vocab, vocab, @intCast(r_i), @intCast(r_i));
            }
            const cb = queue.commandBuffer();
            const e = cb.compute(.serial);
            try ops.encodeSampled(e, .{ .buffer = logits_buf }, picks_buf, &rules);
            e.end();
            cb.commit();
            cb.wait();
            if (cb.failure()) |msg| {
                std.debug.print("FAIL sampled Metal error: {s}\n", .{msg});
                return error.GpuFailed;
            }
            const picks = picks_buf.slice(gpu_draw.Pick, batch);
            for (0..batch) |r_i| {
                if (picks[r_i].nonfinite != 0 or picks[r_i].token != expected[r_i]) {
                    std.debug.print("FAIL sampled vocab={d} pass={d} row={d}: got={d} nf={d} want={d}\n", .{ vocab, pass, r_i, picks[r_i].token, picks[r_i].nonfinite, expected[r_i] });
                    return error.SampledMismatch;
                }
                total_checked += 1;
            }
        }
    }

    // 3. Planted nonfinite controls (NaN, +Inf, -Inf) and safe copy_pick_to_id clamping
    const nf_vocab: u32 = 4099;
    const nf_words = logits_buf.slice(u16, 3 * nf_vocab);
    for (0..3) |r_i| fillRow(&rng, nf_words[r_i * nf_vocab ..][0..nf_vocab], 0);
    nf_words[0 * nf_vocab + 77] = 0x7fc0; // NaN
    nf_words[1 * nf_vocab + 2048] = 0x7f80; // +Inf
    nf_words[2 * nf_vocab + 4098] = 0xff80; // -Inf
    const nf_s: lanes.Sampling = .{ .seed = 7, .temperature = 0.8, .top_k = 20, .top_p = 0.95 };
    var nf_rules: [3]gpu_draw.SampleRule = undefined;
    for (0..3) |r_i| nf_rules[r_i] = gpu_draw.SampleRule.init(nf_s.seed, r_i, nf_s.temperature, nf_s.top_k, nf_s.top_p, nf_s.min_p, nf_s.minLog(), nf_vocab, nf_vocab, @intCast(r_i), @intCast(r_i));
    const ids_buf = try device.buffer(16, opts);
    defer ids_buf.deinit();
    {
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        try ops.encodeSampled(e, .{ .buffer = logits_buf }, picks_buf, &nf_rules);
        e.barrier();
        ops.encodeCopyPickToId(e, picks_buf, 0, .{ .buffer = ids_buf }, nf_vocab);
        e.end();
        cb.commit();
        cb.wait();
        if (cb.failure()) |msg| {
            std.debug.print("FAIL nonfinite Metal error: {s}\n", .{msg});
            return error.GpuFailed;
        }
        const picks = picks_buf.slice(gpu_draw.Pick, 3);
        for (picks, 0..) |p, r_i| {
            if (p.nonfinite == 0 or p.token != gpu_draw.invalid_token) {
                std.debug.print("FAIL nonfinite control row {d}: token={x} nf={d}\n", .{ r_i, p.token, p.nonfinite });
                return error.NonfiniteControlMissed;
            }
        }
        if (ids_buf.slice(u32, 1)[0] != 0) return error.UnsafeNonfiniteCopy;
    }

    // 4. Valid copy_pick_to_id
    picks_buf.slice(gpu_draw.Pick, 2)[1] = .{ .token = 1234, .nonfinite = 0 };
    {
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        ops.encodeCopyPickToId(e, picks_buf, 1, .{ .buffer = ids_buf }, nf_vocab);
        e.end();
        cb.commit();
        cb.wait();
        if (ids_buf.slice(u32, 1)[0] != 1234) return error.CopyMismatch;
    }

    std.debug.print("PASS qwen27 sample GPU: {d} greedy+seeded checks bit-exact vs host lanes.sampling_row.draw (including 248320 vocab, ties, nonfinite controls, and pick copy)\n", .{total_checked});
}
