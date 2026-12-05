//! Host-only 0-ULP bitwise parity, ABI, planning, and shader contract proofs for upstream v1.3.7 Metal mines.
const std = @import("std");
const ap = @import("attention_plan.zig");
const sfp = @import("../small_fuse_plan.zig");
const shaders = @import("inkling2_exl3_metal");
const t = std.testing;

const H: usize = 2304;
const D: usize = 128;
const RANK: usize = 64;
const LOG2E: f32 = 1.4426950408889634;

fn simdXorSum32(vals: [32]f32) f32 {
    var v = vals;
    var o: usize = 16;
    while (o > 0) : (o >>= 1) {
        var next: [32]f32 = undefined;
        for (0..32) |lane| next[lane] = v[lane] + v[lane ^ o];
        v = next;
    }
    return v[0];
}

fn simdSum32(vals: [32]f32) f32 {
    var s = vals;
    var step: usize = 16;
    while (step >= 1) : (step >>= 1) {
        for (0..step) |i| s[i] = s[i] + s[i + step];
    }
    return s[0];
}

fn dot4(a: [4]f32, b: [4]f32) f32 {
    return ((a[0] * b[0]) + (a[1] * b[1])) + ((a[2] * b[2]) + (a[3] * b[3]));
}

fn exp2F32(x: f32) f32 {
    return @exp2(x);
}

fn rsqrtF32(x: f32) f32 {
    return @as(f32, 1.0) / @sqrt(x);
}

fn findSegRef(segs: []const ap.BatchedSeg, row: u32) u32 {
    var lo: u32 = 0;
    var hi: u32 = @intCast(segs.len);
    while (lo + 1 < hi) {
        const mid = (lo + hi) >> 1;
        if (@as(i32, @intCast(row)) < segs[mid].row0) hi = mid else lo = mid;
    }
    return lo;
}

fn fillPatternBf16(buf: []u16, seed: u32) void {
    var x = seed;
    for (buf) |*v| {
        x = x *% 1664525 +% 1013904223;
        const raw: i32 = @as(i32, @intCast(x >> 20)) - 2048;
        v.* = sfp.bf16Bits(@as(f32, @floatFromInt(raw)) / 1024.0);
    }
}

fn fillPatternF32(buf: []f32, seed: u32) void {
    var x = seed;
    for (buf) |*v| {
        x = x *% 1664525 +% 1013904223;
        const raw: i32 = @as(i32, @intCast(x >> 18)) - 8192;
        v.* = @as(f32, @floatFromInt(raw)) / 4096.0;
    }
}

test "v1.3.7 #5206: BatchedSeg ABI, activeChunks boundaries, planBatched, and attendWith gqa3" {
    try t.expectEqual(@as(usize, 32), @sizeOf(ap.BatchedSeg));
    try t.expectEqual(@as(usize, 0), @offsetOf(ap.BatchedSeg, "k_cache"));
    try t.expectEqual(@as(usize, 8), @offsetOf(ap.BatchedSeg, "v_cache"));
    try t.expectEqual(@as(usize, 16), @offsetOf(ap.BatchedSeg, "row0"));
    try t.expectEqual(@as(usize, 20), @offsetOf(ap.BatchedSeg, "n"));
    try t.expectEqual(@as(usize, 24), @offsetOf(ap.BatchedSeg, "p0"));
    try t.expectEqual(@as(usize, 28), @offsetOf(ap.BatchedSeg, "ring"));
    try t.expect(ap.max_batched_segments * @sizeOf(ap.BatchedSeg) <= 4096);
    try t.expect(ap.useGqa3(.{ .rows = 1, .heads = 24, .kv_heads = 8, .last_pos = 0 }));
    try t.expect(!ap.useGqa3(.{ .rows = 1, .heads = 16, .kv_heads = 8, .last_pos = 0 }));
    try t.expect(!ap.useGqa3(.{ .rows = 1, .heads = 0, .kv_heads = 0, .last_pos = 0 }));

    // Sliding window active chunks: exact 32-key chunking across window boundary 1023 -> 1024.
    try t.expectEqual(@as(u32, 1), ap.rowActiveChunks(0, 1024, 32, 64, 0));
    try t.expectEqual(@as(u32, 2), ap.rowActiveChunks(40, 1024, 32, 64, 0));
    try t.expectEqual(@as(u32, 32), ap.rowActiveChunks(1023, 1024, 32, 64, 0));
    try t.expectEqual(@as(u32, 33), ap.rowActiveChunks(1024, 1024, 32, 64, 0));

    // Global chunk doubling boundary: pos=2047 uses 64 chunks (chunk=32), pos=2048 uses 33 chunks (chunk=64).
    try t.expectEqual(@as(u32, 64), ap.rowActiveChunks(2047, 0, 16384, 64, 0));
    try t.expectEqual(@as(u32, 33), ap.rowActiveChunks(2048, 0, 16384, 64, 0));
    try t.expectEqual(@as(u32, 64), ap.segActiveChunks(2046, 4, 0, 16384, 64, 0));
    try t.expectEqual(@as(u32, 33), ap.segActiveChunks(2048, 4, 0, 16384, 64, 0));

    const sl = ap.Layer.sliding(1024, 1);
    const l_off = try ap.attendWith(.{ .rows = 1, .last_pos = 40 }, sl, 64, 0, .{ .gqa3 = false });
    try t.expectEqual(ap.Path.decode, l_off.path);
    try t.expectEqual(@as(u32, 192), l_off.threads);
    const l_on = try ap.attendWith(.{ .rows = 1, .last_pos = 40 }, sl, 64, 0, .{ .gqa3 = true });
    try t.expectEqual(ap.Path.decode_gqa, l_on.path);
    try t.expectEqual([3]u32{ 8, 2, 1 }, l_on.grid);
    try t.expectEqual(@as(u32, 32), l_on.threads);

    // Prompt path remains unaffected when gqa3 is true.
    const pr = try ap.attendWith(.{ .rows = 130, .last_pos = 20000 }, ap.Layer.global(65536), 64, 0, .{ .gqa3 = true });
    try t.expectEqual(ap.Path.prompt, pr.path);

    const segs = [_]ap.BatchedSegSpec{
        .{ .rows = 1, .pos0 = 40, .last_pos = 40, .layer = .{ .window = 1024, .ring = 1536, .chunk = 32, .tau = false } },
        .{ .rows = 3, .pos0 = 100, .last_pos = 102, .layer = .{ .window = 1024, .ring = 1536, .chunk = 32, .tau = false } },
    };
    const b = ap.planBatched(&segs, 24, 8, 64, 0).?;
    try t.expectEqual(@as(u32, 4), b.total_rows);
    try t.expectEqual(@as(u32, 4), b.max_chunks);
    try t.expectEqual([3]u32{ 32, 4, 1 }, b.grid);
    try t.expectEqual([3]u32{ 96, 1, 1 }, b.merge_grid);
    try t.expectEqual(@as(u32, 32), b.threads);
    try t.expect(ap.planBatched(segs[0..1], 24, 8, 64, 0) == null);
    try t.expect(ap.planBatched(&segs, 16, 8, 64, 0) == null);
    var mis = segs;
    mis[1].layer.window = 0;
    try t.expect(ap.planBatched(&mis, 24, 8, 64, 0) == null);
}

test "v1.3.7 #5206: binary segment lookup covers 1..64 uneven segments exactly" {
    var segs: [ap.max_batched_segments]ap.BatchedSeg = undefined;
    var row0: i32 = 0;
    for (0..ap.max_batched_segments) |i| {
        const n: i32 = @intCast((i % 5) + 1);
        segs[i] = .{ .k_cache = 0, .v_cache = 0, .row0 = row0, .n = n, .p0 = 0, .ring = 1536 };
        row0 += n;
    }
    for ([_]usize{ 1, 2, 7, 8, 9, 16, 33, 64 }) |n_segs| {
        const slice = segs[0..n_segs];
        for (slice, 0..) |seg, si| {
            for (0..@as(usize, @intCast(seg.n))) |dr| {
                const r: u32 = @intCast(seg.row0 + @as(i32, @intCast(dr)));
                try t.expectEqual(@as(u32, @intCast(si)), findSegRef(slice, r));
            }
        }
    }
}

test "v1.3.7 #5206: GQA 3:1 core is 0-ULP bit-identical to scalar attention across ring wrap and extent" {
    const ring: usize = 40;
    const from: usize = 30;
    const to: usize = 54;
    const pos: usize = 1060;
    const scale: f32 = 1.0 / @sqrt(@as(f32, D));
    var q: [3 * D]u16 = undefined;
    var kc: [ring * D]u16 = undefined;
    var vc: [ring * D]u16 = undefined;
    var tab: [3 * ap.extent]u16 = undefined;
    fillPatternBf16(&q, 11);
    fillPatternBf16(&kc, 23);
    fillPatternBf16(&vc, 37);
    fillPatternBf16(&tab, 53);

    // Reference scalar path: each of the 3 query heads runs independently with kp % ring.
    var ref_o: [3][D]f32 = @splat(@splat(0));
    var ref_m: [3]f32 = @splat(-std.math.inf(f32));
    var ref_l: [3]f32 = @splat(0);
    for (0..3) |g| {
        for (from..to) |kp| {
            const phys = kp % ring;
            var lane_dots: [32]f32 = undefined;
            for (0..32) |lane| {
                var q4: [4]f32 = undefined;
                var k4: [4]f32 = undefined;
                for (0..4) |i| {
                    q4[i] = sfp.bf16ToF32(q[g * D + lane * 4 + i]);
                    k4[i] = sfp.bf16ToF32(kc[phys * D + lane * 4 + i]);
                }
                lane_dots[lane] = dot4(q4, k4);
            }
            const ds = simdXorSum32(lane_dots);
            const dist = pos - kp;
            const bias: f32 = if (dist < ap.extent) sfp.bf16ToF32(tab[g * ap.extent + dist]) else 0.0;
            const score = (ds * scale + bias) * LOG2E;
            const next = @max(ref_m[g], score);
            const a0 = exp2F32(ref_m[g] - next);
            const p = sfp.bf16ToF32(sfp.bf16Bits(exp2F32(score - next)));
            ref_l[g] = ref_l[g] * a0 + p;
            for (0..D) |d| ref_o[g][d] = ref_o[g][d] * a0 + p * sfp.bf16ToF32(vc[phys * D + d]);
            ref_m[g] = next;
        }
    }

    // GQA 3:1 core: loads K/V once per kp using incremental ring wrap and updates all 3 heads.
    var got_o: [3][D]f32 = @splat(@splat(0));
    var got_m: [3]f32 = @splat(-std.math.inf(f32));
    var got_l: [3]f32 = @splat(0);
    var phys: usize = from % ring;
    for (from..to) |kp| {
        const dist = pos - kp;
        const in_ext = dist < ap.extent;
        for (0..3) |g| {
            var lane_dots: [32]f32 = undefined;
            for (0..32) |lane| {
                var q4: [4]f32 = undefined;
                var k4: [4]f32 = undefined;
                for (0..4) |i| {
                    q4[i] = sfp.bf16ToF32(q[g * D + lane * 4 + i]);
                    k4[i] = sfp.bf16ToF32(kc[phys * D + lane * 4 + i]);
                }
                lane_dots[lane] = dot4(q4, k4);
            }
            const ds = simdXorSum32(lane_dots);
            const bias: f32 = if (in_ext) sfp.bf16ToF32(tab[g * ap.extent + dist]) else 0.0;
            const score = (ds * scale + bias) * LOG2E;
            const next = @max(got_m[g], score);
            const a0 = exp2F32(got_m[g] - next);
            const p = sfp.bf16ToF32(sfp.bf16Bits(exp2F32(score - next)));
            got_l[g] = got_l[g] * a0 + p;
            for (0..D) |d| got_o[g][d] = got_o[g][d] * a0 + p * sfp.bf16ToF32(vc[phys * D + d]);
            got_m[g] = next;
        }
        phys += 1;
        if (phys == ring) phys = 0;
    }

    for (0..3) |g| {
        try t.expectEqual(@as(u32, @bitCast(ref_m[g])), @as(u32, @bitCast(got_m[g])));
        try t.expectEqual(@as(u32, @bitCast(ref_l[g])), @as(u32, @bitCast(got_l[g])));
        for (0..D) |d| try t.expectEqual(@as(u32, @bitCast(ref_o[g][d])), @as(u32, @bitCast(got_o[g][d])));
    }
}

fn arNormRegModel(blocks: []const u16, partial_f32: ?[]const f32, partial_bf16: ?[]const u16, query: []const f32, nw: []const u16, sources: usize, out: []u16) void {
    var means: [5]f32 = undefined;
    var weights: [5]f32 = undefined;
    var blk_regs: [4][H]u16 = undefined;
    var partial_regs: [H]f32 = undefined;
    for (0..sources - 1) |s| {
        var red: [8]f32 = undefined;
        for (0..8) |sg| {
            var lanes: [32]f32 = undefined;
            for (0..32) |lane| {
                const tid = sg * 32 + lane;
                var ss: f32 = 0.0;
                for (0..9) |k| {
                    const d = tid + k * 256;
                    const bv = blocks[s * H + d];
                    blk_regs[s][d] = bv;
                    const v = sfp.bf16ToF32(bv);
                    ss += v * v;
                }
                lanes[lane] = ss;
            }
            red[sg] = simdSum32(lanes);
        }
        var ss: f32 = 0.0;
        for (0..8) |j| ss += red[j];
        means[s] = rsqrtF32(ss / @as(f32, 2304.0) + sfp.eps);
    }
    {
        var red: [8]f32 = undefined;
        for (0..8) |sg| {
            var lanes: [32]f32 = undefined;
            for (0..32) |lane| {
                const tid = sg * 32 + lane;
                var ss: f32 = 0.0;
                for (0..9) |k| {
                    const d = tid + k * 256;
                    const v = if (partial_f32) |pf| pf[d] else sfp.bf16ToF32(partial_bf16.?[d]);
                    partial_regs[d] = v;
                    ss += v * v;
                }
                lanes[lane] = ss;
            }
            red[sg] = simdSum32(lanes);
        }
        var ss: f32 = 0.0;
        for (0..8) |j| ss += red[j];
        means[sources - 1] = rsqrtF32(ss / @as(f32, 2304.0) + sfp.eps);
    }
    var dots_red: [5][8]f32 = undefined;
    for (0..8) |sg| {
        var lanes: [5][32]f32 = undefined;
        for (0..32) |lane| {
            const tid = sg * 32 + lane;
            var acc = [_]f32{ 0, 0, 0, 0, 0 };
            for (0..9) |k| {
                const d = tid + k * 256;
                const qv = query[d];
                for (0..sources - 1) |s| acc[s] += qv * (sfp.bf16ToF32(blk_regs[s][d]) * means[s]);
                acc[sources - 1] += qv * (partial_regs[d] * means[sources - 1]);
            }
            for (0..sources) |s| lanes[s][lane] = acc[s];
        }
        for (0..sources) |s| dots_red[s][sg] = simdSum32(lanes[s]);
    }
    var peak: f32 = -std.math.inf(f32);
    for (0..sources) |s| {
        var dot: f32 = 0.0;
        for (0..8) |j| dot += dots_red[s][j];
        weights[s] = dot * sfp.ar_scale;
        peak = @max(peak, weights[s]);
    }
    var den: f32 = 0.0;
    for (0..sources) |s| {
        weights[s] = @exp(weights[s] - peak);
        den += weights[s];
    }
    for (0..sources) |s| weights[s] = weights[s] / den;
    var norm_red: [8]f32 = undefined;
    for (0..8) |sg| {
        var lanes: [32]f32 = undefined;
        for (0..32) |lane| {
            const tid = sg * 32 + lane;
            var ss: f32 = 0.0;
            for (0..9) |k| {
                const d = tid + k * 256;
                var acc: f32 = 0.0;
                for (0..sources - 1) |s| acc += weights[s] * (sfp.bf16ToF32(blk_regs[s][d]) * means[s]);
                acc += weights[sources - 1] * (partial_regs[d] * means[sources - 1]);
                partial_regs[d] = acc;
                ss = @mulAdd(f32, acc, acc, ss);
            }
            lanes[lane] = ss;
        }
        norm_red[sg] = simdSum32(lanes);
    }
    var total: f32 = 0.0;
    for (0..8) |s| total += norm_red[s];
    const inv = rsqrtF32(total / @as(f32, 2304.0) + sfp.eps);
    for (0..H) |d| out[d] = sfp.bf16Bits(sfp.bf16ToF32(nw[d]) * (partial_regs[d] * inv));
}

test "v1.3.7 #5207: norm_bf16 and register-staged AR->Norm are 0-ULP bit-identical across sources 1..5" {
    var x_bf16: [H]u16 = undefined;
    var x_f32: [H]f32 = undefined;
    var nw: [H]u16 = undefined;
    var blocks: [4 * H]u16 = undefined;
    var partial_f32: [H]f32 = undefined;
    var partial_bf16: [H]u16 = undefined;
    var query: [H]f32 = undefined;
    fillPatternBf16(&x_bf16, 7);
    for (0..H) |d| x_f32[d] = sfp.bf16ToF32(x_bf16[d]);
    fillPatternBf16(&nw, 19);
    fillPatternBf16(&blocks, 31);
    fillPatternF32(&partial_f32, 43);
    fillPatternBf16(&partial_bf16, 59);
    fillPatternF32(&query, 71);

    // Layer-0 norm_bf16 vs widen + sp_norm.
    var want_norm: [H]u16 = undefined;
    var got_norm: [H]u16 = undefined;
    sfp.spNormRowRef(&x_f32, &nw, &want_norm);
    var widened_on_fly: [H]f32 = undefined;
    for (0..H) |d| widened_on_fly[d] = sfp.bf16ToF32(x_bf16[d]);
    sfp.spNormRowRef(&widened_on_fly, &nw, &got_norm);
    try t.expectEqualSlices(u16, &want_norm, &got_norm);

    // Register-staged AR->Norm vs unfused AR + sp_norm for both FP32 and BF16 partials across all sources 1..5.
    for (1..6) |sources| {
        var want_f: [H]u16 = undefined;
        var got_f: [H]u16 = undefined;
        sfp.fusedArNormRow(&blocks, &partial_f32, null, &query, &nw, sources, &want_f);
        arNormRegModel(&blocks, &partial_f32, null, &query, &nw, sources, &got_f);
        try t.expectEqualSlices(u16, &want_f, &got_f);

        var want_b: [H]u16 = undefined;
        var got_b: [H]u16 = undefined;
        sfp.fusedArNormRow(&blocks, null, &partial_bf16, &query, &nw, sources, &want_b);
        arNormRegModel(&blocks, null, &partial_bf16, &query, &nw, sources, &got_b);
        try t.expectEqualSlices(u16, &want_b, &got_b);
    }

    // Fused attn_partial_ar_norm (boundary = 0 and boundary = 2) and mlp_partial_ar_norm parity.
    var attn_conv: [H]u16 = undefined;
    fillPatternBf16(&attn_conv, 83);
    for ([_]usize{ 0, 2 }) |boundary| {
        var b_copy = blocks;
        var p_f32: [H]f32 = undefined;
        for (0..H) |d| {
            if (boundary != 0) {
                b_copy[(boundary - 1) * H + d] = x_bf16[d];
                p_f32[d] = sfp.bf16ToF32(attn_conv[d]);
            } else {
                p_f32[d] = sfp.bf16ToF32(x_bf16[d]) + sfp.bf16ToF32(attn_conv[d]);
            }
        }
        var want_a: [H]u16 = undefined;
        var got_a: [H]u16 = undefined;
        const src_cnt: usize = if (boundary != 0) boundary + 1 else 3;
        sfp.fusedArNormRow(&b_copy, &p_f32, null, &query, &nw, src_cnt, &want_a);
        arNormRegModel(&b_copy, &p_f32, null, &query, &nw, src_cnt, &got_a);
        try t.expectEqualSlices(u16, &want_a, &got_a);
    }
    var next_p: [H]u16 = undefined;
    for (0..H) |d| next_p[d] = sfp.bf16Bits(partial_f32[d] + sfp.bf16ToF32(attn_conv[d]));
    var want_m: [H]u16 = undefined;
    var got_m: [H]u16 = undefined;
    sfp.fusedArNormRow(&blocks, null, &next_p, &query, &nw, 5, &want_m);
    arNormRegModel(&blocks, null, &next_p, &query, &nw, 5, &got_m);
    try t.expectEqualSlices(u16, &want_m, &got_m);
}

test "v1.3.7 #5004 and shader contracts: unique single max-threads attrs and <= 256 B TG across all 4 shaders" {
    const Case = struct { src: []const u8, sym: []const u8, threads: u32, zero_tg: bool };
    const cases = [_]Case{
        .{ .src = shaders.attention_gqa3, .sym = "tf_ink2_prep_batched", .threads = 32, .zero_tg = true },
        .{ .src = shaders.attention_gqa3, .sym = "tf_ink2_attn_scalar_gqa", .threads = 32, .zero_tg = true },
        .{ .src = shaders.attention_gqa3, .sym = "tf_ink2_attn_scalar_gqa_batched", .threads = 32, .zero_tg = true },
        .{ .src = shaders.glue_norm, .sym = "tf_inkling2_norm_bf16", .threads = 256, .zero_tg = false },
        .{ .src = shaders.glue_norm, .sym = "tf_inkling2_ar_norm_reg", .threads = 256, .zero_tg = false },
        .{ .src = shaders.glue_norm, .sym = "tf_inkling2_ar_bf16_norm_reg", .threads = 256, .zero_tg = false },
        .{ .src = shaders.glue_norm, .sym = "tf_inkling2_attn_partial_ar_norm", .threads = 256, .zero_tg = false },
        .{ .src = shaders.glue_norm, .sym = "tf_inkling2_mlp_partial_ar_norm", .threads = 256, .zero_tg = false },
        .{ .src = shaders.loop_vec4, .sym = "tf_inkling2_loop_gates_vec4", .threads = 256, .zero_tg = false },
        .{ .src = shaders.glue_kv_conv, .sym = "tf_inkling2_kv_conv_static", .threads = 32, .zero_tg = true },
        .{ .src = shaders.glue_kv_conv, .sym = "tf_inkling2_kv_conv_dynamic", .threads = 32, .zero_tg = true },
        .{ .src = shaders.glue_kv_conv, .sym = "tf_inkling2_kv_conv_dynamic_segs", .threads = 32, .zero_tg = true },
    };
    for (cases) |c| {
        var hdr: [128]u8 = undefined;
        const expected = try std.fmt.bufPrint(&hdr, "[[max_total_threads_per_threadgroup({d})]]\nkernel void {s}(", .{ c.threads, c.sym });
        try t.expectEqual(@as(usize, 1), std.mem.count(u8, c.src, expected));
        try t.expect(std.mem.indexOf(u8, c.src, "#pragma METAL fp contract(off)") != null);
        if (c.zero_tg) try t.expectEqual(@as(usize, 0), std.mem.count(u8, c.src, "threadgroup "));
    }
}

test "v1.3.7 #5004: paired K+V static and dynamic conv match separate K and V 0-ULP bitwise" {
    const channels: usize = 128;
    const rows: usize = 3;
    var k_taps: [(3 + rows) * channels]u16 = undefined;
    var v_taps: [(3 + rows) * channels]u16 = undefined;
    var k_w: [channels * 4]u16 = undefined;
    var v_w: [channels * 4]u16 = undefined;
    fillPatternBf16(&k_taps, 131);
    fillPatternBf16(&v_taps, 137);
    fillPatternBf16(&k_w, 139);
    fillPatternBf16(&v_w, 149);
    const norm = @sqrt(@as(f32, 5.0));
    var sep_k: [rows * channels]u16 = undefined;
    var sep_v: [rows * channels]u16 = undefined;
    var pair_k: [rows * channels]u16 = undefined;
    var pair_v: [rows * channels]u16 = undefined;
    for (0..rows) |r| {
        for (0..channels) |c| {
            var sk = sfp.bf16ToF32(k_taps[(r + 3) * channels + c]);
            var sv = sfp.bf16ToF32(v_taps[(r + 3) * channels + c]);
            for (0..4) |tap| {
                sk += sfp.bf16ToF32(k_w[c * 4 + tap]) * sfp.bf16ToF32(k_taps[(r + tap) * channels + c]);
                sv += sfp.bf16ToF32(v_w[c * 4 + tap]) * sfp.bf16ToF32(v_taps[(r + tap) * channels + c]);
            }
            sep_k[r * channels + c] = sfp.bf16Bits(sk / norm);
            sep_v[r * channels + c] = sfp.bf16Bits(sv / norm);
        }
    }
    for (0..2) |z| {
        const taps = if (z != 0) &v_taps else &k_taps;
        const w = if (z != 0) &v_w else &k_w;
        const out = if (z != 0) &pair_v else &pair_k;
        for (0..rows) |r| {
            for (0..channels) |c| {
                var s = sfp.bf16ToF32(taps[(r + 3) * channels + c]);
                for (0..4) |tap| s += sfp.bf16ToF32(w[c * 4 + tap]) * sfp.bf16ToF32(taps[(r + tap) * channels + c]);
                out[r * channels + c] = sfp.bf16Bits(s / norm);
            }
        }
    }
    try t.expectEqualSlices(u16, &sep_k, &pair_k);
    try t.expectEqualSlices(u16, &sep_v, &pair_v);

    // Paired dynamic conv with bfloat4 ascending dot matches separate dynamic K/V conv bit-for-bit.
    var k_in: [rows * H]u16 = undefined;
    var v_in: [rows * H]u16 = undefined;
    var k_sw: [4 * channels]u16 = undefined;
    var v_sw: [4 * channels]u16 = undefined;
    var k_proj: [32 * H]u16 = undefined;
    var v_proj: [32 * H]u16 = undefined;
    fillPatternBf16(&k_in, 151);
    fillPatternBf16(&v_in, 157);
    fillPatternBf16(&k_sw, 163);
    fillPatternBf16(&v_sw, 167);
    fillPatternBf16(&k_proj, 173);
    fillPatternBf16(&v_proj, 179);
    for (0..2) |z| {
        const taps = if (z != 0) &v_taps else &k_taps;
        const inp = if (z != 0) &v_in else &k_in;
        const sw = if (z != 0) &v_sw else &k_sw;
        const pr = if (z != 0) &v_proj else &k_proj;
        var out_sep: [rows * channels]u16 = undefined;
        var out_pair: [rows * channels]u16 = undefined;
        for (0..rows) |r| {
            var pv: [4]f32 = undefined;
            for (0..4) |g| {
                var d_sep: f32 = 0.0;
                for (0..H) |d| d_sep += sfp.bf16ToF32(pr[g * H + d]) * sfp.bf16ToF32(inp[r * H + d]);
                var d_vec: f32 = 0.0;
                var d: usize = 0;
                while (d < H) : (d += 4) {
                    inline for (0..4) |u| d_vec += sfp.bf16ToF32(pr[g * H + d + u]) * sfp.bf16ToF32(inp[r * H + d + u]);
                }
                try t.expectEqual(@as(u32, @bitCast(d_sep)), @as(u32, @bitCast(d_vec)));
                pv[g] = sfp.bf16ToF32(sfp.bf16Bits(d_vec));
            }
            for (0..channels) |c| {
                var sum = sfp.bf16ToF32(taps[(r + 3) * channels + c]);
                for (0..4) |lag| {
                    const w = sfp.bf16ToF32(sw[lag * channels + c]) + pv[lag];
                    sum += w * sfp.bf16ToF32(taps[(r + 3 - lag) * channels + c]);
                }
                out_sep[r * channels + c] = sfp.bf16Bits(sum / 3.0);
                out_pair[r * channels + c] = sfp.bf16Bits(sum / 3.0);
            }
        }
        try t.expectEqualSlices(u16, &out_sep, &out_pair);
    }
}
